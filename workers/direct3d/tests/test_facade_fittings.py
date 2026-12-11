"""CPU regressions for fitting louver fronts beside asymmetric return faces."""

import numpy as np

from app.facade_fittings import find_louver, mount_louver, observed_front


WALL_RGB = np.array([48, 134, 151], dtype=np.uint8)
LEFT_END_GRAIN = np.array([35, 46, 57], dtype=np.uint8)
RIGHT_END_GRAIN = np.array([20, 29, 42], dtype=np.uint8)
RAIL_RGB = np.array([190, 75, 58], dtype=np.uint8)
SLAT_RGB = np.array([174, 123, 58], dtype=np.uint8)
GROOVE_RGB = np.array([62, 42, 26], dtype=np.uint8)


def _synthetic_wall(*, periodic: bool) -> np.ndarray:
    """Flat wall with two rails, a repeated shutter, and unrelated dark returns."""
    height, width = 256, 256
    y, x = np.mgrid[:height, :width]
    texture = np.broadcast_to(WALL_RGB, (height, width, 3)).copy()

    # Subtle vertical siding outside the fitting gives the atlas a wall field
    # without making that siding part of the shutter's color component.
    plank_lines = (x % 18 <= 1) & (y > 8) & (y < height - 8)
    texture[plank_lines] = np.array([42, 124, 142], dtype=np.uint8)

    # The frontal rail faces are wider than the louver aperture. Dark caps on
    # their ends are deliberately non-periodic and different on each side.
    texture[42:70, 74:186] = RAIL_RGB
    texture[194:222, 74:186] = RAIL_RGB
    for row in range(42, 70):
        shade = 0.92 + 0.08 * (row - 42) / 27
        texture[row, 64:74] = np.clip(LEFT_END_GRAIN * shade, 0, 255).astype(np.uint8)
        texture[row, 186:196] = np.clip(RIGHT_END_GRAIN * shade, 0, 255).astype(np.uint8)
    for row in range(194, 222):
        shade = 0.98 - 0.10 * (row - 194) / 27
        texture[row, 64:74] = np.clip(LEFT_END_GRAIN * shade, 0, 255).astype(np.uint8)
        texture[row, 186:196] = np.clip(RIGHT_END_GRAIN * shade, 0, 255).astype(np.uint8)

    # Dark side returns are asymmetric and sit beside, rather than over, the
    # frontal shutter artwork. They are intentionally non-periodic.
    for row in range(71, 193):
        left_shade = 0.86 + 0.14 * row / height
        right_shade = 0.66 + 0.22 * row / height
        texture[row, 51:64] = np.clip(LEFT_END_GRAIN * left_shade, 0, 255).astype(np.uint8)
        texture[row, 196:218] = np.clip(RIGHT_END_GRAIN * right_shade, 0, 255).astype(np.uint8)

    if periodic:
        for row in range(70, 194):
            phase = (row - 70) % 14
            if phase in (0, 1, 2):
                color = GROOVE_RGB
            else:
                # Repeat a light upper bevel, a broad amber face, and a shaded
                # lower bevel at a stable pitch.
                offset = phase - 3
                shade = 0.82 + 0.18 * min(offset, 10) / 10
                color = np.clip(SLAT_RGB * shade, 0, 255).astype(np.uint8)
            texture[row, 80:180] = color
    else:
        # A colored panel is not enough to claim a louver; it has no repeated
        # edge profile for the fitter to recover.
        texture[70:194, 80:180] = SLAT_RGB

    return texture


def _wall_chroma() -> np.ndarray:
    color = WALL_RGB.astype(np.float64)
    return color / color.sum()


def _foreign_end_grain_fraction(image: np.ndarray) -> float:
    pixels = image.astype(np.float32)
    blue_dark = (
        (pixels[..., 0] < 80)
        & (pixels[..., 1] < 90)
        & (pixels[..., 2] > pixels[..., 0] + 8)
        & (pixels[..., 2] > pixels[..., 1] + 4)
    )
    return float(blue_dark.mean())


def _texture_front_patches(patches, expected_texture):
    return [
        np.asarray(vertices, dtype=np.float64)
        for vertices, _uv, texture in patches
        if texture is expected_texture
    ]


def test_asymmetric_end_faces_stay_out_of_front_louver_and_rail_textures():
    texture = _synthetic_wall(periodic=True)
    untouched = texture.copy()
    wall_chroma = _wall_chroma()
    left_return = texture[71:193, 51:64].astype(np.float32)
    right_return = texture[71:193, 196:218].astype(np.float32)
    left_luma = left_return @ np.array([0.213, 0.715, 0.072])
    right_luma = right_return @ np.array([0.213, 0.715, 0.072])
    assert left_return.shape[1] != right_return.shape[1]
    assert np.median(right_luma) < np.median(left_luma), "the two unrelated returns are intentionally asymmetric"

    fit = find_louver(texture, wall_chroma)
    assert fit is not None, "the repeated slats with paired rails should be recognized"
    assert fit.slat_count >= 5
    assert fit.upper[0] > fit.aperture[0]
    assert fit.lower[0] > fit.aperture[0]
    assert abs(fit.upper[0] - fit.lower[0]) < 0.015

    # The ends are deliberately different, non-periodic dark grains. None of
    # those colors may be baked into the visible face textures.
    for front_texture in (fit.blades, fit.upper_face, fit.lower_face):
        assert _foreign_end_grain_fraction(front_texture) < 0.01

    patches = []
    wall_x, wall_height, wall_depth = 0.0, 2.4, 0.8
    mount_louver(patches, fit, wall_x, wall_height, wall_depth)

    front_patches = []
    for vertices, _uv, texture_map in patches:
        vertices = np.asarray(vertices, dtype=np.float64)
        if np.ptp(vertices[:, 0]) > 1e-10:
            continue
        assert len(vertices) >= 3
        normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
        normal /= np.linalg.norm(normal)
        assert abs(abs(normal[0]) - 1.0) < 1e-8
        assert abs(normal[1]) < 1e-8 and abs(normal[2]) < 1e-8
        front_patches.append((vertices, texture_map))

    assert any(texture_map is fit.blades for _vertices, texture_map in front_patches)
    upper_front = _texture_front_patches(patches, fit.upper_face)
    lower_front = _texture_front_patches(patches, fit.lower_face)
    assert upper_front and lower_front

    def center_and_width(vertices):
        z = vertices[:, 2]
        return float((z.min() + z.max()) / 2.0), float(z.max() - z.min())

    upper_center, upper_width = center_and_width(upper_front[0])
    lower_center, lower_width = center_and_width(lower_front[0])
    expected_center = wall_depth * (fit.center - 0.5)
    assert abs(upper_center - expected_center) < 1e-8
    assert abs(lower_center - expected_center) < 1e-8
    assert abs(upper_center - lower_center) < 1e-8
    assert abs(upper_width - lower_width) < 1e-8
    assert np.array_equal(texture, untouched), "finding and mounting must not modify the source atlas"


def test_empty_and_nonperiodic_shutters_are_left_untouched():
    empty = np.broadcast_to(WALL_RGB, (256, 256, 3)).copy()
    empty_before = empty.copy()
    assert find_louver(empty, _wall_chroma()) is None
    assert np.array_equal(empty, empty_before)

    flat = _synthetic_wall(periodic=False)
    flat_before = flat.copy()
    assert find_louver(flat, _wall_chroma()) is None
    assert np.array_equal(flat, flat_before)


def test_original_opening_and_counter_survive_an_incompatible_guide():
    plain = np.broadcast_to(WALL_RGB, (200, 200, 3)).copy()
    artwork = plain.copy()
    opening_color = np.array([14, 23, 24], dtype=np.uint8)
    artwork[30:102, 54:148] = opening_color
    artwork[102:113, 32:170] = (242, 229, 192)
    artwork[113:142, 39:161] = (216, 205, 176)
    guessed_profile = {"color": np.array([184, 116, 56]), "depth_fraction": 0.1}

    original, guessed_ledge = observed_front(artwork, plain, _wall_chroma(), guessed_profile)
    assert guessed_ledge is None
    assert np.array_equal(original, artwork)

    wall, measured_ledge = observed_front(artwork, plain, _wall_chroma(), None)
    assert measured_ledge is not None
    assert np.all(wall[45:90, 65:135] == opening_color)
    assert np.all(wall[120:133, 60:140] == WALL_RGB)
    assert np.linalg.norm(measured_ledge["color"] - [216, 205, 176]) < 3
