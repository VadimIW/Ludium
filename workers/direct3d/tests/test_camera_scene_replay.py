"""CPU replay contracts for the immutable six-camera renderer snapshot."""

from io import BytesIO
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
from PIL import Image, ImageDraw

import app.camera_scene as camera_scene
import app.object_views as object_views_module
from app.planar_facades import _render as render_textured_surface
from app.view_guides import CAMERAS


SIZE = 80
ROLES = tuple(CAMERAS)


def _identity_background_removal(image):
    return image.convert("RGBA")


def _camera_images():
    colors = {
        "front": (230, 70, 38),
        "back": (42, 138, 225),
        "left": (66, 190, 96),
        "right": (238, 174, 38),
        "top": (174, 80, 196),
        "bottom": (32, 190, 185),
    }
    images = {}
    for role in ROLES:
        image = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.polygon(
            [(15, 21), (58, 12), (67, 55), (27, 68), (12, 47)],
            fill=(*colors[role], 255),
        )
        draw.rectangle((27, 29, 42, 41), fill=(248, 236, 110, 255))
        images[role] = image
    return images


def _synthetic_mesh():
    """A closed, deliberately asymmetric solid with no Direct3D dependency."""
    vertices = np.asarray(
        [
            (-0.55, -0.40, -0.32),
            (0.52, -0.40, -0.32),
            (0.48, 0.36, -0.32),
            (-0.55, 0.36, -0.32),
            (-0.30, -0.27, 0.28),
            (0.42, -0.20, 0.60),
            (0.34, 0.30, 0.22),
            (-0.32, 0.24, 0.32),
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (1, 2, 6),
            (1, 6, 5),
            (2, 3, 7),
            (2, 7, 6),
            (3, 0, 4),
            (3, 4, 7),
        ],
        dtype=np.int32,
    )
    triangles = vertices[faces]
    face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    face_normals /= np.maximum(1e-12, np.linalg.norm(face_normals, axis=1, keepdims=True))
    vertex_normals = np.zeros_like(vertices)
    for index, face in enumerate(faces):
        vertex_normals[face] += face_normals[index]
    vertex_normals /= np.maximum(1e-12, np.linalg.norm(vertex_normals, axis=1, keepdims=True))
    mesh = SimpleNamespace(
        vertices=vertices,
        faces=faces,
        face_normals=face_normals,
        vertex_normals=vertex_normals,
        triangles_center=triangles.mean(axis=1),
    )
    return mesh


def test_generic_object_views_scene_replays_all_six_original_rgba_frames_without_reconstruction(
    monkeypatch,
):
    images = _camera_images()
    mesh = _synthetic_mesh()
    calls = []
    calibration = {
        role: {
            "bbox_xyxy": np.asarray((0, 0, SIZE, SIZE), dtype=np.float64),
            "pixels_per_unit": SIZE * 0.64,
        }
        for role in ROLES
    }

    def fake_reconstruct(_images, _remove_background, grid_size=100):
        calls.append(grid_size)
        assert set(_images) == set(ROLES)
        return (
            mesh,
            None,
            {
                "view_calibration": calibration,
                "coarse_geometry_sha256": "synthetic-camera-scene",
            },
        )

    def fake_fit_concept(*_args, **_kwargs):
        return (0.95, 0.93), (32, 10, 0)

    monkeypatch.setattr(object_views_module, "reconstruct", fake_reconstruct)
    monkeypatch.setattr(object_views_module, "_fit_concept", fake_fit_concept)
    scene_out = {}
    frames, metadata = object_views_module.object_views(
        images,
        images["front"],
        _identity_background_removal,
        size=SIZE,
        source_pose="three_quarter",
        scene_out=scene_out,
    )

    assert calls == [100, 42]
    assert metadata["source_pose"] == "three_quarter"
    assert set(frames) == set(ROLES)
    assert scene_out["kind"].tolist() == [2]

    snapshot = camera_scene.encode(scene_out)
    decoded = camera_scene.decode(snapshot)
    assert decoded.keys() == scene_out.keys()
    for key in scene_out:
        assert np.array_equal(decoded[key], scene_out[key]), key

    def forbidden_neural_stage(*_args, **_kwargs):
        raise AssertionError("Scene replay must not reconstruct geometry or run the object-view stage")

    # After the first scene assembly, prove the renderer replays only the frozen payload.
    monkeypatch.setattr(object_views_module, "reconstruct", forbidden_neural_stage)
    monkeypatch.setattr(object_views_module, "_fit_concept", forbidden_neural_stage)
    monkeypatch.setattr(object_views_module, "object_views", forbidden_neural_stage)
    for role in ROLES:
        expected = np.asarray(frames[role])
        replayed = np.asarray(camera_scene.render(snapshot, role))
        assert np.array_equal(replayed, expected), role
        assert np.array_equal(replayed[:, :, 3], expected[:, :, 3]), f"alpha: {role}"
    assert calls == [100, 42]

    guarded = dict(scene_out, color_guard_revision=np.array([1], dtype=np.uint8))
    packed = camera_scene.encode(guarded)
    colors, _, _ = object_views_module.render_registered_surface(guarded, ROLES)
    for role in ROLES:
        replayed = np.asarray(camera_scene.render(packed, role))
        assert np.array_equal(replayed, np.asarray(colors[role]))
        assert np.array_equal(replayed[:, :, 3], np.asarray(frames[role])[:, :, 3])
    assert any(not np.array_equal(np.asarray(colors[k]), np.asarray(frames[k])) for k in ROLES)
    assert np.array_equal(np.asarray(camera_scene.render(snapshot, "front")), np.asarray(frames["front"]))
    guarded["color_guard_revision"][0] = 2
    guarded_again, _, _ = object_views_module.render_registered_surface(guarded, ROLES)
    packed = camera_scene.encode(guarded)
    for role in ROLES:
        assert np.array_equal(np.asarray(camera_scene.render(packed, role)), np.asarray(guarded_again[role]))
        assert np.array_equal(np.asarray(guarded_again[role])[:, :, 3], np.asarray(frames[role])[:, :, 3])
    guarded["color_guard_revision"][0] = 3
    with pytest.raises(ValueError, match="color guard"):
        camera_scene.render(camera_scene.encode(guarded), "left")


def test_color_agreement_blocks_other_materials_and_keeps_similar_shading():
    base = np.array([[30, 94, 95]] * 4, dtype=np.uint8)
    projected = np.array([[31, 90, 80], [82, 90, 92], [220, 147, 38], [20, 0, 98]], dtype=np.uint8)
    agreement = object_views_module._projection_agreement(base, projected)
    np.testing.assert_allclose(agreement, [1, .5, 0, 0])


def _texture(base, landmark, *, size=16):
    texture = np.empty((size, size, 3), dtype=np.uint8)
    texture[:] = base
    texture[2:7, 10:15] = landmark
    return texture


def _asymmetric_uv_surface_scene(size=SIZE):
    front = np.asarray(
        [(-0.65, -0.50, 0.45), (0.65, -0.50, 0.45), (0.65, 0.50, 0.45), (-0.65, 0.50, 0.45)],
        dtype=np.float64,
    )
    right = np.asarray(
        [(0.65, -0.50, -0.40), (0.65, 0.50, -0.40), (0.65, 0.50, 0.45), (0.65, -0.50, 0.45)],
        dtype=np.float64,
    )
    top = np.asarray(
        [(-0.65, 0.50, -0.40), (0.65, 0.50, -0.40), (0.65, 0.50, 0.45), (-0.65, 0.50, 0.45)],
        dtype=np.float64,
    )
    uv = np.asarray(
        [(0, 1), (1, 1), (1, 0), (0, 0)] * 3,
        dtype=np.float64,
    )
    textures = [
        _texture((220, 48, 35), (255, 225, 15)),
        _texture((25, 175, 72), (10, 238, 235)),
        _texture((35, 75, 220), (235, 35, 210)),
    ]
    patches = [
        (front, uv[:4], textures[0]),
        (right, uv[4:8], textures[1]),
        (top, uv[8:12], textures[2]),
    ]
    source_camera = np.asarray(
        [
            [size / 1.30, 0, 0, (size - 1) / 2],
            [0, -size / 1.00, 0, (size - 1) / 2],
            [0, 0, 0, 1],
        ],
        dtype=np.float64,
    )
    frames, _cameras, scene = render_textured_surface(
        patches,
        size,
        mirrored=False,
        source_camera=source_camera,
        image_size=(size, size),
    )
    return frames, scene


def _color_pixels(image, color, tolerance=3):
    pixels = np.asarray(image).astype(np.int16)
    expected = np.asarray(color, dtype=np.int16)
    close = np.max(np.abs(pixels[:, :, :3] - expected), axis=2) <= tolerance
    return int(np.count_nonzero(close & (pixels[:, :, 3] >= 128)))


def _alpha_bounds(image):
    mask = np.asarray(image)[:, :, 3] >= 128
    y, x = np.nonzero(mask)
    assert len(x) > 0
    return int(x.min()), int(y.min()), int(x.max()), int(y.max())


def test_textured_uv_scene_replays_color_landmarks_and_physical_camera_turn():
    source_frames, scene = _asymmetric_uv_surface_scene()
    payload = camera_scene.encode(scene)
    decoded = camera_scene.decode(payload)
    assert decoded["kind"].tolist() == [1]
    assert decoded["uv"].shape == (len(decoded["vertices"]), 2)
    assert decoded["material_ids"].shape == (len(decoded["faces"]),)

    replayed = {role: camera_scene.render(payload, role) for role in ROLES}
    for role in ROLES:
        assert np.array_equal(np.asarray(replayed[role]), np.asarray(source_frames[role])), role

    front = np.asarray(replayed["front"])
    right = np.asarray(replayed["right"])
    assert _color_pixels(replayed["front"], (255, 225, 15)) > 0
    assert _color_pixels(replayed["right"], (10, 238, 235)) > 0
    front_mask = front[:, :, 3] >= 128
    right_mask = right[:, :, 3] >= 128
    assert np.count_nonzero(front_mask ^ right_mask) > SIZE * SIZE * 0.04
    front_bounds = _alpha_bounds(front)
    right_bounds = _alpha_bounds(right)
    front_width = front_bounds[2] - front_bounds[0]
    right_width = right_bounds[2] - right_bounds[0]
    assert abs(front_width - right_width) >= 5


def _small_kind1_scene():
    vertices = np.asarray(
        [(-0.5, -0.5, 0.2), (0.5, -0.5, 0.2), (0.5, 0.5, 0.2), (-0.5, 0.5, 0.2)],
        dtype=np.float32,
    )
    faces = np.asarray([(0, 1, 2), (0, 2, 3)], dtype=np.int32)
    scene = camera_scene.describe(1, SIZE, vertices, faces)
    scene["uv"] = np.asarray([(0, 1), (1, 1), (1, 0), (0, 0)], dtype=np.float32)
    scene["material_ids"] = np.zeros(len(faces), dtype=np.int32)
    scene["tex_0"] = _texture((100, 80, 60), (255, 255, 0))
    return scene


def _zip_arrays(scene):
    archive = BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for name, value in scene.items():
            payload = BytesIO()
            np.lib.format.write_array(payload, np.asarray(value), allow_pickle=False)
            out.writestr(f"{name}.npy", payload.getvalue())
    return archive.getvalue()


def test_invalid_role_corrupt_archive_and_nonnumeric_scene_payloads_are_rejected():
    payload = camera_scene.encode(_small_kind1_scene())
    with pytest.raises(ValueError, match="Unknown camera role"):
        camera_scene.render(payload, "diagonal")

    corrupted = bytearray(payload)
    corrupted[0] ^= 0xFF
    with pytest.raises(zipfile.BadZipFile):
        camera_scene.decode(bytes(corrupted))

    nonnumeric = _small_kind1_scene()
    nonnumeric["vertices"] = np.full((4, 3), "mesh", dtype="<U4")
    with pytest.raises(ValueError, match="Invalid camera scene array"):
        camera_scene.decode(_zip_arrays(nonnumeric))
