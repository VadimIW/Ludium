"""CPU-only control box for multiview UV painting without FLUX or Blender imports."""

from collections import Counter
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw
import trimesh


def test_offset_pigment_registers_only_on_real_raised_faces(tmp_path):
    from app.mesh_paint import camera_views, work_geometry
    from app.paint_materials import Pigments, find_reliefs, register_images

    plate = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]])
    ring = np.array([[0.12, 0, 0], [0, 0.12, 0], [-0.12, 0, 0], [0, -0.12, 0]])
    top = [0, 0, 0.09]
    faces = [plate[[0, 1, 2]], plate[[0, 2, 3]]]
    faces.extend([ring[i], ring[(i + 1) % 4], top] for i in range(4))
    triangles, normals, _ = work_geometry(np.asarray(faces))
    front = camera_views(tmp_path, triangles, normals, 192)[0]
    hits = np.load(tmp_path / "front/triangles.npy")
    insert = hits >= 2
    raw = np.full((*hits.shape, 3), [88, 106, 121], dtype="u1")
    source = np.roll(insert, (-4, 5), axis=(0, 1))
    raw[source] = [176, 35, 162]
    images, masks = {"front": raw}, {"front": hits >= 0}
    pigments = Pigments([raw], [masks["front"]])
    found = find_reliefs(tmp_path, [front], images, masks, triangles, normals, pigments)
    assert len(found) == 1
    assert found[0].faces.tolist() == [False, False, True, True, True, True]
    corrected = register_images(tmp_path, [front], images, masks, found, pigments)[
        "front"
    ]
    assert np.all(corrected[insert] == [176, 35, 162])
    assert np.all(corrected[source & ~insert] == [88, 106, 121])
    assert np.all(raw[source] == [176, 35, 162])


def test_missing_rear_accent_requires_its_own_reference_and_relief(tmp_path):
    from app.mesh_paint import camera_views, work_geometry
    from app.paint_exemplar import recover_view_accents
    from app.paint_materials import Pigments, find_reliefs

    plate = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]])
    ring = np.array([[0.12, 0, 0], [0, 0.12, 0], [-0.12, 0, 0], [0, -0.12, 0]])
    front = [plate[[0, 1, 2]], plate[[0, 2, 3]]]
    front.extend([ring[i], ring[(i + 1) % 4], [0, 0, 0.09]] for i in range(4))
    front = np.array(front) + [0, 0, 0.05]
    back = front[:, ::-1] * [1, 1, -1]
    tri, normals, _ = work_geometry(np.concatenate((front, back)))
    views = camera_views(tmp_path, tri, normals, 192)
    images, masks, refs = {}, {}, {}
    for role, first in (("front", 2), ("back", 8)):
        hit = np.load(tmp_path / role / "triangles.npy")
        mask = hit >= 0
        rgb = np.full((*mask.shape, 3), [88, 106, 121], dtype="u1")
        if role == "front":
            rgb[hit >= first] = [174, 28, 165]
        images[role], masks[role] = rgb, mask
        refs[role] = Image.fromarray(np.dstack((rgb, mask.astype("u1") * 255)))
    palette = Pigments(list(images.values()), list(masks.values()))
    found = find_reliefs(tmp_path, views, images, masks, tri, normals, palette)
    assert [r.camera for r in found] == ["front"]

    def recover():
        return recover_view_accents(
            tmp_path, views, refs, images, masks, tri, normals, palette, found
        )[0]

    assert recover() == []
    ref = np.array(refs["back"])
    ref[np.load(tmp_path / "back/triangles.npy") >= 8, :3] = [16, 195, 86]
    refs["back"] = Image.fromarray(ref)
    extra = recover()
    assert [r.camera for r in extra] == ["back"]
    assert np.flatnonzero(extra[0].faces).tolist() == [8, 9, 10, 11]
    assert np.all(extra[0].face_colors[extra[0].faces] == [16, 195, 86])
    del images["back"], masks["back"]
    assert recover() == []


BOX_CENTER = np.array([0.0, 0.0, 0.0], dtype=np.float64)
BOX_EXTENTS = np.array([2.0, 1.8, 1.5], dtype=np.float64)
HANDLE_CENTER = np.array([1.22, 0.0, 0.0], dtype=np.float64)
HANDLE_EXTENTS = np.array([0.44, 0.34, 0.44], dtype=np.float64)

ATLAS_SIZE = 128
FRAME_SIZE = 128
BACKGROUND = (235, 235, 235)
VIEW_COLORS = {
    "front": (220, 45, 50),
    "back": (45, 185, 80),
    "left": (40, 175, 205),
    "right": (45, 65, 215),
    "top": (230, 190, 35),
    "bottom": (125, 55, 180),
}
ARROW_COLOR = (250, 225, 35)
MARKER_COLOR = (245, 100, 25)
HANDLE_COLOR = (235, 35, 185)


def _box_faces(center, extents, prefix, first_island):
    """Return six outward-facing quads with non-overlapping UV0 islands."""
    x, y, z = center
    hx, hy, hz = extents / 2
    definitions = (
        (
            "front",
            ((x - hx, y - hy, z + hz), (x + hx, y - hy, z + hz),
             (x + hx, y + hy, z + hz), (x - hx, y + hy, z + hz)),
            lambda p: (p[0] - (x - hx)) / (2 * hx),
            lambda p: ((y + hy) - p[1]) / (2 * hy),
        ),
        (
            "back",
            ((x + hx, y - hy, z - hz), (x - hx, y - hy, z - hz),
             (x - hx, y + hy, z - hz), (x + hx, y + hy, z - hz)),
            lambda p: ((x + hx) - p[0]) / (2 * hx),
            lambda p: ((y + hy) - p[1]) / (2 * hy),
        ),
        (
            "left",
            ((x - hx, y - hy, z - hz), (x - hx, y - hy, z + hz),
             (x - hx, y + hy, z + hz), (x - hx, y + hy, z - hz)),
            lambda p: ((z + hz) - p[2]) / (2 * hz),
            lambda p: ((y + hy) - p[1]) / (2 * hy),
        ),
        (
            "right",
            ((x + hx, y - hy, z - hz), (x + hx, y + hy, z - hz),
             (x + hx, y + hy, z + hz), (x + hx, y - hy, z + hz)),
            lambda p: ((z + hz) - p[2]) / (2 * hz),
            lambda p: ((y + hy) - p[1]) / (2 * hy),
        ),
        (
            "top",
            ((x - hx, y + hy, z - hz), (x - hx, y + hy, z + hz),
             (x + hx, y + hy, z + hz), (x + hx, y + hy, z - hz)),
            lambda p: (p[0] - (x - hx)) / (2 * hx),
            lambda p: (p[2] - (z - hz)) / (2 * hz),
        ),
        (
            "bottom",
            ((x - hx, y - hy, z + hz), (x - hx, y - hy, z - hz),
             (x + hx, y - hy, z - hz), (x + hx, y - hy, z + hz)),
            lambda p: ((x + hx) - p[0]) / (2 * hx),
            lambda p: (p[2] - (z - hz)) / (2 * hz),
        ),
    )
    for offset, (name, corners, local_u, local_v) in enumerate(definitions):
        tile = first_island + offset
        column, row = tile % 4, tile // 4
        u0, v0 = 0.035 + column * 0.245, 0.035 + row * 0.315
        width, height = 0.18, 0.245
        # Trimesh stores TextureVisuals V from the bottom. Its glTF exporter
        # flips V once, so pre-flip here to make the raw GLB UV0 top-down.
        uv = tuple(
            (u0 + width * local_u(point), 1.0 - (v0 + height * local_v(point)))
            for point in corners
        )
        yield f"{prefix}_{name}", corners, uv


def build_control_glb() -> bytes:
    """Build the asymmetric box, right-side occluder, and separated UV0 islands."""
    quads = list(_box_faces(BOX_CENTER, BOX_EXTENTS, "box", 0))
    quads.extend(_box_faces(HANDLE_CENTER, HANDLE_EXTENTS, "handle", 6))

    vertices = []
    uv = []
    faces = []
    for _name, corners, texcoords in quads:
        offset = len(vertices)
        vertices.extend(corners)
        uv.extend(texcoords)
        faces.extend(((offset, offset + 1, offset + 2), (offset, offset + 2, offset + 3)))

    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    material = trimesh.visual.material.PBRMaterial(
        name="unpainted-control-material",
        baseColorFactor=[255, 255, 255, 255],
        metallicFactor=0.0,
        roughnessFactor=0.85,
    )
    mesh.visual = trimesh.visual.texture.TextureVisuals(
        uv=np.asarray(uv, dtype=np.float64),
        material=material,
    )
    scene = trimesh.Scene()
    scene.add_geometry(mesh, geom_name="asymmetric_control_box", node_name="asymmetric_control_box")
    return scene.export(file_type="glb")


def _uv_probe(name, point):
    """Compute an interior texel coordinate in the authored, top-down UV0 tile."""
    prefix, side = name.split("_", 1)
    if prefix == "box":
        center, extents, first = BOX_CENTER, BOX_EXTENTS, 0
    else:
        center, extents, first = HANDLE_CENTER, HANDLE_EXTENTS, 6
    x, y, z = center
    hx, hy, hz = extents / 2
    column, row = (first + ["front", "back", "left", "right", "top", "bottom"].index(side)) % 4, (
        first + ["front", "back", "left", "right", "top", "bottom"].index(side)
    ) // 4
    u0, v0 = 0.035 + column * 0.245, 0.035 + row * 0.315
    width, height = 0.18, 0.245
    if side == "front":
        local_u, local_v = (point[0] - (x - hx)) / (2 * hx), ((y + hy) - point[1]) / (2 * hy)
    elif side == "back":
        local_u, local_v = ((x + hx) - point[0]) / (2 * hx), ((y + hy) - point[1]) / (2 * hy)
    elif side in ("left", "right"):
        local_u, local_v = ((z + hz) - point[2]) / (2 * hz), ((y + hy) - point[1]) / (2 * hy)
    elif side == "top":
        local_u, local_v = (point[0] - (x - hx)) / (2 * hx), (point[2] - (z - hz)) / (2 * hz)
    else:
        local_u, local_v = ((x + hx) - point[0]) / (2 * hx), (point[2] - (z - hz)) / (2 * hz)
    return u0 + width * local_u, v0 + height * local_v


def _work_point(manifest, point):
    matrix = np.asarray(manifest["world_to_work"], dtype=np.float64).reshape(4, 4)
    transformed = matrix @ np.array([*point, 1.0])
    return transformed[:3] / transformed[3]


def _image_point(view, work_point):
    matrix = np.asarray(view["image_from_work"], dtype=np.float64).reshape(3, 4)
    return (matrix @ np.array([*work_point, 1.0]))[:2]


def _inside_mask(folder, role):
    with Image.open(folder / role / "mask.png") as source:
        return np.asarray(source.convert("L")) >= 128


def _painted_views(folder, manifest, roles):
    views = {view["id"]: view for view in manifest["views"]}
    result = {}
    for role in roles:
        with Image.open(folder / role / "guide.png") as source:
            pixels = np.empty((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
            pixels[:] = BACKGROUND
        mask = _inside_mask(folder, role)
        pixels[mask] = VIEW_COLORS[role]
        if role == "right":
            right_camera = views["right"]

            def projected(point):
                xy = _image_point(right_camera, _work_point(manifest, point))
                return tuple(np.rint(xy).astype(int))

            arrow = (
                (1.0, 0.55, 0.0),
                (1.0, 0.15, 0.26),
                (1.0, 0.15, 0.08),
                (1.0, -0.38, 0.08),
                (1.0, -0.38, -0.08),
                (1.0, 0.15, -0.08),
                (1.0, 0.15, -0.26),
            )
            frame = Image.fromarray(pixels)
            draw = ImageDraw.Draw(frame)
            draw.polygon([projected(point) for point in arrow], fill=ARROW_COLOR)
            marker = (
                (1.0, 0.27, 0.12),
                (1.0, 0.27, 0.21),
                (1.0, 0.36, 0.21),
                (1.0, 0.36, 0.12),
            )
            draw.polygon([projected(point) for point in marker], fill=MARKER_COLOR)

            handle_face = (
                (HANDLE_CENTER[0] + HANDLE_EXTENTS[0] / 2, -HANDLE_EXTENTS[1] / 2, -HANDLE_EXTENTS[2] / 2),
                (HANDLE_CENTER[0] + HANDLE_EXTENTS[0] / 2, -HANDLE_EXTENTS[1] / 2, HANDLE_EXTENTS[2] / 2),
                (HANDLE_CENTER[0] + HANDLE_EXTENTS[0] / 2, HANDLE_EXTENTS[1] / 2, HANDLE_EXTENTS[2] / 2),
                (HANDLE_CENTER[0] + HANDLE_EXTENTS[0] / 2, HANDLE_EXTENTS[1] / 2, -HANDLE_EXTENTS[2] / 2),
            )
            draw.polygon([projected(point) for point in handle_face], fill=HANDLE_COLOR)
            pixels = np.asarray(frame).copy()
            pixels[~mask] = BACKGROUND
        result[role] = Image.fromarray(pixels, mode="RGB")
    return result


def _atlas_pixel(path, uv):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    height, width = pixels.shape[:2]
    x = int(np.clip(np.floor(uv[0] * width), 0, width - 1))
    y = int(np.clip(np.floor(uv[1] * height), 0, height - 1))
    return pixels[y, x]


def _coverage_pixel(path, uv):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"))
    height, width = pixels.shape[:2]
    x = int(np.clip(np.floor(uv[0] * width), 0, width - 1))
    y = int(np.clip(np.floor(uv[1] * height), 0, height - 1))
    return pixels[y, x]


def _oriented_triangles(glb):
    scene = trimesh.load_scene(BytesIO(glb), file_type="glb", process=False, allow_remote=False)
    mesh = scene.to_geometry()
    triangles = mesh.vertices[mesh.faces]
    keys = []
    for triangle in triangles:
        corners = [tuple(np.round(point.astype(np.float64), 7)) for point in triangle]
        keys.append(min(tuple(corners[i:] + corners[:i]) for i in range(3)))
    return Counter(keys), mesh.bounds.copy()


def test_control_box_multiview_painting_preserves_projection_and_mesh(tmp_path):
    from app.mesh_paint import prepare, project

    glb = build_control_glb()
    source_path = tmp_path / "control_box.glb"
    source_path.write_bytes(glb)

    run_four = tmp_path / "four_views"
    four = prepare(run_four, glb, "fixture-version", atlas_size=ATLAS_SIZE, frame_size=FRAME_SIZE)
    four_images = _painted_views(run_four, four, ("front", "back", "left", "right"))
    four_result = project(run_four, four, four_images)

    top_uv = _uv_probe("box_top", (0.0, BOX_EXTENTS[1] / 2, 0.0))
    bottom_uv = _uv_probe("box_bottom", (0.0, -BOX_EXTENTS[1] / 2, 0.0))
    for point in (top_uv, bottom_uv):
        assert np.array_equal(_coverage_pixel(run_four / "coverage.png", point), (150, 150, 150))
    assert 0 < four_result["projected_texels"] < four_result["occupied_texels"]
    assert four_result["conflict_texels"] >= 0

    run_six = tmp_path / "six_views_a"
    six = prepare(run_six, glb, "fixture-version", atlas_size=ATLAS_SIZE, frame_size=FRAME_SIZE)
    six_images = _painted_views(run_six, six, ("front", "back", "left", "right", "top", "bottom"))
    six_result = project(run_six, six, six_images)

    assert np.array_equal(_coverage_pixel(run_six / "coverage.png", top_uv), (44, 178, 112))
    assert np.array_equal(_coverage_pixel(run_six / "coverage.png", bottom_uv), (44, 178, 112))
    assert 0 < six_result["projected_texels"] <= six_result["occupied_texels"]
    assert six_result["conflict_texels"] >= 0
    contribution_ids = set(six_result["view_contributions"])
    assert contribution_ids == {"front", "back", "left", "right", "top", "bottom"}

    arrow_tip = _atlas_pixel(
        run_six / "base_color.png",
        _uv_probe("box_right", (1.0, 0.45, 0.0)),
    )
    arrow_stem = _atlas_pixel(
        run_six / "base_color.png",
        _uv_probe("box_right", (1.0, -0.28, 0.0)),
    )
    left_marker = _atlas_pixel(
        run_six / "base_color.png",
        _uv_probe("box_right", (1.0, 0.315, 0.165)),
    )
    mirrored_marker = _atlas_pixel(
        run_six / "base_color.png",
        _uv_probe("box_right", (1.0, 0.315, -0.165)),
    )
    assert np.array_equal(arrow_tip, ARROW_COLOR)
    assert np.array_equal(arrow_stem, ARROW_COLOR)
    assert np.array_equal(left_marker, MARKER_COLOR)
    assert not np.array_equal(mirrored_marker, MARKER_COLOR)

    visible_handle = _atlas_pixel(
        run_six / "base_color.png",
        _uv_probe("handle_right", (HANDLE_CENTER[0] + HANDLE_EXTENTS[0] / 2, 0.0, 0.0)),
    )
    hidden_wall = _atlas_pixel(
        run_six / "base_color.png",
        _uv_probe("box_right", (1.0, 0.0, 0.0)),
    )
    assert np.array_equal(visible_handle, HANDLE_COLOR)
    assert not np.array_equal(hidden_wall, HANDLE_COLOR)

    source_triangles, source_bounds = _oriented_triangles(glb)
    output_glb = (run_six / "textured.glb").read_bytes()
    painted_triangles, painted_bounds = _oriented_triangles(output_glb)
    assert painted_triangles == source_triangles
    assert np.allclose(painted_bounds, source_bounds, atol=1e-7)

    run_repeat = tmp_path / "six_views_repeat"
    repeated = prepare(run_repeat, glb, "fixture-version", atlas_size=ATLAS_SIZE, frame_size=FRAME_SIZE)
    repeated_images = _painted_views(
        run_repeat, repeated, ("front", "back", "left", "right", "top", "bottom")
    )
    repeated_result = project(run_repeat, repeated, repeated_images)
    assert (run_six / "base_color.png").read_bytes() == (
        run_repeat / "base_color.png"
    ).read_bytes()
    assert (run_six / "coverage.png").read_bytes() == (
        run_repeat / "coverage.png"
    ).read_bytes()
    assert six_result["projected_texels"] == repeated_result["projected_texels"]
    assert six_result["conflict_texels"] == repeated_result["conflict_texels"]

    tampered = tmp_path / "tampered_depth"
    tampered_manifest = prepare(
        tampered, glb, "fixture-version", atlas_size=ATLAS_SIZE, frame_size=FRAME_SIZE
    )
    tampered_images = _painted_views(
        tampered, tampered_manifest, ("front", "back", "left", "right", "top", "bottom")
    )
    depth_path = tampered / "right" / "depth.npy"
    depth = np.load(depth_path)
    valid = np.isfinite(depth)
    assert valid.any()
    depth[valid] *= -1
    np.save(depth_path, depth)
    try:
        project(tampered, tampered_manifest, tampered_images)
    except ValueError:
        pass
    else:
        raise AssertionError("A depth map with an invalidated fingerprint must be rejected")
