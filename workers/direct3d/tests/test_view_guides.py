from io import BytesIO
from zipfile import ZipFile

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from app.view_guides import CAMERAS, SIZE, _camera, render_guides


def asymmetric_mesh() -> trimesh.Trimesh:
    body = trimesh.creation.box(extents=(1, 1, 1))
    crown = trimesh.creation.box(extents=(0.24, 0.14, 0.25))
    crown.apply_translation((-0.65, 0.55, 0.12))
    heel = trimesh.creation.box(extents=(0.18, 0.14, 0.32))
    heel.apply_translation((-0.68, -0.55, -0.08))
    return trimesh.util.concatenate((body, crown, heel))


def concept_from_mesh(mesh: trimesh.Trimesh) -> Image.Image:
    extent = (mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0)).max()
    vertices = (mesh.vertices - (mesh.vertices.min(axis=0) + mesh.vertices.max(axis=0)) / 2) / extent
    _, _, visible, *_ = _camera(vertices.astype(np.float32), mesh.faces, *CAMERAS["front"], SIZE)
    image = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    image[:, :, :3] = 220
    image[visible >= 0, :3] = (186, 98, 42)
    image[visible >= 0, 3] = 255
    return Image.fromarray(image)


def rgba_guide(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    with Image.open(BytesIO(data)) as decoded:
        image = np.asarray(decoded)
    return image[:, :, :3], image[:, :, 3] > 0


def test_camera_axes_look_at_opposite_faces_and_keep_orthographic_scale():
    mesh = trimesh.creation.box()
    vertices = mesh.vertices.astype(np.float32)
    faces = mesh.faces.astype(np.int32)
    norms = mesh.face_normals

    for view, (direction, up) in CAMERAS.items():
        projection, _, visible, *_ = _camera(vertices, faces, direction, up, SIZE)
        seen_normals = norms[np.unique(visible[visible >= 0])]
        axis = np.argmax(np.abs(np.asarray(direction)))
        assert np.all(np.sign(seen_normals[:, axis]) == np.sign(direction[axis])), view
        projected = projection[faces].reshape(-1, 3)
        span = np.ptp(projected[:, :2], axis=0)
        assert np.allclose(span, span[0], atol=1e-4), view
        assert np.isclose(span[0], SIZE * 0.76, atol=1.5), view


def test_mesh_guide_archive_preserves_order_scale_and_top_bottom_geometry():
    mesh = asymmetric_mesh()
    glb = mesh.export(file_type="glb")
    bundle = render_guides(glb, concept_from_mesh(mesh))

    with ZipFile(BytesIO(bundle)) as archive:
        assert archive.namelist() == [f"{name}.png" for name in CAMERAS]
        masks = {}
        masks_by_view = {}
        for view in CAMERAS:
            rgb, mask = rgba_guide(archive.read(f"{view}.png"))
            ys, xs = np.where(mask)
            assert len(xs) > 10_000
            masks[view] = (xs.min(), ys.min(), xs.max(), ys.max())
            masks_by_view[view] = mask

    for first, second in (("front", "back"), ("left", "right"), ("top", "bottom")):
        assert np.allclose(masks[first], masks[second], atol=2), (first, second, masks)
    assert np.count_nonzero(masks_by_view["top"] ^ masks_by_view["bottom"]) > 500


def test_guide_rejects_non_glb_and_edge_on_mesh():
    reference = Image.new("RGBA", (64, 64), (220, 220, 220, 255))
    try:
        render_guides(b"not a GLB", reference)
    except ValueError as error:
        assert "GLB" in str(error)
    else:
        raise AssertionError("Expected invalid GLB to be rejected")

    triangle = trimesh.Trimesh(vertices=[[-1, 0, 0], [1, 0, 0], [0, 0.2, 0]], faces=[[0, 1, 2]])
    glb = triangle.export(file_type="glb")
    reference = Image.new("RGBA", (SIZE, SIZE), (220, 220, 220, 255))
    draw = ImageDraw.Draw(reference)
    draw.ellipse((300, 240, 460, 520), fill=(220, 220, 220, 255))
    try:
        render_guides(glb, reference)
    except ValueError as error:
        assert "edge-on" in str(error)
    else:
        raise AssertionError("Expected edge-on view to be rejected")
