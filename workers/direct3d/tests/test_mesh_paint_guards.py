"""CPU guards for mesh-paint inputs and review metrics."""

from io import BytesIO
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest
from scipy import ndimage

from app.paint_glb import PaintGlb
from app.paint_sessions import review_metrics
from app.mesh_paint import prepare, project


_FIXTURE_SPEC = importlib.util.spec_from_file_location(
    "paint_projection_fixture", Path(__file__).with_name("test_mesh_paint_projection.py")
)
_FIXTURE = importlib.util.module_from_spec(_FIXTURE_SPEC)
_FIXTURE_SPEC.loader.exec_module(_FIXTURE)
ATLAS_SIZE = _FIXTURE.ATLAS_SIZE
BACKGROUND = _FIXTURE.BACKGROUND
FRAME_SIZE = _FIXTURE.FRAME_SIZE
HANDLE_CENTER = _FIXTURE.HANDLE_CENTER
HANDLE_EXTENTS = _FIXTURE.HANDLE_EXTENTS
HANDLE_COLOR = _FIXTURE.HANDLE_COLOR
VIEW_COLORS = _FIXTURE.VIEW_COLORS
_image_point = _FIXTURE._image_point
_inside_mask = _FIXTURE._inside_mask
_painted_views = _FIXTURE._painted_views
_work_point = _FIXTURE._work_point
build_control_glb = _FIXTURE.build_control_glb


def _embedded_texture(glb):
    image = BytesIO()
    Image.new("RGB", (4, 4), (75, 120, 160)).save(image, format="PNG")
    return PaintGlb(glb).texture(image.getvalue())


def _overlap_uv_with_texture(glb):
    mesh = PaintGlb(_embedded_texture(glb))
    for primitive, *_ in mesh.parts:
        attributes = primitive["attributes"]
        accessor = attributes["TEXCOORD_0"]
        uv = mesh.array(accessor).copy()
        square = np.array(
            ((0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)),
            dtype=uv.dtype,
        )
        uv[:] = np.tile(square, (len(uv) // 4, 1))
        descriptor = mesh.doc["accessors"][accessor]
        attributes["TEXCOORD_0"] = mesh.put_array(uv, descriptor, 34962)
    return mesh.encode()


def _vertex_color_glb(glb):
    mesh = PaintGlb(glb)
    for primitive, *_ in mesh.parts:
        attributes = primitive["attributes"]
        vertex_count = len(mesh.array(attributes["POSITION"]))
        colors = np.full((vertex_count, 4), 255, dtype=np.uint8)
        attributes["COLOR_0"] = mesh.put_array(
            colors,
            {"type": "VEC4", "componentType": 5121, "normalized": True},
            34962,
        )
    return mesh.encode()


def _depth_consistent_view(folder, manifest):
    mask = _inside_mask(folder, "right")
    frame = Image.new("RGB", (FRAME_SIZE, FRAME_SIZE), BACKGROUND)
    pixels = np.asarray(frame).copy()
    pixels[mask] = VIEW_COLORS["right"]
    frame = Image.fromarray(pixels)
    draw = ImageDraw.Draw(frame)
    view = next(record for record in manifest["views"] if record["id"] == "right")

    def project_point(point):
        screen = _image_point(view, _work_point(manifest, point))
        return tuple(np.rint(screen).astype(int))

    x = HANDLE_CENTER[0] + HANDLE_EXTENTS[0] / 2
    corners = (
        (x, -HANDLE_EXTENTS[1] / 2, -HANDLE_EXTENTS[2] / 2),
        (x, -HANDLE_EXTENTS[1] / 2, HANDLE_EXTENTS[2] / 2),
        (x, HANDLE_EXTENTS[1] / 2, HANDLE_EXTENTS[2] / 2),
        (x, HANDLE_EXTENTS[1] / 2, -HANDLE_EXTENTS[2] / 2),
    )
    draw.polygon([project_point(point) for point in corners], fill=HANDLE_COLOR)
    result = np.asarray(frame).copy()
    result[~mask] = BACKGROUND
    return Image.fromarray(result)


def _shift_handle(frame, mask, shift):
    pixels = np.asarray(frame).copy()
    handle = np.all(pixels == HANDLE_COLOR, axis=2)
    pixels[handle] = VIEW_COLORS["right"]
    moved = ndimage.shift(handle.astype(np.uint8), (0, shift), order=0, mode="constant") > 0
    pixels[moved & mask] = HANDLE_COLOR
    return Image.fromarray(pixels)


def test_mesh_paint_input_guards_and_style_review_metrics(tmp_path):
    glb = build_control_glb()
    original_path = tmp_path / "source.glb"
    original_path.write_bytes(glb)
    source_digest = hashlib.sha256(original_path.read_bytes()).hexdigest()

    valid_folder = tmp_path / "valid"
    manifest = prepare(
        valid_folder,
        glb,
        "source-version",
        atlas_size=ATLAS_SIZE,
        frame_size=FRAME_SIZE,
    )
    assert manifest["uv_preparation"] == "existing"
    assert manifest["uv_sha256"]
    assert (valid_folder / "prepared.glb").is_file()
    accepted = _painted_views(valid_folder, manifest, ("front",))

    version_mismatch = dict(manifest, mesh_version_id="different-version")
    with pytest.raises(ValueError, match="Projection package mismatch: mesh_version_id"):
        project(valid_folder, version_mismatch, accepted)
    assert not (valid_folder / "base_color.png").exists()

    wrong_size = dict(accepted, front=Image.new("RGB", (FRAME_SIZE - 1, FRAME_SIZE), (120, 80, 40)))
    with pytest.raises(ValueError, match="styled frame dimensions changed"):
        project(valid_folder, manifest, wrong_size)
    assert not (valid_folder / "base_color.png").exists()

    overlap_glb = _overlap_uv_with_texture(glb)
    overlap_folder = tmp_path / "overlapping_uv_with_existing_map"
    with pytest.raises(ValueError, match="overlapping UV0.*existing maps depend on this UV set"):
        prepare(overlap_folder, overlap_glb, "source-version", atlas_size=ATLAS_SIZE, frame_size=FRAME_SIZE)
    assert not (overlap_folder / "prepared.glb").exists()

    vertex_color_glb = _vertex_color_glb(glb)
    vertex_color_folder = tmp_path / "vertex_colors"
    with pytest.raises(ValueError, match="COLOR_0"):
        prepare(vertex_color_folder, vertex_color_glb, "source-version", atlas_size=ATLAS_SIZE, frame_size=FRAME_SIZE)
    assert not (vertex_color_folder / "prepared.glb").exists()
    assert hashlib.sha256(original_path.read_bytes()).hexdigest() == source_digest
    assert original_path.read_bytes() == glb

    view = next(record for record in manifest["views"] if record["id"] == "right")
    correct = _depth_consistent_view(valid_folder, manifest)
    aligned_metrics = review_metrics(valid_folder, view, correct)
    assert not aligned_metrics["reasons"], aligned_metrics
    assert aligned_metrics["silhouette_iou"] >= 0.99
    assert aligned_metrics["internal_edge_support"] is not None
    assert aligned_metrics["internal_edge_support"] >= 0.55

    mask = _inside_mask(valid_folder, "right")
    shifted_silhouette = ndimage.shift(mask.astype(np.uint8), (0, 30), order=0, mode="constant") > 0
    silhouette_pixels = np.full((FRAME_SIZE, FRAME_SIZE, 3), BACKGROUND, dtype=np.uint8)
    silhouette_pixels[shifted_silhouette] = VIEW_COLORS["right"]
    silhouette_metrics = review_metrics(valid_folder, view, Image.fromarray(silhouette_pixels))
    assert any("Silhouette IoU" in reason for reason in silhouette_metrics["reasons"]), silhouette_metrics

    shifted_handle = _shift_handle(correct, mask, 12)
    handle_metrics = review_metrics(valid_folder, view, shifted_handle)
    assert any("internal depth edges" in reason for reason in handle_metrics["reasons"]), handle_metrics
