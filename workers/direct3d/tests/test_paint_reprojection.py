"""CPU regressions for Base Color replacement and flat painted marks."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.mesh_paint import prepare, work_geometry
from app.paint_glb import PaintGlb
from app.paint_materials import Pigments, find_reliefs
from tests.test_mesh_paint_projection import ATLAS_SIZE, FRAME_SIZE, build_control_glb


def _png(size: int, base: tuple[int, int, int], accent: tuple[int, int, int]) -> bytes:
    pixels = np.full((size, size, 3), base, dtype=np.uint8)
    pixels[::2, ::2] = accent
    pixels[1::2, 1::2] = accent
    image = BytesIO()
    Image.fromarray(pixels, mode="RGB").save(image, format="PNG")
    return image.getvalue()


def _without_authored_material(glb: bytes) -> bytes:
    mesh = PaintGlb(glb)
    mesh.doc["materials"] = []
    for data in mesh.doc.get("meshes", []):
        for primitive in data["primitives"]:
            primitive.pop("material", None)

    return mesh.encode()


def _image_bytes(mesh: PaintGlb, index: int) -> bytes:
    view = mesh.doc["bufferViews"][mesh.doc["images"][index]["bufferView"]]
    start = view.get("byteOffset", 0)
    return mesh.bin[start : start + view["byteLength"]]


def _document_without_image_lengths(mesh: PaintGlb) -> dict:
    document = deepcopy(mesh.doc)
    image_view = document["images"][0]["bufferView"]
    document["buffers"][0]["byteLength"] = "unchanged mesh payload"
    document["bufferViews"][image_view]["byteLength"] = "replaceable PNG length"
    return document


def _add_shared_authored_image(glb: bytes, image: bytes) -> tuple[bytes, dict]:
    mesh = PaintGlb(glb)
    view = mesh.append_view(image)
    mesh.doc["images"] = [
        {"name": "Artist authored image", "bufferView": view, "mimeType": "image/png"}
    ]
    mesh.doc["textures"] = [{"source": 0}]
    for material in mesh.doc["materials"]:
        material["pbrMetallicRoughness"]["baseColorTexture"] = {"index": 0, "texCoord": 0}
        material["occlusionTexture"] = {"index": 0}
    authored_materials = deepcopy(mesh.doc["materials"])
    return mesh.encode(), authored_materials


def test_second_paint_replaces_only_the_single_ludium_base_color_atlas():
    source = _without_authored_material(build_control_glb())
    first_png = _png(32, (30, 95, 205), (250, 210, 25))
    second_png = _png(32, (45, 165, 80), (235, 45, 65))

    first_writer = PaintGlb(source)
    first_glb = first_writer.texture(first_png)
    assert first_writer.replaced_base_color is False

    first = PaintGlb(first_glb)
    first_triangles, first_uv = first.arrays()
    image_view = first.doc["images"][0]["bufferView"]
    image_offset = first.doc["bufferViews"][image_view].get("byteOffset", 0)
    assert _image_bytes(first, 0) == first_png
    assert len(first.doc["images"]) == 1
    assert len(first.doc["textures"]) == 1
    assert len(first.doc["materials"]) == 1
    assert first.doc["materials"][0]["name"] == "Painted surface"
    assert first.doc["meshes"][0]["primitives"][0]["material"] == 0

    second_writer = PaintGlb(first_glb)
    second_glb = second_writer.texture(second_png)
    assert second_writer.replaced_base_color is True

    second = PaintGlb(second_glb)
    second_triangles, second_uv = second.arrays()
    assert _image_bytes(second, 0) == second_png
    assert _image_bytes(second, 0) != _image_bytes(first, 0)
    assert len(second.doc["images"]) == len(first.doc["images"]) == 1
    assert len(second.doc["textures"]) == len(first.doc["textures"]) == 1
    assert len(second.doc["materials"]) == len(first.doc["materials"]) == 1
    assert second.doc["materials"] == first.doc["materials"]
    assert second.doc["meshes"] == first.doc["meshes"]
    assert second.doc["nodes"] == first.doc["nodes"]
    assert second.doc["accessors"] == first.doc["accessors"]
    assert second.doc["bufferViews"][:image_view] == first.doc["bufferViews"][:image_view]
    assert _document_without_image_lengths(second) == _document_without_image_lengths(first)
    assert np.array_equal(second_triangles, first_triangles)
    assert np.array_equal(second_uv, first_uv)
    assert np.array_equal(second_triangles, PaintGlb(source).arrays()[0])
    assert second.bin[:image_offset] == first.bin[:image_offset]
    assert second.bin[image_offset : image_offset + len(second_png)] == second_png


def test_repainting_a_shared_authored_image_keeps_the_original_pixels():
    original_png = _png(32, (30, 120, 200), (235, 210, 20))
    first_png = _png(32, (200, 80, 35), (240, 200, 40))
    second_png = _png(32, (35, 155, 80), (220, 40, 170))
    source, authored_materials = _add_shared_authored_image(build_control_glb(), original_png)
    source_mesh = PaintGlb(source)

    first_writer = PaintGlb(source)
    first_glb = first_writer.texture(first_png)
    assert first_writer.replaced_base_color is False

    second_writer = PaintGlb(first_glb)
    second_glb = second_writer.texture(second_png)
    assert second_writer.replaced_base_color is False

    painted = PaintGlb(second_glb)
    assert len(painted.doc["images"]) == len(source_mesh.doc["images"]) + 2
    assert len(painted.doc["textures"]) == len(source_mesh.doc["textures"]) + 2
    assert painted.doc["materials"][: len(authored_materials)] == authored_materials
    assert _image_bytes(source_mesh, 0) == original_png
    assert _image_bytes(painted, 0) == original_png
    assert _image_bytes(painted, 1) == first_png
    assert _image_bytes(painted, 2) == second_png
    assert painted.doc["images"][0] == source_mesh.doc["images"][0]
    assert painted.doc["textures"][0] == {"source": 0}
    assert painted.doc["materials"][0]["occlusionTexture"] == {"index": 0}
    assert painted.doc["materials"][-1]["occlusionTexture"] == {"index": 0}
    assert painted.doc["materials"][-1]["pbrMetallicRoughness"]["baseColorTexture"] == {
        "index": 2,
        "texCoord": 0,
    }


def test_flat_front_sticker_is_not_promoted_to_a_three_dimensional_relief(tmp_path):
    folder = tmp_path / "flat_front_mark"
    manifest = prepare(
        folder,
        build_control_glb(),
        "fixture-version",
        atlas_size=ATLAS_SIZE,
        frame_size=FRAME_SIZE,
    )
    mesh = PaintGlb((folder / "prepared.glb").read_bytes())
    triangles, _ = mesh.arrays()
    triangles, normals, _ = work_geometry(triangles)
    orientation = np.concatenate(
        [np.full(len(faces), sign) for _, _, faces, sign in mesh.parts]
    )
    normals *= orientation[:, None]

    image = np.asarray(Image.open(folder / "front" / "guide.png").convert("RGB")).copy()
    mask = np.asarray(Image.open(folder / "front" / "mask.png").convert("L")) > 0
    y_min, x_min = np.argwhere(mask).min(axis=0)
    y_max, x_max = np.argwhere(mask).max(axis=0) + 1
    sticker_size = 12
    sticker = None
    for y in range(int(y_min) + 5, int(y_max) - sticker_size - 5):
        for x in range(int(x_min) + 5, int(x_min + 0.4 * (x_max - x_min))):
            if mask[y : y + sticker_size, x : x + sticker_size].all():
                sticker = (x, y)
                break
        if sticker is not None:
            break
    assert sticker is not None, "The fixture must expose a flat front patch for the sticker."

    x, y = sticker
    image[y : y + sticker_size, x : x + sticker_size] = (244, 36, 184)
    pigments = Pigments([image], [mask])
    reliefs = find_reliefs(
        folder,
        manifest["views"],
        {"front": image},
        {"front": mask},
        triangles,
        normals,
        pigments,
    )

    assert reliefs == []
