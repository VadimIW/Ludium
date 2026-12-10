"""Headless CPU regression: six known colors must land on the cube's six correct faces."""

import tempfile
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paint_projection import CAMERAS, SurfaceAtlas
from texture_with_flux import ATLAS_NAME, attach_base_color, save_png, unwrap
from export import clean_scene, export_model, load_model

clean_scene()
bpy.ops.mesh.primitive_cube_add(size=1, location=(3, -2, 1))
cube = bpy.context.active_object
cube.data.uv_layers.remove(cube.data.uv_layers.active)
uv_name = unwrap([cube], 128)
atlas = SurfaceAtlas([cube], uv_name, 128, 64)
colors = np.asarray([(0.8, 0.1, 0.2), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1)])
views = []


def edit(name, guide, mask, index):
    assert mask.any() and not mask[0, 0]
    assert name == CAMERAS[index][0]
    views.append(name)
    result = guide.copy()
    result[mask] = colors[index]
    return result


coverage = atlas.paint(edit)
assert len(views) == 6 and coverage > 0.99, (views, coverage)
with tempfile.TemporaryDirectory(prefix="ludium-projection-check-") as work:
    directory = Path(work)
    path = directory / (ATLAS_NAME + ".png")
    save_png(path, atlas.color)
    attach_base_color([cube], uv_name, path)
    output = directory / "textured.glb"
    export_model(str(output))
    clean_scene()
    load_model(str(output))
    mesh_object = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    assert np.allclose(mesh_object.matrix_world.translation, (3, -2, 1))
    material = mesh_object.data.materials[0]
    shader = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    texture = shader.inputs["Base Color"].links[0].from_node
    image = texture.image
    assert image.packed_file and tuple(image.size) == (128, 128)
    pixels = np.empty(128 * 128 * 4, dtype=np.float32)
    image.pixels.foreach_get(pixels)
    pixels = pixels.reshape(128, 128, 4)
    uvs = mesh_object.data.uv_layers.active.data
    before = len(mesh_object.data.uv_layers)
    unwrap([mesh_object], 128)
    assert len(mesh_object.data.uv_layers) == before, "Repainting created another UV layer"
    for face in mesh_object.data.polygons:
        uv = np.mean([uvs[i].uv[:] for i in face.loop_indices], axis=0)
        x, y = (uv * 128).astype(int)
        side = np.argmax([np.dot(face.normal, direction) for _, direction, _ in CAMERAS])
        assert np.allclose(pixels[y, x, :3], colors[side], atol=0.01), (side, pixels[y, x])
print(f"Verified the six face colors, embedded UV texture and unchanged pivot; coverage={coverage:.4f}")
