#!/usr/bin/env python3
"""Verify GLB vertex splits that exist only for a baked texture's second UV set.

Usage:
    blender --background --python-exit-code 1 \
      --python workers/blender/tests/verify_uv_attribute_classification.py -- \
      --output-dir target/uv-attribute-fixture
"""

import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


WORKERS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKERS_DIR))
from analyze import uv_coverage


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Check secondary UV splits in a textured GLB.")
    parser.add_argument("--blender", default=bpy.app.binary_path, help="Blender executable for analyze.py.")
    parser.add_argument("--output-dir", help="Where to save the generated fixture and result JSON.")
    return parser.parse_args(argv)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def create_fixture(output):
    reset_scene()
    vertices = [
        (-1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (-1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 1.0, 0.0),
    ]
    mesh = bpy.data.meshes.new("two_coplanar_faces")
    mesh.from_pydata(vertices, [], [(0, 1, 4, 3), (1, 2, 5, 4)])
    mesh.update()

    continuous_uv = mesh.uv_layers.new(name="DefaultUV")
    baked_uv = mesh.uv_layers.new(name="BakedUV")
    uv_values = {
        continuous_uv.name: (
            {0: (0.0, 0.0), 1: (0.25, 0.0), 4: (0.25, 1.0), 3: (0.0, 1.0)},
            {1: (0.25, 0.0), 2: (0.5, 0.0), 5: (0.5, 1.0), 4: (0.25, 1.0)},
        ),
        baked_uv.name: (
            {0: (0.0, 0.0), 1: (0.5, 0.0), 4: (0.5, 1.0), 3: (0.0, 1.0)},
            {1: (0.75, 0.0), 2: (1.0, 0.0), 5: (1.0, 1.0), 4: (0.75, 1.0)},
        ),
    }
    for face_index, polygon in enumerate(mesh.polygons):
        for loop_index in polygon.loop_indices:
            vertex_index = mesh.loops[loop_index].vertex_index
            continuous_uv.data[loop_index].uv = uv_values[continuous_uv.name][face_index][vertex_index]
            baked_uv.data[loop_index].uv = uv_values[baked_uv.name][face_index][vertex_index]

    image = bpy.data.images.new("Baked color", width=4, height=4, alpha=False)
    pixels = []
    for y in range(4):
        for x in range(4):
            pixels.extend((0.2 + 0.15 * x, 0.3 + 0.12 * y, 0.45, 1.0))
    image.pixels.foreach_set(pixels)
    image.pack()

    material = bpy.data.materials.new("Baked secondary UV")
    texture = material.node_tree.nodes.new("ShaderNodeTexImage")
    texture.image = image
    uv_map = material.node_tree.nodes.new("ShaderNodeUVMap")
    uv_map.uv_map = baked_uv.name
    shader = material.node_tree.nodes.get("Principled BSDF")
    material.node_tree.links.new(uv_map.outputs["UV"], texture.inputs["Vector"])
    material.node_tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])
    mesh.materials.append(material)

    obj = bpy.data.objects.new("two_coplanar_faces", mesh)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(output), export_format="GLB")
    if not output.is_file():
        raise AssertionError(f"Fixture exporter did not create {output}")


def read_glb(path):
    data = path.read_bytes()
    magic, version, byte_length, json_length, json_type = struct.unpack_from("<4sIII4s", data)
    if (magic, version, byte_length, json_type) != (b"glTF", 2, len(data), b"JSON"):
        raise AssertionError("Fixture is not a valid GLB 2.0 container")
    document = json.loads(data[20:20 + json_length])
    binary_length, binary_type = struct.unpack_from("<I4s", data, 20 + json_length)
    if binary_type != b"BIN\0" or 28 + json_length + binary_length != len(data):
        raise AssertionError("Fixture has an invalid GLB binary chunk")
    binary = data[28 + json_length:]
    return document, binary


def accessor(document, binary, index):
    item = document["accessors"][index]
    view = document["bufferViews"][item["bufferView"]]
    component_formats = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2),
                         5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    code, width = component_formats[item["componentType"]]
    channels = components[item["type"]]
    stride = view.get("byteStride", channels * width)
    start = view.get("byteOffset", 0) + item.get("byteOffset", 0)
    return [
        struct.unpack_from("<" + code * channels, binary, start + row * stride)
        for row in range(item["count"])
    ]


def count_secondary_uv_splits(document, binary):
    primitive = document["meshes"][0]["primitives"][0]
    attributes = primitive["attributes"]
    expected_attributes = ("POSITION", "NORMAL", "TEXCOORD_0", "TEXCOORD_1")
    missing = [name for name in expected_attributes if name not in attributes]
    if missing:
        raise AssertionError(f"Fixture does not preserve the required GLB attributes: {missing}")

    values = {name: accessor(document, binary, attributes[name]) for name in expected_attributes}
    groups = {}
    for index in range(len(values["POSITION"])):
        key = tuple(round(float(c), 6) for c in (
            *values["POSITION"][index],
            *values["NORMAL"][index],
            *values["TEXCOORD_0"][index],
        ))
        groups.setdefault(key, []).append(index)

    seam_positions = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        secondary_uvs = {
            tuple(round(float(c), 6) for c in values["TEXCOORD_1"][index])
            for index in indices
        }
        if len(secondary_uvs) > 1:
            seam_positions += 1
    return seam_positions, attributes


def analysis_report(blender, filepath):
    command = [
        blender, "--background", "--python-exit-code", "1",
        "--python", str(WORKERS_DIR / "analyze.py"),
        "--", "--input", str(filepath),
    ]
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", check=False,
    )
    begin = "---LUDIUM_ANALYSIS_BEGIN---"
    end = "---LUDIUM_ANALYSIS_END---"
    if completed.returncode != 0 or begin not in completed.stdout or end not in completed.stdout:
        raise AssertionError(f"analyze.py failed ({completed.returncode}):\n{completed.stdout[-5000:]}")
    payload = completed.stdout.split(begin, 1)[1].split(end, 1)[0].strip()
    report = json.loads(payload)
    if report.get("error"):
        raise AssertionError(f"analyze.py reported an error: {report['error']}")
    return report, completed.stdout


def import_uv_coverage(filepath, report):
    reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(filepath))
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if len(objects) != 1:
        raise AssertionError(f"Expected one imported mesh, found {len(objects)}")

    obj = objects[0]
    material_uv_names = set()
    for material in obj.data.materials:
        if material is None or not material.node_tree:
            continue
        for node in material.node_tree.nodes:
            if node.type != "TEX_IMAGE" or not node.image:
                continue
            vector_input = node.inputs.get("Vector")
            if vector_input is None:
                continue
            for link in vector_input.links:
                if link.from_node.type == "UVMAP":
                    material_uv_names.add(link.from_node.uv_map)
    if len(material_uv_names) != 1:
        raise AssertionError(f"Could not identify the material's UV set: {sorted(material_uv_names)}")

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    ordered_layers = list(obj.data.uv_layers)
    if len(ordered_layers) < 2:
        raise AssertionError("Imported mesh does not expose both glTF UV sets")
    default_uv_name = ordered_layers[0].name
    expected_uv_name = ordered_layers[1].name
    if next(iter(material_uv_names)) != expected_uv_name:
        raise AssertionError(
            "The baked material did not retain the second UV set: "
            f"material uses {sorted(material_uv_names)}, imported order is {[layer.name for layer in ordered_layers]}"
        )
    mesh_layers = {layer.name: layer for layer in ordered_layers}
    expected_name = next(iter(material_uv_names))
    if expected_name not in mesh_layers:
        raise AssertionError(f"The baked material's UV set {expected_name!r} is missing")

    measured = {}
    for name, layer in mesh_layers.items():
        bmesh_layer = bm.loops.layers.uv.get(name)
        if bmesh_layer is None:
            raise AssertionError(f"Could not read UV set {name!r} from BMesh")
        measured[name] = uv_coverage(bm.faces, bmesh_layer)[0]
    active_name = next((layer.name for layer in obj.data.uv_layers if layer.active), None)
    return {
        "material_uv_names": sorted(material_uv_names),
        "texture_uv_coverage": measured[expected_name],
        "uv_coverage_by_layer": measured,
        "default_uv_name": default_uv_name,
        "active_uv_name": active_name,
        "analyzer_uv_coverage": report["uv_coverage"],
    }


def main():
    args = parse_args()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else Path(
        tempfile.mkdtemp(prefix="ludium-secondary-uv-")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / "secondary_uv_seam.glb"
    create_fixture(filepath)

    document, binary = read_glb(filepath)
    material = document["materials"][0]
    texture_info = material["pbrMetallicRoughness"]["baseColorTexture"]
    texcoord = texture_info.get("texCoord", 0)
    if texcoord != 1:
        raise AssertionError(f"Baked base-color material references TEXCOORD_{texcoord}, expected TEXCOORD_1")

    seam_positions, attributes = count_secondary_uv_splits(document, binary)
    if seam_positions != 2:
        raise AssertionError(f"Expected two positions split only by TEXCOORD_1, found {seam_positions}")

    report, analyzer_log = analysis_report(args.blender, filepath)
    metrics = {key: report.get(key) for key in
               ("split_vertices", "duplicate_vertices", "has_uv", "uv_coverage", "uv_overlap",
                "uv_out_of_bounds", "uv_islands", "material_count")}
    if report.get("duplicate_vertices") != 0:
        raise AssertionError(f"The secondary UV seam was incorrectly labelled as duplicates: {metrics}")
    if report.get("split_vertices") != 2:
        raise AssertionError(f"Expected two UV-seam split vertices, found {metrics}")

    coverage = import_uv_coverage(filepath, report)
    if coverage["texture_uv_coverage"] <= coverage["uv_coverage_by_layer"][coverage["default_uv_name"]]:
        raise AssertionError(f"Texture UV fixture does not distinguish its mapping from TEXCOORD_0: {coverage}")
    if abs(coverage["analyzer_uv_coverage"] - coverage["texture_uv_coverage"]) > 1e-6:
        raise AssertionError(
            "The Doctor UV metric does not follow the baked material's texture UV set: "
            f"{coverage}"
        )

    result = {
        "status": "ok",
        "blender_version": bpy.app.version_string,
        "glb": str(filepath),
        "baked_material_texcoord": texcoord,
        "glb_attributes": attributes,
        "same_position_normal_texcoord0_positions_different_texcoord1": seam_positions,
        "analyzer_metrics": metrics,
        "texture_uv_check": coverage,
        "analyzer_log_tail": analyzer_log.splitlines()[-12:],
    }
    report_path = output_dir / "uv_attribute_classification.json"
    report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"SECONDARY_UV_CLASSIFICATION_OK {report_path}")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
