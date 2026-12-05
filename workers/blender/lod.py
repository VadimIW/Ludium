#!/usr/bin/env python3
"""
Ludium Blender Worker - lod.py
Headless Level of Detail (LOD) generator for Blender.
Generates one LOD per ratio (default LOD0 100%, LOD1 50%, LOD2 25%, LOD3 10%).
Usage:
    blender --background --python workers/blender/lod.py -- --input path/to/model.glb --output-dir path/to/lods/
"""

import sys
import os
import json
import argparse

def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Ludium Blender LOD Generation Worker")
    parser.add_argument("--input", "-i", required=True, help="Input 3D model file (.glb, .gltf, .obj, .fbx)")
    parser.add_argument("--output-dir", "-o", required=True, help="Directory to save generated LOD files")
    parser.add_argument(
        "--ratios",
        default="1.0,0.5,0.25,0.1",
        help="Comma-separated face ratios, one per LOD level starting at LOD0 (e.g. 1.0,0.5,0.25,0.1)",
    )
    return parser.parse_args(argv)


def parse_ratios(text):
    ratios = [float(r) for r in text.split(",") if r.strip()]
    if not ratios or any(r <= 0 or r > 1 for r in ratios):
        raise ValueError(f"LOD ratios must be in (0, 1]: {text}")
    return ratios

def clean_scene():
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)

def load_model(filepath):
    import bpy
    ext = os.path.splitext(filepath)[1].lower()
    if ext in [".glb", ".gltf"]:
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".obj":
        try:
            bpy.ops.wm.obj_import(filepath=filepath)
        except AttributeError:
            bpy.ops.import_scene.obj(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
    else:
        raise ValueError(f"Unsupported input file extension: {ext}")

def export_model(filepath):
    import bpy
    ext = os.path.splitext(filepath)[1].lower()
    if ext in [".glb", ".gltf"]:
        bpy.ops.export_scene.gltf(
            filepath=filepath,
            export_format='GLB' if ext == '.glb' else 'GLTF_SEPARATE',
            use_selection=False
        )
    elif ext == ".obj":
        try:
            bpy.ops.wm.obj_export(filepath=filepath)
        except AttributeError:
            bpy.ops.export_scene.obj(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.export_scene.fbx(filepath=filepath)
    else:
        raise ValueError(f"Unsupported export file extension: {ext}")

def generate_lods(input_file, output_dir, ratios):
    import bpy
    os.makedirs(output_dir, exist_ok=True)
    base_name, ext = os.path.splitext(os.path.basename(input_file))
    if not ext:
        ext = ".glb"

    lod_ratios = [(f"LOD{i}", ratio) for i, ratio in enumerate(ratios)]

    results = []

    for lod_name, ratio in lod_ratios:
        clean_scene()
        load_model(input_file)
        mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']

        if ratio < 1.0:
            for obj in mesh_objects:
                bpy.context.view_layer.objects.active = obj
                obj.select_set(True)
                mod = obj.modifiers.new(name=f"Decimate_{lod_name}", type='DECIMATE')
                mod.decimate_type = 'COLLAPSE'
                mod.ratio = ratio
                bpy.ops.object.modifier_apply(modifier=mod.name)

        out_path = os.path.join(output_dir, f"{base_name}_{lod_name.lower()}{ext}")
        export_model(out_path)

        final_faces = sum(len(o.data.polygons) for o in mesh_objects)
        final_verts = sum(len(o.data.vertices) for o in mesh_objects)

        results.append({
            "lod": lod_name,
            "ratio": ratio,
            "filepath": out_path,
            "face_count": final_faces,
            "vertex_count": final_verts
        })

    return results

def main():
    args = parse_args()
    input_file = os.path.abspath(args.input)
    output_dir = os.path.abspath(args.output_dir)

    if not os.path.exists(input_file):
        report = {"success": False, "error": f"Input file not found: {input_file}"}
        print("---LUDIUM_LOD_BEGIN---")
        print(json.dumps(report, indent=2))
        print("---LUDIUM_LOD_END---")
        sys.exit(1)

    has_error = False
    try:
        lod_results = generate_lods(input_file, output_dir, parse_ratios(args.ratios))
        report = {
            "success": True,
            "input": input_file,
            "output_dir": output_dir,
            "lods": lod_results
        }
    except Exception as e:
        has_error = True
        report = {
            "success": False,
            "error": str(e),
            "input": input_file
        }

    print("---LUDIUM_LOD_BEGIN---")
    print(json.dumps(report, indent=2))
    print("---LUDIUM_LOD_END---")

    if has_error:
        sys.exit(1)

if __name__ == "__main__":
    main()
