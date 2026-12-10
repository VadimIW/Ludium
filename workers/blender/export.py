#!/usr/bin/env python3
"""
Ludium Blender Worker - export.py
Headless format converter between GLB, OBJ, and FBX for Blender.
Usage:
    blender --background --python workers/blender/export.py -- --input path/to/model.obj --output path/to/model.glb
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

    parser = argparse.ArgumentParser(description="Ludium Blender Format Converter Worker")
    parser.add_argument("--input", "-i", required=True, help="Input 3D model file (.glb, .gltf, .obj, .fbx)")
    parser.add_argument("--output", "-o", required=True, help="Output converted 3D model path (.glb, .gltf, .obj, .fbx)")
    return parser.parse_args(argv)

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
    out_dir = os.path.dirname(os.path.abspath(filepath))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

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
        bpy.ops.export_scene.fbx(filepath=filepath, path_mode='COPY', embed_textures=True)
    else:
        raise ValueError(f"Unsupported export file extension: {ext}")

def main():
    args = parse_args()
    input_file = os.path.abspath(args.input)
    output_file = os.path.abspath(args.output)

    if not os.path.exists(input_file):
        report = {"success": False, "error": f"Input file not found: {input_file}"}
        print("---LUDIUM_EXPORT_BEGIN---")
        print(json.dumps(report, indent=2))
        print("---LUDIUM_EXPORT_END---")
        sys.exit(1)

    has_error = False
    try:
        clean_scene()
        load_model(input_file)
        export_model(output_file)
        report = {
            "success": True,
            "input": input_file,
            "output": output_file,
            "format": os.path.splitext(output_file)[1].lower()
        }
    except Exception as e:
        has_error = True
        report = {
            "success": False,
            "error": str(e),
            "input": input_file
        }

    print("---LUDIUM_EXPORT_BEGIN---")
    print(json.dumps(report, indent=2))
    print("---LUDIUM_EXPORT_END---")

    if has_error:
        sys.exit(1)

if __name__ == "__main__":
    main()
