#!/usr/bin/env python3
"""
Ludium Blender Worker - decimate.py
Headless mesh decimation script for Blender.
Reduces polygon count via ratio or target face count.
Usage:
    blender --background --python workers/blender/decimate.py -- --input path/to/model.glb --output path/to/decimated.glb [--ratio 0.5] [--target-faces 5000]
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

    parser = argparse.ArgumentParser(description="Ludium Blender Mesh Decimation Worker")
    parser.add_argument("--input", "-i", required=True, help="Input 3D model file (.glb, .gltf, .obj, .fbx)")
    parser.add_argument("--output", "-o", required=True, help="Decimated output 3D model path")
    parser.add_argument("--ratio", "-r", type=float, default=None, help="Decimation ratio between 0.0 and 1.0")
    parser.add_argument("--target-faces", "-t", type=int, default=None, help="Target face count")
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
        bpy.ops.export_scene.fbx(filepath=filepath)
    else:
        raise ValueError(f"Unsupported export file extension: {ext}")

def collapse_mesh(obj, ratio):
    import bmesh
    import bpy

    if obj.data.users > 1:
        obj.data = obj.data.copy()

    # glTF stores seam and hard-edge vertices separately. Join coincident vertices
    # before collapse so both sides of a seam are simplified together. UVs are per corner.
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    mod = obj.modifiers.new(name="Ludium_Decimate", type='DECIMATE')
    mod.decimate_type = 'COLLAPSE'
    mod.ratio = ratio
    if 'FINISHED' not in bpy.ops.object.modifier_apply(modifier=mod.name):
        raise RuntimeError(f"Decimation failed for {obj.name}")

def decimate_mesh(target_ratio=None, target_faces=None):
    import bpy

    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    total_initial_faces = sum(len(o.data.polygons) for o in mesh_objects)

    ratio = 0.5
    if target_ratio is not None:
        ratio = max(0.01, min(1.0, target_ratio))
    elif target_faces is not None and total_initial_faces > 0:
        ratio = max(0.01, min(1.0, float(target_faces) / float(total_initial_faces)))

    for obj in mesh_objects:
        obj_faces = len(obj.data.polygons)
        if obj_faces == 0:
            continue

        obj_ratio = ratio
        if target_faces is not None and total_initial_faces > 0:
            if obj_faces < 50:
                obj_ratio = 1.0  # Preserve low-poly detail
            else:
                target_for_obj = max(50.0, float(target_faces) * (float(obj_faces) / float(total_initial_faces)))
                obj_ratio = max(0.01, min(1.0, target_for_obj / float(obj_faces)))

        if obj_ratio < 0.999:
            collapse_mesh(obj, obj_ratio)

    total_final_faces = sum(len(o.data.polygons) for o in mesh_objects)
    total_final_verts = sum(len(o.data.vertices) for o in mesh_objects)

    return {
        "initial_faces": total_initial_faces,
        "final_faces": total_final_faces,
        "final_vertices": total_final_verts,
        "applied_ratio": ratio
    }

def main():
    args = parse_args()
    input_file = os.path.abspath(args.input)
    output_file = os.path.abspath(args.output)

    if not os.path.exists(input_file):
        report = {"success": False, "error": f"Input file not found: {input_file}"}
        print("---LUDIUM_DECIMATE_BEGIN---")
        print(json.dumps(report, indent=2))
        print("---LUDIUM_DECIMATE_END---")
        sys.exit(1)

    has_error = False
    try:
        clean_scene()
        load_model(input_file)
        summary = decimate_mesh(args.ratio, args.target_faces)
        export_model(output_file)
        report = {
            "success": True,
            "input": input_file,
            "output": output_file,
            "decimate_summary": summary
        }
    except Exception as e:
        has_error = True
        report = {
            "success": False,
            "error": str(e),
            "input": input_file
        }

    print("---LUDIUM_DECIMATE_BEGIN---")
    print(json.dumps(report, indent=2))
    print("---LUDIUM_DECIMATE_END---")

    if has_error:
        sys.exit(1)

if __name__ == "__main__":
    main()
