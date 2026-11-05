#!/usr/bin/env python3
"""
Ludium Blender Worker - repair.py
Headless mesh repair script for Blender.
Merges duplicate vertices, recalculates normals, dissolves degenerate geometry,
and exports the repaired model.
Usage:
    blender --background --python workers/blender/repair.py -- --input path/to/model.glb --output path/to/repaired.glb [--dist 0.0001]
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

    parser = argparse.ArgumentParser(description="Ludium Blender Mesh Repair Worker")
    parser.add_argument("--input", "-i", required=True, help="Input 3D model file (.glb, .gltf, .obj, .fbx)")
    parser.add_argument("--output", "-o", required=True, help="Repaired output 3D model path")
    parser.add_argument("--dist", type=float, default=0.0001, help="Merge distance threshold for duplicate vertices")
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

def repair_mesh(merge_dist=0.0001):
    import bpy
    import bmesh

    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    repair_summary = {
        "doubles_removed": 0,
        "degenerate_dissolved": 0,
        "normals_recalculated": 0,
        "processed_objects": len(mesh_objects)
    }

    for obj in mesh_objects:
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        mesh = obj.data
        bm = bmesh.new()
        bm.from_mesh(mesh)

        # 1. Merge duplicate vertices (remove doubles)
        initial_verts = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_dist)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        repair_summary["doubles_removed"] += max(0, initial_verts - len(bm.verts))

        # 2. Dissolve degenerate edges and faces
        initial_faces = len(bm.faces)
        bmesh.ops.dissolve_degenerate(bm, dist=merge_dist, edges=bm.edges)
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        repair_summary["degenerate_dissolved"] += max(0, initial_faces - len(bm.faces))

        # 3. Recalculate face normals outward (only if mesh is manifold to avoid flipping open meshes)
        is_manifold = all(e.is_manifold for e in bm.edges)
        if is_manifold:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            repair_summary["normals_recalculated"] += len(bm.faces)

        # Write back to mesh
        bm.to_mesh(mesh)
        mesh.update()
        bm.free()

    return repair_summary

def main():
    args = parse_args()
    input_file = os.path.abspath(args.input)
    output_file = os.path.abspath(args.output)

    if not os.path.exists(input_file):
        report = {
            "success": False,
            "error": f"Input file not found: {input_file}"
        }
        print("---LUDIUM_REPAIR_BEGIN---")
        print(json.dumps(report, indent=2))
        print("---LUDIUM_REPAIR_END---")
        sys.exit(1)

    has_error = False
    try:
        clean_scene()
        load_model(input_file)
        summary = repair_mesh(args.dist)
        export_model(output_file)
        report = {
            "success": True,
            "input": input_file,
            "output": output_file,
            "repair_summary": summary
        }
    except Exception as e:
        has_error = True
        report = {
            "success": False,
            "error": str(e),
            "input": input_file
        }

    print("---LUDIUM_REPAIR_BEGIN---")
    print(json.dumps(report, indent=2))
    print("---LUDIUM_REPAIR_END---")

    if has_error:
        sys.exit(1)

if __name__ == "__main__":
    main()
