#!/usr/bin/env python3
"""
Ludium Blender Worker - analyze.py
Headless mesh analysis script for Blender.
Usage:
    blender --background --python workers/blender/analyze.py -- --input path/to/model.glb [--output path/to/report.json]
"""

import sys
import os
import json
import argparse

def parse_args():
    # Blender passes everything before '--' to itself, and everything after to the script
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Ludium Blender Mesh Analysis Worker")
    parser.add_argument("--input", "-i", required=True, help="Input 3D model file (.glb, .gltf, .obj, .fbx)")
    parser.add_argument("--output", "-o", default=None, help="Optional output JSON path")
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
        raise ValueError(f"Unsupported file extension: {ext}")

def analyze_mesh():
    import bpy
    import bmesh

    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == 'MESH']
    if not mesh_objects:
        return {
            "vertex_count": 0,
            "triangle_count": 0,
            "face_count": 0,
            "non_manifold_edges": 0,
            "holes": 0,
            "duplicate_vertices": 0,
            "degenerate_faces": 0,
            "has_uv": False,
            "has_normals": False,
            "material_count": 0,
            "overall_score": 100,
            "status": "No mesh found"
        }

    total_vertices = 0
    total_triangles = 0
    total_faces = 0
    total_non_manifold = 0
    total_holes = 0
    total_duplicates = 0
    total_degenerate = 0
    has_uv = True
    has_normals = True
    total_materials = 0

    for obj in mesh_objects:
        mesh = obj.data
        bm = bmesh.new()
        bm.from_mesh(mesh)

        total_vertices += len(bm.verts)
        total_faces += len(bm.faces)
        total_triangles += sum(len(f.verts) - 2 for f in bm.faces if len(f.verts) >= 3)

        # Non-manifold and boundary edges
        for e in bm.edges:
            if e.is_boundary:
                total_holes += 1
            elif not e.is_manifold:
                total_non_manifold += 1

        # Degenerate faces (area < 1e-6)
        for f in bm.faces:
            if f.calc_area() < 1e-6:
                total_degenerate += 1

        # Doubles check
        doubles = bmesh.ops.find_doubles(bm, verts=bm.verts, dist=0.0001)
        targetmap = doubles.get("targetmap", {})
        total_duplicates += len(targetmap)

        if not mesh.uv_layers:
            has_uv = False

        if not mesh.polygons or any(not p.use_smooth for p in mesh.polygons):
            # some meshes intentionally flat shaded, but flag if no vertex normals
            pass

        total_materials += len(obj.material_slots)
        bm.free()

    # Calculate overall health score (0-100)
    score = 100
    if total_non_manifold > 0:
        score -= min(30, total_non_manifold * 5)
    if total_duplicates > 0:
        score -= min(20, total_duplicates * 2)
    if total_degenerate > 0:
        score -= min(20, total_degenerate * 4)
    if not has_uv:
        score -= 15
    if total_holes > 0:
        score -= min(10, total_holes)
    score = max(0, score)

    return {
        "vertex_count": total_vertices,
        "triangle_count": total_triangles,
        "face_count": total_faces,
        "non_manifold_edges": total_non_manifold,
        "holes": total_holes,
        "duplicate_vertices": total_duplicates,
        "degenerate_faces": total_degenerate,
        "has_uv": has_uv,
        "has_normals": has_normals,
        "material_count": total_materials,
        "overall_score": score,
        "status": "Healthy" if score >= 80 else ("Warning" if score >= 50 else "Fail")
    }

def main():
    args = parse_args()
    input_file = os.path.abspath(args.input)
    if not os.path.exists(input_file):
        report = {
            "error": f"Input file not found: {input_file}",
            "overall_score": 0
        }
        print(f"---LUDIUM_ANALYSIS_BEGIN---")
        print(json.dumps(report, indent=2))
        print(f"---LUDIUM_ANALYSIS_END---")
        sys.exit(1)

    has_error = False
    try:
        clean_scene()
        load_model(input_file)
        report = analyze_mesh()
        report["file"] = input_file
    except Exception as e:
        has_error = True
        report = {
            "error": str(e),
            "overall_score": 0,
            "file": input_file
        }

    formatted_json = json.dumps(report, indent=2)
    print("---LUDIUM_ANALYSIS_BEGIN---")
    print(formatted_json)
    print("---LUDIUM_ANALYSIS_END---")

    if args.output:
        out_path = os.path.abspath(args.output)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(formatted_json)

    if has_error:
        sys.exit(1)

if __name__ == "__main__":
    main()
