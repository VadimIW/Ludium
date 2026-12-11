#!/usr/bin/env python3
"""
Ludium Blender Worker - repair.py
Headless mesh repair script for Blender.
Applies transforms, merges duplicate vertices, dissolves degenerate and loose geometry,
fixes normals and shading, unwraps missing UVs, moves the pivot to the bottom center
and exports the repaired model (see repair_mesh).
Usage:
    blender --background --python workers/blender/repair.py -- --input path/to/model.glb --output path/to/repaired.glb [--dist 0.0001]
"""

import sys
import os
import json
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh_topology import repair_closed_surface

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
    parser.add_argument("--keep-pivot", action="store_true", help="Do not move the pivot to the bottom center")
    parser.add_argument("--closed-surface", action="store_true",
                        help="Remove verified attached triangles and cap simple planar openings on static solids")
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

SMOOTH_ANGLE_DEG = 30.0


def shade_smooth_by_angle(obj, angle_deg=SMOOTH_ANGLE_DEG):
    """Smooth shading with hard edges above `angle_deg`, on Blender 4.0 and 4.1+."""
    import math

    import bpy

    mesh = obj.data
    for poly in mesh.polygons:
        poly.use_smooth = True
    if hasattr(mesh, "use_auto_smooth"):  # Blender <= 4.0
        mesh.use_auto_smooth = True
        mesh.auto_smooth_angle = math.radians(angle_deg)
    elif hasattr(mesh, "set_sharp_from_angle"):  # Blender >= 4.1
        mesh.set_sharp_from_angle(angle=math.radians(angle_deg))
    else:
        bpy.ops.object.shade_smooth_by_angle(angle=math.radians(angle_deg))


def corner_normals(mesh):
    """Normal of every face corner (custom normals included), on Blender 4.0 and 4.1+."""
    if hasattr(mesh, "corner_normals"):  # 4.1+
        return [cn.vector.copy() for cn in mesh.corner_normals]
    mesh.calc_normals_split()  # <= 4.0
    return [loop.normal.copy() for loop in mesh.loops]


def shade_from_sharp_edges(obj):
    """Smooth shading where edges are not marked sharp (keeps the file's hard edges)."""
    import math

    mesh = obj.data
    for poly in mesh.polygons:
        poly.use_smooth = True
    if hasattr(mesh, "use_auto_smooth"):  # <= 4.0: sharp edges only split with auto smooth on
        mesh.use_auto_smooth = True
        mesh.auto_smooth_angle = math.pi


def clear_custom_normals(obj):
    import bpy

    if getattr(obj.data, "has_custom_normals", False):
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
        return True
    return False


def repair_mesh(merge_dist=0.0001, normalize_pivot=True, closed_surface=False):
    """Repairs every mesh in the scene; returns what changed.

    1. Applies rotation and scale (transform normalization).
    2. Merges vertices closer than `merge_dist` (duplicates and seam splits; UVs stay per face
       corner), dissolves degenerate geometry, deletes loose vertices and edges.
    3. Makes face winding consistent and outward on closed meshes.
    4. Rebuilds shading. Welding invalidates imported custom normals, so the edges where the
       file's normals were discontinuous are marked sharp (hard edges and flat shading survive);
       models without normals (TRELLIS) get smooth shading with hard edges above 30 degrees.
    5. Unwraps UVs (Smart UV Project) only if the mesh has none.
    6. Moves the pivot to the bottom center of the model.
    """
    import bmesh
    import bpy
    from mathutils import Matrix, Vector

    mesh_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    summary = {
        "doubles_removed": 0,
        "degenerate_dissolved": 0,
        "loose_removed": 0,
        "normals_recalculated": 0,
        "transforms_applied": 0,
        "uv_unwrapped": 0,
        "custom_normals_cleared": 0,
        "pivot_offset_removed": 0.0,
        "processed_objects": len(mesh_objects),
        "extra_faces_removed": 0,
        "boundary_loops_filled": 0,
        "topology_edits_rejected": 0,
    }

    for obj in mesh_objects:
        if obj.data.users > 1:
            obj.data = obj.data.copy()

        # 1. Transform normalization (rotation and scale baked into the mesh)
        loc, rot, scale = obj.matrix_world.decompose()
        if rot.angle > 1e-6 or any(abs(s - 1.0) > 1e-6 for s in scale):
            linear = rot.to_matrix().to_4x4() @ Matrix.Diagonal(scale.to_4d())
            obj.data.transform(linear)
            obj.matrix_world = Matrix.Translation(loc)
            summary["transforms_applied"] += 1

        mesh = obj.data
        # Remember the file's normals per face corner: welding invalidates custom normals, so
        # the hard edges they encode are turned into sharp edges below
        had_normals = getattr(mesh, "has_custom_normals", False)
        original_normals = {}
        if had_normals:
            normals = corner_normals(mesh)
            for poly in mesh.polygons:
                for li in poly.loop_indices:
                    co = mesh.vertices[mesh.loops[li].vertex_index].co
                    original_normals[(poly.index, round(co.x, 5), round(co.y, 5), round(co.z, 5))] = normals[li]

        bm = bmesh.new()
        bm.from_mesh(mesh)
        face_origin = bm.faces.layers.int.new("ludium_original_face")
        for f in bm.faces:
            f[face_origin] = f.index

        # 2. Merge, dissolve degenerate geometry, delete loose parts
        initial_verts = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=merge_dist)
        summary["doubles_removed"] += max(0, initial_verts - len(bm.verts))

        initial_faces = len(bm.faces)
        bmesh.ops.dissolve_degenerate(bm, dist=merge_dist, edges=bm.edges)
        summary["degenerate_dissolved"] += max(0, initial_faces - len(bm.faces))

        loose = [e for e in bm.edges if not e.link_faces]
        loose_verts = [v for v in bm.verts if not v.link_faces]
        if loose or loose_verts:
            # Deleting wire edges in VERTS context can take attached surface vertices with them.
            if loose:
                bmesh.ops.delete(bm, geom=loose, context="EDGES")
            isolated = [v for v in loose_verts if v.is_valid and not v.link_edges]
            if isolated:
                bmesh.ops.delete(bm, geom=isolated, context="VERTS")
            summary["loose_removed"] += len(loose) + len(loose_verts)

        if closed_surface and not mesh.shape_keys and obj.find_armature() is None:
            candidate, removed, filled, rejected = repair_closed_surface(bm)
            if candidate is not bm:
                bm.free()
                bm = candidate
                face_origin = bm.faces.layers.int["ludium_original_face"]
            summary["extra_faces_removed"] += removed
            summary["boundary_loops_filled"] += filled
            summary["topology_edits_rejected"] += rejected

        # 3. Consistent, outward winding (only where "outward" is defined: closed meshes)
        if bm.faces and all(len(e.link_faces) == 2 for e in bm.edges):
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            summary["normals_recalculated"] += len(bm.faces)

        # 4a. Edges where the file's normals were discontinuous stay hard
        if had_normals:
            def corner(face, vert):
                co = vert.co
                return original_normals.get((face[face_origin], round(co.x, 5), round(co.y, 5), round(co.z, 5)))

            for e in bm.edges:
                if len(e.link_faces) != 2:
                    continue
                f1, f2 = e.link_faces
                for v in e.verts:
                    n1, n2 = corner(f1, v), corner(f2, v)
                    if n1 is not None and n2 is not None and n1.dot(n2) < 0.99985:
                        e.smooth = False
                        break
        bm.faces.layers.int.remove(face_origin)

        bm.to_mesh(mesh)
        mesh.update()
        bm.free()

        # 4b. Shading: the file's hard edges, or (without normals) hard edges above 30 degrees
        if clear_custom_normals(obj):
            summary["custom_normals_cleared"] += 1
        if had_normals:
            shade_from_sharp_edges(obj)
        else:
            shade_smooth_by_angle(obj)

        # 5. UVs only where there are none
        if not mesh.uv_layers:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.smart_project()
            bpy.ops.object.mode_set(mode="OBJECT")
            summary["uv_unwrapped"] += 1

    # 6. Pivot at the bottom center of the whole model (game engines place props by their base)
    if normalize_pivot and mesh_objects:
        bpy.context.view_layer.update()
        points = [obj.matrix_world @ v.co for obj in mesh_objects for v in obj.data.vertices]
        if points:
            lo = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
            hi = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
            base = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
            if base.length > 1e-6:
                roots = set()
                for obj in mesh_objects:
                    while obj.parent is not None:
                        obj = obj.parent
                    roots.add(obj)
                for root in roots:
                    root.location -= base
                summary["pivot_offset_removed"] = base.length

    return summary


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
        summary = repair_mesh(args.dist, normalize_pivot=not args.keep_pivot, closed_surface=args.closed_surface)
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
