#!/usr/bin/env python3
"""
Ludium Blender Worker - analyze.py
Headless mesh inspection for the Asset Doctor (PRD §21).

Reports measurements only; the health statuses and score are decided by Ludium (which knows the
asset's spec: triangle budget, size, texture resolution).

  Geometry   vertices, triangles, non-manifold edges, holes (boundary loops), degenerate faces,
             loose vertices/edges, self-intersections. Vertices split at UV seams / hard edges
             (normal for glTF) are reported as split_vertices, not as duplicates.
  Normals    whether the file provides normals, inconsistent winding, inverted (closed meshes)
  Transform  unapplied rotation/scale, size, pivot position
  UV         layers, islands, overlap, out-of-range UVs, space used, texel density
  Materials  count, textures and their resolution, which PBR maps are present

Usage:
    blender --background --python workers/blender/analyze.py -- --input path/to/model.glb
"""

import argparse
import json
import math
import os
import sys

WELD_DIST = 1e-5
# Self-intersection test is O(n log n) but heavy in Python; skip it above this many faces
MAX_FACES_FOR_INTERSECTIONS = 150_000
UV_GRID = 256


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Ludium Blender Mesh Analyzer")
    parser.add_argument("--input", "-i", required=True, help="Input 3D model (.glb, .gltf, .obj, .fbx)")
    return parser.parse_args(argv)


def load_model(filepath):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".glb", ".gltf"):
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


def boundary_loops(bm):
    """Number of closed chains of boundary edges (= holes)."""
    boundary = {e for e in bm.edges if e.is_boundary}
    loops = 0
    while boundary:
        loops += 1
        stack = [boundary.pop()]
        while stack:
            edge = stack.pop()
            for v in edge.verts:
                for other in v.link_edges:
                    if other in boundary:
                        boundary.discard(other)
                        stack.append(other)
    return loops


def classify_coincident_vertices(bm, uv_layer):
    """(split, duplicate) counts of vertices at the same position as another vertex.

    A split vertex differs in UV or normal (UV seams, hard edges: normal for glTF and needed for
    correct shading); a duplicate is identical and only adds cracks.
    """
    targets = bmesh_find_doubles(bm)
    split = duplicate = 0
    for v, t in targets.items():
        # Identical, not merely similar: flat shading splits vertices between faces whose
        # normals differ by only a degree or two
        same_normal = v.normal.dot(t.normal) > 1 - 1e-6
        same_uv = True
        if uv_layer is not None:
            uv_v = {(round(l[uv_layer].uv.x, 5), round(l[uv_layer].uv.y, 5)) for l in v.link_loops}
            uv_t = {(round(l[uv_layer].uv.x, 5), round(l[uv_layer].uv.y, 5)) for l in t.link_loops}
            same_uv = uv_v == uv_t
        if same_normal and same_uv:
            duplicate += 1
        else:
            split += 1
    return split, duplicate


def bmesh_find_doubles(bm):
    import bmesh

    return bmesh.ops.find_doubles(bm, verts=bm.verts, dist=WELD_DIST)["targetmap"]


def signed_volume(bm):
    volume = 0.0
    for f in bm.faces:
        verts = [v.co for v in f.verts]
        for i in range(1, len(verts) - 1):
            volume += verts[0].dot(verts[i].cross(verts[i + 1])) / 6.0
    return volume


def self_intersections(bm):
    from mathutils.bvhtree import BVHTree

    tree = BVHTree.FromBMesh(bm)
    bm.faces.ensure_lookup_table()
    count = 0
    for a, b in tree.overlap(tree):
        if a >= b:
            continue
        # Faces that share a vertex touch by construction
        if set(bm.faces[a].verts) & set(bm.faces[b].verts):
            continue
        count += 1
    return count


def uv_islands(bm, uv_layer):
    """Connected face groups whose shared edges also share UV coordinates."""
    parent = list(range(len(bm.faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bm.faces.index_update()
    for e in bm.edges:
        faces = e.link_faces
        if len(faces) != 2:
            continue
        f1, f2 = faces
        uvs1 = {l.vert.index: l[uv_layer].uv.copy().freeze() for l in f1.loops if l.vert in e.verts}
        uvs2 = {l.vert.index: l[uv_layer].uv.copy().freeze() for l in f2.loops if l.vert in e.verts}
        if all((uvs1[k] - uvs2[k]).length < 1e-5 for k in uvs1 if k in uvs2):
            a, b = find(f1.index), find(f2.index)
            if a != b:
                parent[a] = b
    return len({find(i) for i in range(len(bm.faces))})


def uv_coverage(bm, uv_layer):
    """(share of the 0..1 square covered, share of covered texels used more than once,
    share of UV coordinates outside 0..1, total UV area)."""
    grid = bytearray(UV_GRID * UV_GRID)
    outside = 0
    total = 0
    uv_area = 0.0
    for f in bm.faces:
        uvs = [l[uv_layer].uv for l in f.loops]
        for uv in uvs:
            total += 1
            if not (-1e-4 <= uv.x <= 1 + 1e-4 and -1e-4 <= uv.y <= 1 + 1e-4):
                outside += 1
        for i in range(1, len(uvs) - 1):
            a, b, c = uvs[0], uvs[i], uvs[i + 1]
            area = ((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y)) / 2.0
            uv_area += abs(area)
            if abs(area) < 1e-12:
                continue
            xs = [p.x * UV_GRID for p in (a, b, c)]
            ys = [p.y * UV_GRID for p in (a, b, c)]
            x0, x1 = max(0, int(min(xs))), min(UV_GRID - 1, int(max(xs)))
            y0, y1 = max(0, int(min(ys))), min(UV_GRID - 1, int(max(ys)))
            ax, ay, bx, by, cx, cy = xs[0], ys[0], xs[1], ys[1], xs[2], ys[2]
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            for py in range(y0, y1 + 1):
                sy = py + 0.5
                for px in range(x0, x1 + 1):
                    sx = px + 0.5
                    w1 = ((by - cy) * (sx - cx) + (cx - bx) * (sy - cy)) / den
                    w2 = ((cy - ay) * (sx - cx) + (ax - cx) * (sy - cy)) / den
                    # Strict: a texel center on an edge shared by two triangles is not an overlap
                    if w1 > 1e-9 and w2 > 1e-9 and w1 + w2 < 1 - 1e-9:
                        cell = py * UV_GRID + px
                        if grid[cell] < 255:
                            grid[cell] += 1
    covered = sum(1 for c in grid if c > 0)
    overlapped = sum(1 for c in grid if c > 1)
    return (
        covered / (UV_GRID * UV_GRID),
        (overlapped / covered) if covered else 0.0,
        (outside / total) if total else 0.0,
        uv_area,
    )


PBR_INPUTS = {
    "base_color": "Base Color",
    "normal": "Normal",
    "roughness": "Roughness",
    "metallic": "Metallic",
}


def material_info(objects):
    """Materials, textures (with resolution) and which PBR inputs are fed by a texture."""
    import bpy

    materials = {m for o in objects for m in (slot.material for slot in o.material_slots) if m}
    images = {}
    maps = {key: False for key in PBR_INPUTS}
    maps["ambient_occlusion"] = False

    def fed_by_texture(socket, seen=None):
        seen = seen or set()
        for link in socket.links:
            node = link.from_node
            if node in seen:
                continue
            seen.add(node)
            if node.type == "TEX_IMAGE" and node.image:
                return True
            if any(fed_by_texture(inp, seen) for inp in node.inputs):
                return True
        return False

    for mat in materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                w, h = node.image.size[:]
                images[node.image.name] = [int(w), int(h)]
            if node.type == "BSDF_PRINCIPLED":
                for key, name in PBR_INPUTS.items():
                    socket = node.inputs.get(name)
                    if socket is not None and fed_by_texture(socket):
                        maps[key] = True
            elif node.type == "GROUP" and node.node_tree and node.node_tree.name == "glTF Material Output":
                occlusion = node.inputs.get("Occlusion")
                if occlusion is not None and fed_by_texture(occlusion):
                    maps["ambient_occlusion"] = True
    sizes = [max(s) for s in images.values() if max(s) > 0]
    return {
        "material_count": len(materials),
        "texture_count": len(images),
        "textures": images,
        "max_texture_resolution": max(sizes) if sizes else 0,
        "min_texture_resolution": min(sizes) if sizes else 0,
        "pbr_maps": maps,
    }


def is_axis_conversion(rot):
    """A rotation by a multiple of 90 degrees about X: what importers add to convert Y-up files."""
    axis, angle = rot.to_axis_angle()
    quarter = angle / (math.pi / 2)
    return abs(quarter - round(quarter)) < 1e-3 and (abs(angle) < 1e-6 or abs(abs(axis.x) - 1) < 1e-3)


def analyze(filepath):
    import bmesh
    import bpy
    from mathutils import Vector

    ext = os.path.splitext(filepath)[1].lower()
    load_model(filepath)
    objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not objects:
        raise ValueError("The file contains no mesh")

    m = {
        "object_count": len(objects),
        "vertex_count": 0,
        "triangle_count": 0,
        "face_count": 0,
        "edge_count": 0,
        "split_vertices": 0,
        "duplicate_vertices": 0,
        "non_manifold_edges": 0,
        "holes": 0,
        "degenerate_faces": 0,
        "loose_vertices": 0,
        "loose_edges": 0,
        "self_intersections": None,
        "inconsistent_normal_edges": 0,
        "has_normals": True,
        "closed": True,
        "volume": 0.0,
        "inverted_normals": False,
        "unapplied_transforms": [],
        "has_uv": True,
        "uv_islands": 0,
        "uv_coverage": 0.0,
        "uv_overlap": 0.0,
        "uv_out_of_bounds": 0.0,
        "texel_density": None,
    }
    total_surface = 0.0
    total_uv_area = 0.0
    coverage_weighted = 0.0
    overlap_weighted = 0.0
    oob_weighted = 0.0
    bbox_min = Vector((math.inf,) * 3)
    bbox_max = Vector((-math.inf,) * 3)

    for obj in objects:
        mesh = obj.data
        # OBJ has no transforms (the importer only adds its axis conversion); FBX importers add
        # the same conversion on top of the file's own transforms
        if obj.parent is None and ext != ".obj":
            loc, rot, scale = obj.matrix_world.decompose()
            rot_angle = rot.angle if rot.angle <= math.pi else 2 * math.pi - rot.angle
            rotated = abs(rot_angle) > 1e-3 and not (ext == ".fbx" and is_axis_conversion(rot))
            if rotated or any(abs(s - 1.0) > 1e-3 for s in scale):
                m["unapplied_transforms"].append(obj.name)
        # glTF / OBJ / FBX importers keep the file's normals as custom split normals
        if not getattr(mesh, "has_custom_normals", False):
            m["has_normals"] = False

        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.transform(obj.matrix_world)
        for v in bm.verts:
            bbox_min = Vector(map(min, bbox_min, v.co))
            bbox_max = Vector(map(max, bbox_max, v.co))

        m["vertex_count"] += len(bm.verts)
        m["face_count"] += len(bm.faces)
        m["triangle_count"] += sum(len(f.verts) - 2 for f in bm.faces if len(f.verts) >= 3)
        m["degenerate_faces"] += sum(1 for f in bm.faces if f.calc_area() < 1e-10)
        surface = sum(f.calc_area() for f in bm.faces)
        total_surface += surface

        uv_layer = bm.loops.layers.uv.active
        if uv_layer is None:
            m["has_uv"] = False
        else:
            coverage, overlap, oob, uv_area = uv_coverage(bm, uv_layer)
            m["uv_islands"] += uv_islands(bm, uv_layer)
            weight = max(surface, 1e-12)
            coverage_weighted += coverage * weight
            overlap_weighted += overlap * weight
            oob_weighted += oob * weight
            total_uv_area += uv_area

        split, duplicate = classify_coincident_vertices(bm, uv_layer)
        m["split_vertices"] += split
        m["duplicate_vertices"] += duplicate

        # Topology on a welded copy: vertices split at seams are not holes
        welded = bm.copy()
        bmesh.ops.remove_doubles(welded, verts=welded.verts, dist=WELD_DIST)
        m["edge_count"] += len(welded.edges)
        m["non_manifold_edges"] += sum(
            1 for e in welded.edges if len(e.link_faces) > 2
        )
        m["loose_edges"] += sum(1 for e in welded.edges if not e.link_faces)
        m["loose_vertices"] += sum(1 for v in welded.verts if not v.link_edges)
        holes = boundary_loops(welded)
        m["holes"] += holes
        m["inconsistent_normal_edges"] += sum(
            1 for e in welded.edges if len(e.link_faces) == 2 and not e.is_contiguous
        )
        closed = holes == 0 and all(len(e.link_faces) == 2 for e in welded.edges)
        if not closed:
            m["closed"] = False
        else:
            volume = signed_volume(welded)
            m["volume"] += volume
            if volume < 0:
                m["inverted_normals"] = True
        if len(welded.faces) <= MAX_FACES_FOR_INTERSECTIONS:
            count = self_intersections(welded)
            m["self_intersections"] = (m["self_intersections"] or 0) + count
        welded.free()
        bm.free()

    # Blender is Z-up; report width (x), depth (y), height (z) in meters
    size = bbox_max - bbox_min
    center = (bbox_max + bbox_min) / 2
    m["dimensions"] = {"x": size.x, "y": size.y, "z": size.z}
    m["bbox_min"] = list(bbox_min)
    m["bbox_max"] = list(bbox_max)
    # Distance of the origin from the bottom center of the bounding box
    m["pivot_offset"] = (Vector((center.x, center.y, bbox_min.z))).length
    m["pivot_offset_relative"] = m["pivot_offset"] / max(size.length, 1e-9)
    m["surface_area"] = total_surface

    if m["has_uv"] and total_surface > 0:
        m["uv_coverage"] = coverage_weighted / total_surface
        m["uv_overlap"] = overlap_weighted / total_surface
        m["uv_out_of_bounds"] = oob_weighted / total_surface

    m.update(material_info(objects))
    if m["has_uv"] and m["max_texture_resolution"] and total_surface > 0 and total_uv_area > 0:
        # Texels per meter: texture side * sqrt(UV area per square meter of surface)
        m["texel_density"] = m["max_texture_resolution"] * math.sqrt(total_uv_area / total_surface)
    return m


def main():
    args = parse_args()
    input_file = os.path.abspath(args.input)
    if not os.path.exists(input_file):
        report = {"error": f"Input file not found: {input_file}"}
        code = 1
    else:
        try:
            report = analyze(input_file)
            report["file"] = input_file
            code = 0
        except Exception as e:  # noqa: BLE001 - reported to Ludium
            report = {"error": str(e), "file": input_file}
            code = 1
    print("---LUDIUM_ANALYSIS_BEGIN---")
    print(json.dumps(report, indent=2))
    print("---LUDIUM_ANALYSIS_END---")
    sys.exit(code)


if __name__ == "__main__":
    main()
