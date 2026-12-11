"""Topology-checked CPU reduction for an untextured static Direct3D surface.

The caller owns import and export. The source object is never changed. Explicitly
discarding the source's materials, rig or UVs would be destructive, so this path
is restricted to generated geometry before painting.
"""
import bpy
import bmesh
from mathutils.bvhtree import BVHTree

from mesh_topology import self_intersections


def _activate(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.context.view_layer.update()


def _parts(bm):
    seen = set()
    components = []
    for start in bm.verts:
        if start in seen:
            continue
        seen.add(start)
        pending = [start]
        group = []
        while pending:
            vertex = pending.pop()
            group.append(vertex)
            for edge in vertex.link_edges:
                other = edge.other_vert(vertex)
                if other not in seen:
                    seen.add(other)
                    pending.append(other)
        components.append(group)
    return components


def _intersecting_faces(bm):
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    return [(bm.faces[i], bm.faces[j]) for i, j in tree.overlap(tree)
            if i < j and not set(bm.faces[i].verts).intersection(bm.faces[j].verts)]


def _separate_remaining(bm, pairs, initial, old_normals, limit):
    """Resolve isolated contacts along a triangle normal, within the relaxation budget."""
    if not 0 < len(pairs) <= 8:
        return 0
    before = len(pairs)
    while pairs:
        accepted = False
        prior_contacts = {frozenset(pair) for pair in pairs}
        for first, second in pairs:
            vertices = list(first.verts) + list(second.verts)
            saved = {v: v.co.copy() for v in vertices}
            incident = {f for v in vertices for f in v.link_faces}
            displacements = []
            for axis in (first.normal.copy(), second.normal.copy()):
                a = [v.co.dot(axis) for v in first.verts]
                b = [v.co.dot(axis) for v in second.verts]
                gap = max(limit * .003, 1e-8)
                for distance in (max(b) - min(a) + gap, min(b) - max(a) - gap):
                    if abs(distance) <= 2 * limit:
                        displacements.append(axis * distance)
            for shift in sorted(displacements, key=lambda delta: delta.length_squared):
                for share in (.5, 1., 0.):
                    for v in first.verts:
                        v.co = saved[v] + shift * share
                    for v in second.verts:
                        v.co = saved[v] - shift * (1 - share)
                    if any((v.co - initial[v]).length > limit for v in vertices):
                        continue
                    bm.normal_update()
                    if any(f.normal.dot(old_normals[f]) <= .05 for f in incident):
                        continue
                    updated = _intersecting_faces(bm)
                    if len(updated) < len(pairs) and all(frozenset(pair) in prior_contacts for pair in updated):
                        pairs = updated
                        accepted = True
                        break
                if accepted:
                    break
            if accepted:
                break
            for v, co in saved.items():
                v.co = co
            bm.normal_update()
        if not accepted:
            break
    return before - len(pairs)


def _untangle(bm, max_distance):
    """Try local relaxation around a few collisions. Reject moves that flip any face."""
    pairs = _intersecting_faces(bm)
    if not 0 < len(pairs) <= 32:
        return 0
    initial = {v: v.co.copy() for v in bm.verts}
    old_normals = {f: f.normal.copy() for f in bm.faces}
    repaired = 0
    for _ in range(6):
        vertices = {v for pair in pairs for f in pair for v in f.verts}
        start = {v: v.co.copy() for v in vertices}
        incident = {f for v in vertices for f in v.link_faces}
        for factor in (.25, .6, 1.):
            for v in vertices:
                v.co = start[v]
            bmesh.ops.smooth_vert(bm, verts=list(vertices), factor=factor,
                                  use_axis_x=True, use_axis_y=True, use_axis_z=True)
            for v in vertices:
                delta = v.co - initial[v]
                if delta.length > max_distance:
                    v.co = initial[v] + delta.normalized() * max_distance
            bm.normal_update()
            if any(f.normal.dot(old_normals[f]) <= .05 for f in incident):
                continue
            updated = _intersecting_faces(bm)
            if len(updated) < len(pairs):
                repaired += len(pairs) - len(updated)
                pairs = updated
                break
        else:
            for v in vertices:
                v.co = start[v]
            bm.normal_update()
            break
        if not pairs:
            break
    return repaired + _separate_remaining(bm, pairs, initial, old_normals, max_distance)


def _inspect(data, remove_dust=False):
    bm = bmesh.new()
    try:
        bm.from_mesh(data)
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        groups = _parts(bm)
        dropped = 0
        discarded = 0.
        if remove_dust and len(groups) > 1:
            total = sum(face.calc_area() for face in bm.faces)
            if not total:
                raise ValueError("Surface is empty")
            longest = max(max(v.co[i] for v in bm.verts) - min(v.co[i] for v in bm.verts) for i in range(3))
            for group in groups:
                faces = {f for v in group for f in v.link_faces}
                share = sum(f.calc_area() for f in faces) / total
                # Retain thin, extended pieces such as handles even when their
                # area is small. Only isolated compact fragments are eligible.
                span = max(max(v.co[i] for v in group) - min(v.co[i] for v in group) for i in range(3))
                if share < .002 and span < longest * .1 and discarded + share < .005:
                    bmesh.ops.delete(bm, geom=group, context="VERTS")
                    discarded += share
                    dropped += 1
        if remove_dust:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.normal_update()
        extent = max(max(v.co[i] for v in bm.verts) - min(v.co[i] for v in bm.verts) for i in range(3))
        repaired = _untangle(bm, extent * .0075)
        issues = sum(not (e.is_manifold and e.is_contiguous) for e in bm.edges)
        vertex_issues = sum(not v.is_manifold for v in bm.verts)
        zero = sum(f.calc_area() < 1e-14 for f in bm.faces)
        intersections = self_intersections(bm)
        bm.to_mesh(data)
        data.update()
        return dict(triangles=len(bm.faces), components=len(groups) - dropped, edges=issues,
                    vertices=vertex_issues, zero_area=zero, intersections=intersections,
                    dropped=dropped, discarded_area_share=discarded, resolved_intersections=repaired)
    finally:
        bm.free()


def reduce_static_geometry(obj, budget, *, densities=(256, 200, 160, 128, 320, 288, 272)):
    if obj.type != "MESH" or obj.data.shape_keys or obj.find_armature() or obj.data.materials or obj.data.uv_layers:
        raise ValueError("Expected a raw static unpainted surface")
    if not isinstance(budget, int) or budget < 64 or not obj.data.polygons:
        raise ValueError("Invalid budget or empty source")
    if obj.modifiers:
        raise ValueError("Apply upstream modifiers before reducing static geometry")
    attempts = []
    for density in densities:
        test = obj.copy()
        test.data = obj.data.copy()
        bpy.context.collection.objects.link(test)
        accepted = False
        try:
            _activate(test)
            if density:
                test.data.remesh_voxel_size = max(test.dimensions) / density
                test.data.use_remesh_fix_poles = False
                test.data.use_remesh_preserve_volume = True
                if "FINISHED" not in bpy.ops.object.voxel_remesh():
                    attempts.append(dict(density=density, error="voxel_remesh"))
                    continue
                if density > 256:
                    _activate(test)
                    smooth = test.modifiers.new("Smooth sampling noise", "SMOOTH")
                    smooth.factor = .55
                    smooth.iterations = 3
                    bpy.ops.object.modifier_apply(modifier=smooth.name)
            mesh = test.data
            mesh.calc_loop_triangles()
            count = len(mesh.loop_triangles)
            if not count:
                attempts.append(dict(density=density, error="empty"))
                continue
            if count > budget:
                mod = test.modifiers.new("Triangle budget", "DECIMATE")
                mod.decimate_type = "COLLAPSE"
                mod.ratio = max(0., (budget - 2) / count)
                mod.use_collapse_triangulate = True
                if "FINISHED" not in bpy.ops.object.modifier_apply(modifier=mod.name):
                    attempts.append(dict(density=density, error="decimation"))
                    continue
            checks = _inspect(test.data, remove_dust=True)
            attempts.append(dict(density=density, **checks))
            if any(checks[k] for k in ("edges", "vertices", "zero_area", "intersections")):
                continue
            if not 0 < checks["triangles"] <= budget:
                continue
            accepted = True
            return test, attempts
        finally:
            if not accepted:
                mesh = test.data
                bpy.data.objects.remove(test, do_unlink=True)
                if not mesh.users:
                    bpy.data.meshes.remove(mesh)
    return None, attempts
