"""Topology measurements and conservative local repairs on welded Blender meshes."""

import bmesh
from mathutils.bvhtree import BVHTree


MAX_FACES_FOR_INTERSECTIONS = 150_000


def boundary_regions(bm):
    """Return each connected boundary and whether it is a simple closed loop."""
    remaining = {edge for edge in bm.edges if edge.is_boundary}
    regions = []
    while remaining:
        pending = [remaining.pop()]
        edges = []
        degrees = {}
        while pending:
            edge = pending.pop()
            edges.append(edge)
            for vert in edge.verts:
                degrees[vert] = degrees.get(vert, 0) + 1
                for other in vert.link_edges:
                    if other in remaining:
                        remaining.remove(other)
                        pending.append(other)
        regions.append((edges, all(degree == 2 for degree in degrees.values())))
    return regions


def component_count(bm):
    """Count connected pieces of the surface; a loose wire is not a connection."""
    remaining = {v for v in bm.verts if v.link_faces}
    count = 0
    while remaining:
        pending = [remaining.pop()]
        count += 1
        while pending:
            vertex = pending.pop()
            for edge in vertex.link_edges:
                other = edge.other_vert(vertex)
                if edge.link_faces and other in remaining:
                    remaining.remove(other)
                    pending.append(other)
    return count


def self_intersections(bm, tree=None):
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    if tree is None:
        tree = BVHTree.FromBMesh(bm)
    return sum(
        1 for a, b in tree.overlap(tree)
        if a < b and not set(bm.faces[a].verts).intersection(bm.faces[b].verts)
    )


def _extra_triangle(face):
    """An attached triangle with a free tip and an already consistently joined shell."""
    if len(face.verts) != 3 or sum(e.is_boundary for e in face.edges) != 2:
        return False
    base = next((e for e in face.edges if len(e.link_faces) == 3), None)
    if base is None:
        return False
    tip = next(v for v in face.verts if v not in base.verts)
    if len(tip.link_faces) != 1:
        return False
    other_loops = [loop for loop in base.link_loops if loop.face != face]
    return other_loops[0].vert != other_loops[1].vert


def _ordered_loop(edges):
    """Walk a simple three- or four-edge ring without relying on BMesh index order."""
    edge = edges[0]
    start = edge.verts[0]
    vertices = [start]
    remaining = set(edges[1:])
    vert = edge.other_vert(start)
    while vert != start:
        vertices.append(vert)
        following = next((other for other in vert.link_edges if other in remaining), None)
        if following is None:
            return []
        remaining.remove(following)
        vert = following.other_vert(vert)
    return vertices if not remaining else []


def _can_cap(edges):
    vertices = _ordered_loop(edges)
    if len(vertices) not in (3, 4):
        return False
    if any(len(edge.link_faces) > 2 for v in vertices for edge in v.link_edges):
        return False
    # A shared edge material is also the material of the patch. A seam between
    # materials offers no unambiguous material for the missing face.
    if len({edge.link_faces[0].material_index for edge in edges}) != 1:
        return False
    coords = [v.co for v in vertices]
    size = max((a - b).length for a in coords for b in coords)
    if not size:
        return False
    normal = (coords[1] - coords[0]).cross(coords[2] - coords[0])
    if normal.length <= size * size * 1e-6:
        return False
    normal.normalize()
    tolerance = size * 1e-4
    if any(abs(normal.dot(p - coords[0])) > tolerance for p in coords):
        return False
    for i, current in enumerate(coords):
        previous, following = coords[i - 1], coords[(i + 1) % len(coords)]
        if (current - previous).cross(following - current).dot(normal) <= size * size * 1e-6:
            return False
    # Leave flat sheets and coplanar ambiguous outlines alone. On a missing
    # side of a solid, the adjoining shell extends out of the plane of the cap.
    neighbors = {v for e in edges for f in e.link_faces for v in f.verts}
    return any(abs(normal.dot(v.co - coords[0])) > tolerance for v in neighbors)


def _candidate_edits(regions):
    extra = {edge.link_faces[0] for edges, simple in regions if not simple for edge in edges}
    extra = [face for face in extra if _extra_triangle(face)]
    # Two flaps on the same base make the survivor ambiguous.
    bases = {}
    for face in extra:
        base = next(e for e in face.edges if len(e.link_faces) == 3)
        bases.setdefault(base, []).append(face)
    extra = [faces[0] for faces in bases.values() if len(faces) == 1]
    loops = [edges for edges, simple in regions if simple and len(edges) in (3, 4) and _can_cap(edges)]
    return extra, loops


def repair_closed_surface(bm):
    """Return (mesh, removed, filled, rejected). An unsuccessful trial leaves bm intact."""
    extra, loops = _candidate_edits(boundary_regions(bm))
    proposals = len(extra) + len(loops)
    if not proposals:
        return bm, 0, 0, 0
    if len(bm.faces) + len(loops) > MAX_FACES_FOR_INTERSECTIONS:
        return bm, 0, 0, proposals
    bm.edges.index_update()
    bm.faces.index_update()
    trial = bm.copy()
    accepted = False
    try:
        trial.faces.ensure_lookup_table()
        trial.edges.ensure_lookup_table()
        faces = [trial.faces[face.index] for face in extra]
        rings = [[trial.edges[edge.index] for edge in ring] for ring in loops]
        if faces:
            bmesh.ops.delete(trial, geom=faces, context="FACES")
        for ring in rings:
            material = ring[0].link_faces[0].material_index
            added = bmesh.ops.holes_fill(trial, edges=ring, sides=4)["faces"]
            if len(added) != 1:
                return bm, 0, 0, proposals
            added[0].material_index = material
            origin = trial.faces.layers.int.get("ludium_original_face")
            if origin is not None:
                added[0][origin] = -1
        trial.normal_update()
        old_boundary = sum(e.is_boundary for e in bm.edges)
        expected_reduction = 2 * len(extra) + sum(map(len, loops))
        if sum(e.is_boundary for e in trial.edges) != old_boundary - expected_reduction:
            return bm, 0, 0, proposals
        if component_count(trial) != component_count(bm):
            return bm, 0, 0, proposals
        old_winding = sum(len(e.link_faces) == 2 and not e.is_contiguous for e in bm.edges)
        if sum(len(e.link_faces) == 2 and not e.is_contiguous for e in trial.edges) > old_winding:
            return bm, 0, 0, proposals
        if self_intersections(trial):
            return bm, 0, 0, proposals
        accepted = True
        return trial, len(extra), len(loops), 0
    finally:
        if not accepted:
            trial.free()
