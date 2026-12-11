#!/usr/bin/env python3
"""Build simplified collision for a static mesh and save it as a GLB of convex meshes.

Methods:
    box         one axis-aligned box around the model
    convex      one convex hull of all vertices
    decomposed  approximate convex decomposition: the model is voxelized, split into
                connected parts, and the part whose hull wastes the most volume is cut
                along the best of nine axis-aligned planes until the hulls fit the solid
                or the hull budget is reached

Every hull is limited to MAX_HULL_VERTICES vertices (PhysX and Unreal accept at most 255).

Usage:
    blender --background --python workers/blender/collision.py -- \
        --input model.glb --output collision.glb --method decomposed --max-hulls 8
"""

import argparse
import hashlib
import json
import sys
from collections import deque
from math import radians
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import clean_scene, export_model, load_model

MAX_HULL_VERTICES = 64
# Voxels along the model's longest side
GRID = 40
# Connected parts smaller than this share of the solid are dropped as noise
MIN_PART_SHARE = 0.002
# Splitting stops once the hulls cover fewer empty voxels than this share of the solid
CONCAVITY_TARGET = 0.08


def mesh_objects():
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.data.polygons]


def world_vertices(objects):
    bpy.context.view_layer.update()
    arrays = []
    for obj in objects:
        mesh = obj.data
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        matrix = np.array(obj.matrix_world, dtype=np.float64)
        arrays.append(co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3])
    points = np.concatenate(arrays) if arrays else np.empty((0, 3))
    if len(points) < 4:
        raise ValueError("The model has too few vertices for collision")
    return points


# ---------------- Convex hulls ----------------

def hull_bmesh(points):
    """Convex hull of the points as a BMesh, or None when the points are flat or too few."""
    if len(points) < 4:
        return None
    bm = bmesh.new()
    verts = [bm.verts.new(Vector(p)) for p in points]
    result = bmesh.ops.convex_hull(bm, input=verts, use_existing_faces=False)
    unused = {v for v in result["geom_interior"] + result["geom_unused"] if isinstance(v, bmesh.types.BMVert)}
    if unused:
        bmesh.ops.delete(bm, geom=list(unused), context="VERTS")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    if len(bm.faces) < 4 or bm.calc_volume() <= 1e-12:
        bm.free()
        return None
    return bm


def hull_volume(points):
    bm = hull_bmesh(points)
    if bm is None:
        return 0.0
    try:
        return abs(bm.calc_volume())
    finally:
        bm.free()


def farthest_points(points, count):
    """Evenly spread subset: start from the point farthest from the centroid."""
    points = np.asarray(points, dtype=np.float64)
    chosen = [int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < count:
        index = int(np.argmax(distance))
        if distance[index] <= 0:
            break
        chosen.append(index)
        distance = np.minimum(distance, np.linalg.norm(points - points[index], axis=1))
    return points[chosen]


def enclose(bm, points):
    """Scale a reduced hull about its centroid until it contains every point again, so the
    collision never sits inside the visible surface."""
    bm.normal_update()
    center = sum((v.co for v in bm.verts), Vector()) / len(bm.verts)
    normals = np.array([tuple(face.normal) for face in bm.faces])
    offsets = np.array([face.normal.dot(face.verts[0].co - center) for face in bm.faces])
    if np.any(offsets <= 1e-12):
        return
    reach = (points - np.array(center)) @ normals.T / offsets
    factor = float(reach.max())
    if factor > 1.0:
        for vert in bm.verts:
            vert.co = center + (vert.co - center) * factor


def simplified_hull(points, limit=MAX_HULL_VERTICES):
    """Convex hull with at most `limit` vertices, as a list of vertex coordinates and faces."""
    bm = hull_bmesh(points)
    if bm is None:
        return None
    if len(bm.verts) > limit:
        full = np.array([tuple(v.co) for v in bm.verts])
        # Merge nearly coplanar facets first: this keeps the shape and drops many vertices.
        bmesh.ops.dissolve_limit(bm, angle_limit=radians(2), verts=bm.verts[:], edges=bm.edges[:])
        remaining = [tuple(v.co) for v in bm.verts]
        bm.free()
        subsampled = len(remaining) > limit
        if subsampled:
            remaining = farthest_points(remaining, limit)
        bm = hull_bmesh(remaining)
        if bm is None:
            return None
        if subsampled:
            enclose(bm, full)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    verts = [tuple(v.co) for v in bm.verts]
    index = {v: i for i, v in enumerate(bm.verts)}
    faces = [[index[v] for v in face.verts] for face in bm.faces]
    volume = abs(bm.calc_volume())
    bm.free()
    return verts, faces, volume


# ---------------- Voxels ----------------

def solid_object(objects, voxel):
    """A watertight copy of the model (voxel remesh), or None when remeshing fails."""
    bm = bmesh.new()
    for obj in objects:
        copy = obj.data.copy()
        copy.transform(obj.matrix_world)
        bm.from_mesh(copy)
        bpy.data.meshes.remove(copy)
    mesh = bpy.data.meshes.new("CollisionSolid")
    bm.to_mesh(mesh)
    bm.free()
    solid = bpy.data.objects.new("CollisionSolid", mesh)
    bpy.context.scene.collection.objects.link(solid)
    bpy.ops.object.select_all(action="DESELECT")
    solid.select_set(True)
    bpy.context.view_layer.objects.active = solid
    mesh.remesh_voxel_size = voxel
    try:
        status = bpy.ops.object.voxel_remesh()
    except RuntimeError:
        status = set()
    if "FINISHED" not in status or not solid.data.polygons:
        bpy.data.objects.remove(solid, do_unlink=True)
        return None
    return solid


def voxelize(objects, low, voxel, dims):
    """Occupancy grid: rays along X, Y and Z through every column, counting entries and exits.

    A voxel is filled when any ray passes through solid inside it, so thin walls in any
    direction stay in the grid.
    """
    solid = solid_object(objects, voxel / 3)
    source = [solid] if solid else objects
    bm = bmesh.new()
    for obj in source:
        copy = obj.data.copy()
        copy.transform(obj.matrix_world)
        bm.from_mesh(copy)
        bpy.data.meshes.remove(copy)
    bm.normal_update()
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    if solid:
        bpy.data.objects.remove(solid, do_unlink=True)

    occupied = np.zeros(dims, dtype=bool)
    extent = float(max(dims)) * voxel
    step = extent * 1e-6
    # A small offset keeps rays off edges shared by two triangles.
    jitter = (0.5 + 0.0137, 0.5 - 0.0071)
    for axis in range(3):
        a, b = [i for i in range(3) if i != axis]
        direction = Vector((0.0, 0.0, 0.0))
        direction[axis] = 1.0
        for i in range(dims[a]):
            for j in range(dims[b]):
                origin = Vector((0.0, 0.0, 0.0))
                origin[a] = low[a] + (i + jitter[0]) * voxel
                origin[b] = low[b] + (j + jitter[1]) * voxel
                origin[axis] = low[axis] - voxel
                depth = 0
                start = None
                for _ in range(1024):
                    location, normal, _index, _distance = bvh.ray_cast(origin, direction)
                    if location is None:
                        break
                    position = location[axis]
                    if normal[axis] < 0:
                        if depth == 0:
                            start = position
                        depth += 1
                    elif depth > 0:
                        depth -= 1
                        if depth == 0:
                            first = max(0, int((start - low[axis]) / voxel))
                            last = min(dims[axis] - 1, int((position - low[axis]) / voxel))
                            index = [0, 0, 0]
                            index[a], index[b] = i, j
                            for k in range(first, last + 1):
                                index[axis] = k
                                occupied[tuple(index)] = True
                    origin = location + direction * step
    return occupied, solid is not None


def components(cells, occupied_shape):
    """Splits voxel indices (N x 3) into 6-connected parts."""
    if len(cells) == 0:
        return []
    lookup = -np.ones(occupied_shape, dtype=np.int64)
    lookup[tuple(cells.T)] = np.arange(len(cells))
    label = -np.ones(len(cells), dtype=np.int64)
    parts = []
    offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    shape = np.array(occupied_shape)
    for seed in range(len(cells)):
        if label[seed] >= 0:
            continue
        current = len(parts)
        label[seed] = current
        members = [seed]
        queue = deque([seed])
        while queue:
            x, y, z = cells[queue.popleft()]
            for dx, dy, dz in offsets:
                nx, ny, nz = x + dx, y + dy, z + dz
                if 0 <= nx < shape[0] and 0 <= ny < shape[1] and 0 <= nz < shape[2]:
                    neighbor = lookup[nx, ny, nz]
                    if neighbor >= 0 and label[neighbor] < 0:
                        label[neighbor] = current
                        members.append(neighbor)
                        queue.append(neighbor)
        parts.append(cells[members])
    return parts


CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])


class Decomposer:
    """Measures each part's concavity as the empty voxels its convex hull would cover."""

    def __init__(self, occupied, low, voxel, minimum):
        self.occupied = occupied
        self.low = np.array(low, dtype=np.float64)
        self.voxel = voxel
        self.minimum = minimum
        padded = np.pad(occupied, 1)
        inner = padded[1:-1, 1:-1, 1:-1]
        neighbors_full = (
            padded[2:, 1:-1, 1:-1] & padded[:-2, 1:-1, 1:-1]
            & padded[1:-1, 2:, 1:-1] & padded[1:-1, :-2, 1:-1]
            & padded[1:-1, 1:-1, 2:] & padded[1:-1, 1:-1, :-2]
        )
        # Interior points never lie on a hull: even a cut face is inside the hull of its rim.
        self.surface = inner & ~neighbors_full
        self.cache = {}

    def points(self, part):
        """World positions of the corners of the part's surface voxels."""
        part = part[self.surface[tuple(part.T)]]
        corners = np.unique((part[:, None, :] + CORNERS[None, :, :]).reshape(-1, 3), axis=0)
        return self.low + corners * self.voxel

    def waste(self, part):
        key = hashlib.sha1(np.ascontiguousarray(part).tobytes()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        value = 0
        bm = hull_bmesh(self.points(part))
        if bm is not None:
            # Merging coplanar triangles keeps the shape and leaves few planes to test.
            bmesh.ops.dissolve_limit(bm, angle_limit=radians(0.1), verts=bm.verts[:], edges=bm.edges[:])
            bm.normal_update()
            center = sum((v.co for v in bm.verts), Vector()) / len(bm.verts)
            normals, offsets = [], []
            for face in bm.faces:
                normal = face.normal.copy()
                if normal.dot(center - face.verts[0].co) > 0:
                    normal.negate()
                normals.append(tuple(normal))
                offsets.append(normal.dot(face.verts[0].co))
            bm.free()
            normals = np.array(normals)
            offsets = np.array(offsets)
            # The hull lies within the part's voxel cubes, so only that box can be covered.
            lo, hi = part.min(axis=0), part.max(axis=0)
            box = np.indices(hi - lo + 1).reshape(3, -1).T + lo
            empty = box[~self.occupied[tuple(box.T)]]
            for start in range(0, len(empty), 20_000):
                chunk = empty[start:start + 20_000]
                centers = self.low + (chunk + 0.5) * self.voxel
                inside = np.all(centers @ normals.T - offsets <= -1e-6 * self.voxel, axis=1)
                value += int(inside.sum())
        self.cache[key] = value
        return value

    def pieces(self, cells):
        return [p for p in components(cells, self.occupied.shape) if len(p) >= self.minimum]

    @staticmethod
    def cuts(part, axis, count=4):
        """Cut planes where the cross-section changes most (a table top over its legs, the
        elbow of an L), plus the middle."""
        low, high = int(part[:, axis].min()), int(part[:, axis].max())
        if high - low < 1:
            return []
        counts = np.bincount(part[:, axis] - low, minlength=high - low + 1)
        delta = np.abs(np.diff(counts))
        cuts = {low + int(i) + 1 for i in np.argsort(-delta, kind="stable")[:count] if delta[i] > 0}
        cuts.add(low + (high - low + 1) // 2)
        return sorted(c for c in cuts if low < c <= high)

    def best_split(self, part, budget):
        """Best cut of `part` into at most `budget` connected pieces: (waste, pieces)."""
        best = None
        for axis in range(3):
            for cut in self.cuts(part, axis):
                mask = part[:, axis] < cut
                pieces = self.pieces(part[mask]) + self.pieces(part[~mask])
                if not pieces or len(pieces) > budget:
                    continue
                cost = sum(self.waste(piece) for piece in pieces)
                if best is None or cost < best[0]:
                    best = (cost, pieces)
        return best


def decompose(occupied, low, voxel, max_hulls):
    cells = np.argwhere(occupied)
    total = len(cells)
    decomposer = Decomposer(occupied, low, voxel, max(1, int(total * MIN_PART_SHARE)))
    parts = sorted(decomposer.pieces(cells), key=len, reverse=True)
    entries = [{"cells": part, "final": False} for part in parts[:max_hulls]]

    while len(entries) < max_hulls:
        waste = {id(e): decomposer.waste(e["cells"]) for e in entries}
        solid = sum(len(e["cells"]) for e in entries)
        if sum(waste.values()) <= CONCAVITY_TARGET * solid:
            break
        candidates = [e for e in entries if not e["final"] and waste[id(e)] > 0]
        if not candidates:
            break
        entry = max(candidates, key=lambda e: waste[id(e)])
        split = decomposer.best_split(entry["cells"], max_hulls - len(entries) + 1)
        # A split that does not reduce waste is still kept: a ring cut once gives two C shapes
        # with the same waste, and only the next cuts pay off. The hull budget ends the loop.
        if split is None or split[0] > waste[id(entry)]:
            entry["final"] = True
            continue
        entries = [e for e in entries if e is not entry]
        entries.extend({"cells": piece, "final": False} for piece in split[1])

    kept = sum(len(e["cells"]) for e in entries)
    return [decomposer.points(e["cells"]) for e in entries], (total - kept) / max(1, total)


# ---------------- Build ----------------

def require_static(objects):
    """Hulls follow the rest pose, and exporting them flattens the scene, which would drop a
    skeleton: collision is for static meshes only."""
    if any(obj.type == "ARMATURE" for obj in bpy.context.scene.objects) or any(
        obj.data.shape_keys or obj.find_armature() for obj in objects
    ):
        raise ValueError("Collision supports static meshes only; this model has a skeleton or shape keys")


def build_hulls(method, max_hulls):
    objects = mesh_objects()
    if not objects:
        raise ValueError("The model contains no mesh faces")
    require_static(objects)
    points = world_vertices(objects)
    low = points.min(axis=0)
    high = points.max(axis=0)
    size = high - low
    if size.max() <= 1e-9:
        raise ValueError("The model has zero extent")
    details = {"requested_method": method}

    point_sets = []
    if method == "box":
        # A flat model still needs a box with volume.
        pad = np.where(size < size.max() * 1e-3, size.max() * 5e-4, 0.0)
        lo, hi = low - pad, high + pad
        point_sets = [np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])]
    elif method == "convex":
        point_sets = [points]
    else:
        voxel = float(size.max()) / GRID
        dims = tuple(int(max(1, np.ceil(s / voxel))) for s in size)
        occupied, watertight = voxelize(objects, low, voxel, dims)
        details.update({
            "voxel_size_m": round(voxel, 6),
            "grid": list(dims),
            "solid_volume_m3": round(float(occupied.sum()) * voxel ** 3, 6),
            "voxel_remesh": watertight,
        })
        if occupied.any():
            point_sets, dropped = decompose(occupied, low, voxel, max_hulls)
            details["dropped_share"] = round(dropped, 4)
            if len(point_sets) == 1:
                # Nearly convex: the hull of the real vertices is tighter than one of voxel corners.
                point_sets = [points]
                details["note"] = "The model is nearly convex; used one hull of its vertices"
        if not point_sets:
            details["note"] = "The model could not be voxelized; used one convex hull instead"
            method = "convex"
            point_sets = [points]

    hulls = []
    for points_of_hull in point_sets:
        hull = simplified_hull(points_of_hull)
        if hull is not None:
            hulls.append(hull)
    if not hulls and method != "box":
        # Flat input: fall back to a padded box.
        created, box_details = build_hulls("box", 1)
        box_details.update({
            "requested_method": details["requested_method"],
            "note": "The model is too flat for a convex hull; used a box instead",
        })
        return created, box_details
    if not hulls:
        raise RuntimeError("Could not build a collision hull for this model")

    created = []
    for index, (verts, faces, _volume) in enumerate(hulls):
        name = f"Collision_{index:02d}"
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        created.append(obj)
    details.update({
        "method": method,
        "hulls": len(hulls),
        "hull_vertices": [len(h[0]) for h in hulls],
        "hull_volume_m3": round(sum(h[2] for h in hulls), 6),
        "model_size_m": [round(float(s), 4) for s in size],
    })
    return created, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", choices=("box", "convex", "decomposed"), default="decomposed")
    parser.add_argument("--max-hulls", type=int, default=8)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    try:
        if not 1 <= args.max_hulls <= 32:
            raise ValueError("--max-hulls must be between 1 and 32")
        clean_scene()
        load_model(str(args.input.resolve()))
        hulls, details = build_hulls(args.method, args.max_hulls)
        keep = set(hulls)
        for obj in list(bpy.context.scene.objects):
            if obj not in keep:
                bpy.data.objects.remove(obj, do_unlink=True)
        export_model(str(args.output.resolve()))
        if not args.output.is_file() or args.output.stat().st_size == 0:
            raise RuntimeError("Blender did not write the collision GLB")
        report = {"success": True, **details}
    except Exception as error:
        report = {"success": False, "error": str(error)}
    print("---LUDIUM_COLLISION_BEGIN---")
    print(json.dumps(report))
    print("---LUDIUM_COLLISION_END---")
    if not report["success"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
