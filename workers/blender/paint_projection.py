"""Orthographic visibility and UV lookups for painting a static mesh on the CPU."""

import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


# Blender coordinates after glTF import: +Z is up, -Y faces the front camera.
CAMERAS = (
    ("front", (0, -1, 0), (0, 0, 1)), ("back", (0, 1, 0), (0, 0, 1)),
    ("left", (-1, 0, 0), (0, 0, 1)), ("right", (1, 0, 0), (0, 0, 1)),
    ("top", (0, 0, 1), (0, 1, 0)), ("bottom", (0, 0, -1), (0, 1, 0)),
)


def mesh_arrays(objects, uv_name):
    vertices, faces, corners, orientation = [], [], [], []
    offset = 0
    for obj in objects:
        mesh = obj.data
        mesh.calc_loop_triangles()
        matrix = np.asarray(obj.matrix_world)
        xyz = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", xyz.ravel())
        vertices.append(xyz @ matrix[:3, :3].T + matrix[:3, 3])
        indices = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", indices.ravel())
        faces.append(indices + offset)
        offset += len(xyz)
        mesh.loop_triangles.foreach_get("loops", indices.ravel())
        uv = np.empty((len(mesh.loops), 2), dtype=np.float32)
        mesh.uv_layers[uv_name].data.foreach_get("uv", uv.ravel())
        corners.append(uv[indices])
        orientation.append(np.full(len(indices), np.sign(np.linalg.det(matrix[:3, :3]))))
    vertices = np.concatenate(vertices)
    span = np.ptp(vertices, axis=0).max()
    if not np.isfinite(vertices).all() or span <= 0:
        raise ValueError("The mesh has invalid bounds")
    vertices = ((vertices - (vertices.min(0) + vertices.max(0)) / 2) / span).astype(np.float32)
    faces = np.concatenate(faces)
    tri = vertices[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    normals *= np.concatenate(orientation)[:, None]
    return vertices, faces, np.concatenate(corners), normals


def ray_grid(tree, size, origin, step_x, step_y, direction):
    """Return the index and depth of the first triangle visible at each pixel."""
    origin, step_x, step_y = Vector(origin), Vector(step_x), Vector(step_y)
    direction = Vector(direction)
    ids = np.full((size, size), -1, dtype=np.int32)
    depth = np.full((size, size), np.inf, dtype=np.float32)
    for y in range(size):
        point = origin + y * step_y
        for x in range(size):
            _, _, index, distance = tree.ray_cast(point, direction)
            if index is not None:
                ids[y, x], depth[y, x] = index, distance
            point += step_x
    return ids, depth


def interpolate(triangles, points, values):
    """Interpolate per-corner values at 2D screen or UV coordinates."""
    ab = triangles[:, 1] - triangles[:, 0]
    ac = triangles[:, 2] - triangles[:, 0]
    ap = points - triangles[:, 0]
    determinant = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    determinant[np.abs(determinant) < 1e-14] = 1
    b = ((ap[:, 0] * ac[:, 1] - ap[:, 1] * ac[:, 0]) / determinant).clip(0, 1)
    c = ((ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]) / determinant).clip(0, 1 - b)
    return values[:, 0] + b[:, None] * (values[:, 1] - values[:, 0]) + c[:, None] * (values[:, 2] - values[:, 0])


def patch_normals(vertices, faces, normals):
    """Estimate a continuous camera preference on the surface, including across UV splits."""
    _, welded = np.unique(np.round(vertices, 6), axis=0, return_inverse=True)
    triangles = welded[faces]
    points = vertices[faces]
    area = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    directions = np.zeros((welded.max() + 1, 3), dtype=np.float32)
    for corner in triangles.T:
        np.add.at(directions, corner, normals * area[:, None])
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    edges = np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges.T
    degree = np.maximum(1, np.bincount(np.concatenate((a, b)), minlength=len(directions)))
    for _ in range(4):
        neighbors = np.zeros_like(directions)
        np.add.at(neighbors, a, directions[b])
        np.add.at(neighbors, b, directions[a])
        directions = (.4 * directions + .6 * neighbors / degree[:, None]).astype(np.float32)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
    return directions[welded]


def padding(image, known, steps, allowed=None):
    """Extend painted pixels across small sampling gaps or into the atlas gutter."""
    for _ in range(steps):
        colors = np.zeros_like(image)
        count = np.zeros(known.shape, dtype=np.uint8)
        for dst, src in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]),
                         (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:])):
            colors[dst] += image[src] * known[src][..., None]
            count[dst] += known[src]
        fill = ~known & (count > 0)
        if allowed is not None:
            fill &= allowed
        if not fill.any():
            break
        image[fill] = colors[fill] / count[fill, None]
        known[fill] = True


class SurfaceAtlas:
    def __init__(self, objects, uv_name, size, view_size):
        self.size = size
        vertices, faces, uv, normals = mesh_arrays(objects, uv_name)
        corners = np.pad(uv.reshape(-1, 2), ((0, 0), (0, 1)))
        uv_tree = BVHTree.FromPolygons(corners.tolist(), np.arange(len(corners)).reshape(-1, 3).tolist(), all_triangles=True)
        uv_ids, _ = ray_grid(uv_tree, size, (0.5/size, 0.5/size, 1), (1/size, 0, 0), (0, 1/size, 0), (0, 0, -1))
        del uv_tree, corners
        self.surface = uv_ids >= 0
        y, x = np.where(self.surface)
        if not len(x):
            raise ValueError("The mesh has no paintable UV surface")
        self.texels = y * size + x
        tid = uv_ids[y, x]
        samples = (np.column_stack((x, y)) + 0.5) / size
        points = interpolate(uv[tid], samples, vertices[faces[tid]])
        smooth = interpolate(uv[tid], samples, patch_normals(vertices, faces, normals)[faces[tid]])
        smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-12)
        tree = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
        self.views = []
        self.weights = []
        length = 1.15
        scale = view_size / length
        center = (view_size - 1) / 2
        for i, (name, direction, vertical) in enumerate(CAMERAS):
            forward, up = np.array(direction), np.array(vertical)
            right = np.cross(up, forward)
            origin = 2 * forward - (center / scale) * (right + up)
            ids, depth = ray_grid(tree, view_size, origin, right / scale, up / scale, -forward)
            ys, xs = np.where(ids >= 0)
            seen = ids[ys, xs]
            basis = np.stack((right, up)).T
            screen = vertices @ basis * scale + center
            view_uv = interpolate(screen[faces[seen]], np.column_stack((xs, ys)), uv[seen])
            ux, uy = (view_uv * size).astype(np.int32).clip(0, size - 1).T
            atlas_pixels = uy * size + ux
            screen_xy = np.rint(points @ basis * scale + center).astype(np.int32).clip(0, view_size - 1)
            px, py = screen_xy.T
            facing = normals[tid] @ forward
            # Checking depth as well as angle prevents a front decal bleeding onto the rear.
            visible = (ids[py, px] == tid) | (np.abs(depth[py, px] - (2 - points @ forward)) < 1.2 / scale)
            weight = np.clip(facing, 0, 1) * (.02 + np.clip(smooth @ forward, 0, 1)**3)
            self.weights.append(np.where(visible, weight, 0).astype(np.float32))
            lighting = (0.48 + 0.26 * np.maximum(0, normals[seen] @ (0.7 * forward + 0.4 * up - 0.25 * right)))
            self.views.append((name, (ys, xs), atlas_pixels, lighting, (py, px)))
        self.color = np.zeros((size, size, 3), dtype=np.float32)
        self.known = np.zeros((size, size), dtype=bool)
        self.view_size = view_size
        best = np.maximum.reduce(self.weights)
        for weight in self.weights:
            weight[weight < best * .05] = 0

    def paint(self, editor):
        total = np.zeros(len(self.texels), dtype=np.float32)
        for i, (name, pixels, atlas_pixels, light, lookup) in enumerate(self.views):
            weight = self.weights[i]
            assigned = weight > 0
            if not assigned.any():
                continue
            guide = np.full((self.view_size, self.view_size, 3), 0.78, dtype=np.float32)
            known = self.known.ravel()[atlas_pixels]
            guide[pixels] = np.where(known[:, None], self.color.reshape(-1, 3)[atlas_pixels], light[:, None])
            mask = np.zeros(guide.shape[:2], dtype=bool)
            mask[pixels] = ~known
            # Subpixel UV sampling can resolve a different atlas cell at the silhouette.
            # Explicitly request every screen sample we will commit to this view's UV islands.
            py, px = lookup
            mask[py[assigned], px[assigned]] = True
            painted = editor(name, guide, mask, i)
            texels = self.texels[assigned]
            # Keep aligned details sharp on facing surfaces and crossfade around a corner.
            # Only observed texels participate; a hidden rear face never receives front pixels.
            total[assigned] += weight[assigned]
            amount = (weight[assigned] / total[assigned])[:, None]
            flat = self.color.reshape(-1, 3)
            flat[texels] += amount * (painted[py[assigned], px[assigned]] - flat[texels])
            self.known.ravel()[texels] = True
        count = int(self.known.sum())
        if not count:
            raise ValueError("The cameras could not see any paintable surface")
        coverage = count / len(self.texels)
        fallback = np.median(self.color[self.known], axis=0)
        padding(self.color, self.known, 8, self.surface)
        self.color[self.surface & ~self.known] = fallback
        padding(self.color, self.surface.copy(), max(4, self.size // 128))
        return coverage
