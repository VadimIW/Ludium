"""Orthographic camera guides from one aligned glTF mesh."""

from io import BytesIO
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import trimesh
from numba import njit
from PIL import Image, ImageFilter


SIZE = 768
CAMERAS = {
    "front": ((0, 0, 1), (0, 1, 0)),
    "back": ((0, 0, -1), (0, 1, 0)),
    "left": ((-1, 0, 0), (0, 1, 0)),
    "right": ((1, 0, 0), (0, 1, 0)),
    "top": ((0, 1, 0), (0, 0, -1)),
    "bottom": ((0, -1, 0), (0, 0, -1)),
}


@njit
def _rasterize(projected, faces, size):
    depth = np.full((size, size), -np.inf, dtype=np.float32)
    visible = np.full((size, size), -1, dtype=np.int32)
    for index in range(len(faces)):
        a, b, c = projected[faces[index]]
        u, v = b - a, c - a
        area = u[0] * v[1] - u[1] * v[0]
        if abs(area) < 1e-8:
            continue
        x0 = max(0, int(np.ceil(min(a[0], b[0], c[0]))))
        x1 = min(size - 1, int(np.floor(max(a[0], b[0], c[0]))))
        y0 = max(0, int(np.ceil(min(a[1], b[1], c[1]))))
        y1 = min(size - 1, int(np.floor(max(a[1], b[1], c[1]))))
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                ax, ay = x - a[0], y - a[1]
                s = (ax * v[1] - ay * v[0]) / area
                t = (u[0] * ay - u[1] * ax) / area
                if s < -1e-6 or t < -1e-6 or s + t > 1.000001:
                    continue
                z = a[2] + s * u[2] + t * v[2]
                if z > depth[y, x]:
                    depth[y, x] = z
                    visible[y, x] = index
    return depth, visible


def _camera(vertices, faces, toward_camera, up, size):
    forward = np.asarray(toward_camera, dtype=np.float32)
    forward /= np.linalg.norm(forward)
    right = np.cross(up, forward)
    right /= np.linalg.norm(right)
    vertical = np.cross(forward, right)
    projection = np.ascontiguousarray(vertices @ np.stack((right, -vertical, forward)).T, dtype=np.float32)
    projection[:, :2] = projection[:, :2] * (size * 0.76) + (size - 1) / 2
    depth, visible = _rasterize(projection, faces, size)
    return projection, depth, visible, right, vertical, forward


def _fit_mask(mask):
    image = Image.fromarray(mask.astype(np.uint8) * 255)
    box = image.getbbox()
    if box is None:
        raise ValueError("The reference or the guide mesh has an empty outline")
    cropped = image.crop(box).resize((96, 96), Image.Resampling.NEAREST)
    return np.asarray(cropped) > 0, box


def _perimeter_colors(rgba, foreground, box, face_height, base):
    _, y0, _, y1 = box
    rows, colors, widths = [], [], []
    for y in range(y0, y1):
        x = np.flatnonzero(foreground[y])
        if len(x) < 6:
            continue
        a, b, c, d = (int(fraction * (len(x) - 1)) for fraction in (0.04, 0.18, 0.82, 0.96))
        edges = np.concatenate((x[a:b + 1], x[c:d + 1]))
        rows.append(y - y0)
        colors.append(np.median(rgba[y, edges, :3], axis=0))
        widths.append(x[-1] - x[0] + 1)
    if not rows:
        return None

    # Estimate the hidden material from the object edges, avoiding central face details.
    height = np.arange(y1 - y0)
    profile = np.stack([np.interp(height, rows, channel) for channel in np.asarray(colors).T], axis=1)
    # Keep accent colors on narrow components such as a handle. Use the main material on the
    # far side of the broad body, where a front lens or latch could bleed into an entire band.
    relative_width = np.interp(height, rows, widths) / max(widths)
    body = 0.9 * np.clip((relative_width - 0.54) / 0.26, 0, 1)[:, None]
    profile = profile * (1 - body) + base * body
    smooth = Image.fromarray(profile[:, None].astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=4))
    low, high = face_height.min(), face_height.max()
    height_pixels = (high - face_height) * (y1 - y0 - 1) / max(1e-6, high - low)
    return np.asarray(smooth, dtype=np.float32)[height_pixels.round().astype(int), 0]


def _face_colors(vertices, faces, reference):
    rgba = np.asarray(reference)
    foreground = rgba[:, :, 3] >= 128
    if not foreground.any():
        foreground = rgba[:, :, 3] > 0
    source_mask, source_box = _fit_mask(foreground)
    base = np.median(rgba[:, :, :3][foreground], axis=0)
    edge_colors = _perimeter_colors(rgba, foreground, source_box, vertices[faces, 1].mean(axis=1), base)
    colors = edge_colors if edge_colors is not None else np.broadcast_to(base, (len(faces), 3)).copy()

    # Match the concept silhouette near the learned front camera, then transfer color only
    # to surfaces visible in that camera.
    candidates = []
    for side in (-0.38, 0.0, 0.38):
        for high in (0.0, 0.26):
            projection, depth, visible, *_ = _camera(vertices, faces, (side, high, 1), (0, 1, 0), 256)
            mask, box = _fit_mask(visible >= 0)
            score = np.count_nonzero(mask & source_mask) / np.count_nonzero(mask | source_mask)
            candidates.append((score, projection, depth, box))
    score, projection, depth, (x0, y0, x1, y1) = max(candidates, key=lambda candidate: candidate[0])
    if score < 0.57:
        return colors

    medians = projection[faces].mean(axis=1)
    x, y = medians[:, :2].round().astype(int).T
    px0, py0, px1, py1 = source_box
    px = (px0 + (medians[:, 0] - x0) * (px1 - px0) / max(1, x1 - x0)).astype(int)
    py = (py0 + (medians[:, 1] - y0) * (py1 - py0) / max(1, y1 - y0)).astype(int)
    px = px.clip(0, reference.width - 1)
    py = py.clip(0, reference.height - 1)
    weight = 0.86 * np.clip(1 - abs(depth[y, x] - medians[:, 2]) / 0.022, 0, 1) * foreground[py, px]
    colors = (1 - weight[:, None]) * colors + weight[:, None] * rgba[py, px, :3]
    return colors


def render_guides(glb: bytes, reference: Image.Image) -> bytes:
    if glb[:4] != b"glTF":
        raise ValueError("The camera guide needs a GLB mesh")
    scene = trimesh.load_scene(BytesIO(glb), file_type="glb", process=False, allow_remote=False)
    mesh = scene.to_geometry()
    if not isinstance(mesh, trimesh.Trimesh) or not 1 <= len(mesh.faces) <= 1_000_000:
        raise ValueError("The guide mesh must have between 1 and 1,000,000 triangles")
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("The guide mesh contains invalid vertices or faces")
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    extent = (high - low).max()
    if extent <= 0:
        raise ValueError("The guide mesh has no volume")
    vertices = (vertices - (low + high) / 2) / extent
    colors = _face_colors(vertices, faces, reference.convert("RGBA"))
    normals = np.asarray(mesh.face_normals)

    bundle = BytesIO()
    with ZipFile(bundle, "w", ZIP_STORED) as archive:
        for name, (direction, up) in CAMERAS.items():
            _, _, visible, right, vertical, forward = _camera(vertices, faces, direction, up, SIZE)
            light = 0.65 * forward + 0.62 * vertical - 0.40 * right
            intensity = 0.56 + 0.52 * np.maximum(0, normals @ light)
            shaded = (colors * intensity[:, None] + 14).clip(0, 255).astype(np.uint8)
            inside = visible >= 0
            if not inside.any():
                raise ValueError(f"The guide mesh is edge-on in the {name} view")
            rgba = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
            rgba[inside, :3] = shaded[visible[inside]]
            rgba[inside, 3] = 255
            encoded = BytesIO()
            Image.fromarray(rgba).save(encoded, format="PNG")
            archive.writestr(f"{name}.png", encoded.getvalue())
    return bundle.getvalue()
