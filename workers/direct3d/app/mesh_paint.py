"""CPU stages of mesh painting, in glTF world coordinates and top-left image coordinates."""

import io
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .paint_glb import PaintGlb, check, sha, uv_problem
from . import paint_materials, paint_exemplar
from .view_guides import CAMERAS, _camera, _rasterize


ORDER = ("front", "right", "back", "left", "top", "bottom")
PRESET = "ortho-base-color-v1"


def json_file(path, data):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8"
    ) as temp:
        json.dump(data, temp, ensure_ascii=False, indent=2, allow_nan=False)
    Path(temp.name).replace(path)


def file_hash(path):
    return sha(path.read_bytes())


def f32_id(values):
    return sha(np.ascontiguousarray(values, dtype="<f4").tobytes())


def work_geometry(tri):
    lo, hi = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
    extent = (hi - lo).max()
    check(np.isfinite(extent) and extent > 0, "Empty mesh bounds")
    transform = np.eye(4)
    transform[:3, :3] /= extent
    transform[:3, 3] = -(lo + hi) / (2 * extent)
    work = np.asarray(tri @ transform[:3, :3].T + transform[:3, 3], np.float32)
    normal = np.cross(work[:, 1] - work[:, 0], work[:, 2] - work[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-20)
    return work, normal, transform


def camera_views(folder, tri, normals, size):
    vertices = tri.reshape(-1, 3)
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    views = []
    for role in ORDER:
        sub = folder / role
        sub.mkdir(exist_ok=True)
        _, z, hit, right, vertical, forward = _camera(
            vertices, faces, *CAMERAS[role], size
        )
        mask = hit >= 0
        # _camera maximizes signed Z. All consumers below use distance from camera.
        depth = np.where(mask, 2 - z, 0).astype(np.float32)
        matrix = np.column_stack(
            (
                np.stack((right * (size * 0.76), -vertical * (size * 0.76), -forward)),
                [(size - 1) / 2, (size - 1) / 2, 2],
            )
        )
        value = 123 + 72 * np.clip(
            normals @ (0.75 * forward + 0.45 * vertical - 0.32 * right), -0.5, 1
        )
        guide = np.full((size, size, 3), 225, dtype=np.uint8)
        guide[mask] = value[hit[mask], None].astype(np.uint8)
        Image.fromarray(guide).save(sub / "guide.png")
        Image.fromarray(mask.astype(np.uint8) * 255).save(sub / "mask.png")
        np.save(sub / "depth.npy", depth, allow_pickle=False)
        np.save(sub / "triangles.npy", hit, allow_pickle=False)
        views.append(
            {
                "id": role,
                "width": size,
                "height": size,
                "image_from_work": matrix.tolist(),
                "camera_dir_work": forward.tolist(),
                "guide": f"{role}/guide.png",
                "mask": f"{role}/mask.png",
                "depth": f"{role}/depth.npy",
                "hashes": {
                    name: file_hash(sub / name)
                    for name in ("guide.png", "mask.png", "depth.npy", "triangles.npy")
                },
            }
        )
    return views


def prepare(folder, glb, mesh_version_id, atlas_size=1024, frame_size=768, cache=None):
    start = time.perf_counter()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    check(
        atlas_size in (64, 128, 256, 512, 1024, 2048) and 64 <= frame_size <= 1024,
        "Invalid atlas or frame size",
    )
    src = PaintGlb(glb)
    original, _ = src.arrays()
    source_id = f32_id(original)
    mode = src.prepare_uv(atlas_size)
    prepared = src.encode()
    mesh = PaintGlb(prepared)
    triangles, uv = mesh.arrays()
    check(
        f32_id(triangles) == source_id,
        "UV preparation changed world triangles or winding",
    )
    invalid = uv_problem(uv)
    check(invalid is None, f"Could not prepare UV0: {invalid}")
    (folder / "prepared.glb").write_bytes(prepared)
    work, normals, matrix = work_geometry(triangles)
    normals *= np.concatenate([np.full(len(f), sign) for _, _, f, sign in mesh.parts])[
        :, None
    ]
    prepared_at = time.perf_counter()
    # World geometry includes hierarchy/transforms. UVs do not participate in this cache.
    key = sha((PRESET + source_id + f32_id(normals) + str(frame_size)).encode())
    cached = Path(cache) / key if cache is not None else None
    reused = cached is not None and (cached / "cameras.json").is_file()
    if reused:
        views = json.loads((cached / "cameras.json").read_text())
        for rec in views:
            sub = folder / rec["id"]
            sub.mkdir(exist_ok=True)
            for name, digest in rec["hashes"].items():
                source = cached / rec["id"] / name
                check(
                    file_hash(source) == digest,
                    "The cached camera bundle is incomplete",
                )
                shutil.copyfile(source, sub / name)
    else:
        views = camera_views(folder, work, normals, frame_size)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            staging = Path(tempfile.mkdtemp(dir=cached.parent))
            try:
                for rec in views:
                    shutil.copytree(folder / rec["id"], staging / rec["id"])
                json_file(staging / "cameras.json", views)
                try:
                    staging.rename(cached)
                except OSError:
                    if not cached.exists():
                        raise
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
    result = {
        "schema_version": 1,
        "preset_revision": PRESET,
        "mesh_version_id": str(mesh_version_id),
        "source_glb_sha256": sha(glb),
        "prepared_glb_sha256": sha(prepared),
        "geometry_sha256": source_id,
        "uv_sha256": f32_id(uv),
        "uv_preparation": mode,
        "world_to_work": matrix.tolist(),
        "atlas_size": atlas_size,
        "triangles": len(triangles),
        "frame_size": frame_size,
        "views": views,
        "camera_cache_reused": reused,
        "camera_cache_key": key,
        "timings_s": {
            "prepare_uv": prepared_at - start,
            "render": time.perf_counter() - prepared_at,
        },
    }
    json_file(folder / "geometry.json", result)
    return result


def uv_samples(uv, size):
    pts = np.pad((uv * size - 0.5).reshape(-1, 2), ((0, 0), (0, 1))).astype(np.float32)
    _, coverage = _rasterize(
        pts, np.arange(len(pts), dtype=np.int32).reshape(-1, 3), size
    )
    y, x = np.where(coverage >= 0)
    tid = coverage[y, x]
    origin, ab, ac = uv[tid, 0], uv[tid, 1] - uv[tid, 0], uv[tid, 2] - uv[tid, 0]
    ap = (np.column_stack((x, y)) + 0.5) / size - origin
    det = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    b = (ap[:, 0] * ac[:, 1] - ap[:, 1] * ac[:, 0]) / det
    c = (ab[:, 0] * ap[:, 1] - ab[:, 1] * ap[:, 0]) / det
    return y, x, tid, np.column_stack((1 - b - c, b, c))


def uv_islands(tri, uv):
    # An edge belongs to one chart only when both endpoint positions AND UVs coincide.
    corners = np.concatenate((tri, uv), axis=2).reshape(-1, 5)
    _, inverse = np.unique(corners, axis=0, return_inverse=True)
    ids = inverse.reshape(-1, 3)
    edges = np.sort(
        np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]]), axis=1
    )
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    joined = np.all(edges[order[:-1]] == edges[order[1:]], axis=1)
    a, b = order[:-1][joined] % len(tri), order[1:][joined] % len(tri)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(tri), len(tri)))
    return connected_components(graph, directed=False)[1] + 1


def antialias_reliefs(atlas, islands, face_islands, uv, y, x, tid, reliefs):
    """Integrate actual facet coverage inside each UV texel without blending across charts."""
    if not reliefs:
        return
    size = len(atlas)
    accent = np.zeros(len(uv), bool)
    tint = np.zeros((len(uv), 3), np.uint8)
    for r in reliefs:
        accent |= r.faces
        tint[r.faces] = r.face_colors[r.faces]
    center = np.zeros(islands.shape, bool)
    center[y, x] = accent[tid]
    active = ndimage.binary_dilation(center) & (islands > 0)
    if not active.any():
        return
    host = atlas.copy()
    has_host = ~center
    for chart in np.unique(islands[center]):
        mask = islands == chart
        box = ndimage.find_objects(mask.astype("u1"))[0]
        visible = mask[box] & (~center[box])
        if not visible.any():
            continue
        distance, near = ndimage.distance_transform_edt(~visible, return_indices=True)
        edge = mask[box] & center[box] & (distance <= 3)
        host[box][edge] = atlas[box][near[0][edge], near[1][edge]]
        has_host[box][edge] = True
    yy, xx = np.where(active)
    chart = islands[yy, xx]
    srgb = np.arange(256) / 255
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    middle = atlas[yy, xx]
    blend = linear[middle].copy()
    count = np.ones(len(yy))
    vertices = np.pad((uv * size - 0.5).reshape(-1, 2), ((0, 0), (0, 1))).astype("f4")
    triangles = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    for dy in (-1 / 3, 0, 1 / 3):
        for dx in (-1 / 3, 0, 1 / 3):
            if dx == dy == 0:
                continue
            _, sample = _rasterize(
                vertices - np.array([dx, dy, 0], "f4"), triangles, size
            )
            face = sample[yy, xx]
            use = (face >= 0) & (face_islands[face] == chart)
            is_accent = accent[face]
            use &= is_accent | has_host[yy, xx]
            rgb = np.where(is_accent[:, None], tint[face], host[yy, xx])
            blend[use] += linear[rgb[use]]
            count += use
    avg = blend / count[:, None]
    out = np.where(avg <= 0.0031308, 12.92 * avg, 1.055 * avg ** (1 / 2.4) - 0.055)
    atlas[yy, xx] = np.rint(out * 255).clip(0, 255).astype("u1")


def fill_islands(rgb, islands, projected, radius):
    for index, box in enumerate(ndimage.find_objects(islands), 1):
        if box is None:
            continue
        region = islands[box] == index
        known = projected[box] & region
        gaps = region & ~known
        if not known.any() or not gaps.any():
            continue
        distance, nearest = ndimage.distance_transform_edt(~known, return_indices=True)
        fill = gaps & (distance <= radius)
        rgb[box][fill] = rgb[box][nearest[0][fill], nearest[1][fill]]
        # Large holes receive a flat material tone from the observed rim of this chart.
        # This is fill, and never changes the projected coverage or camera ownership.
        labels, count = ndimage.label(gaps)
        for component, extent in enumerate(ndimage.find_objects(labels), 1):
            if extent is None or not np.any(
                (labels[extent] == component) & ~fill[extent]
            ):
                continue
            hole = labels == component
            ring = ndimage.binary_dilation(hole, iterations=2) & known
            if ring.any():
                rgb[box][hole & ~fill] = np.median(rgb[box][ring], axis=0)
    outside = islands == 0
    distance, nearest = ndimage.distance_transform_edt(outside, return_indices=True)
    gutter = outside & (distance <= radius)
    rgb[gutter] = rgb[nearest[0][gutter], nearest[1][gutter]]


def styled_foreground(image, for_sampling=False):
    if image.mode == "RGBA" and np.min(np.asarray(image)[:, :, 3]) < 128:
        return np.asarray(image)[:, :, 3] >= 128
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    rim = np.concatenate(
        [a.reshape(-1, 3) for a in (rgb[:3], rgb[-3:], rgb[:, :3], rgb[:, -3:])]
    )
    bg = np.median(rim, axis=0)
    noise = np.quantile(np.max(np.abs(rim - bg), axis=1), 0.98)
    distance = np.max(np.abs(rgb - bg), axis=2)
    mask = ndimage.binary_closing(distance > max(14, noise + 5), iterations=1)
    if for_sampling:
        # Pale antialiasing and the studio shadow may touch the outside of an edited
        # silhouette. Keep enclosed light markings; exclude background-connected matte.
        solid = ndimage.binary_fill_holes(distance > max(37, noise + 9))
        mask &= solid
    return mask


def camera_samples(
    folder,
    view,
    pixels,
    points,
    tid,
    normals,
    tri,
    painted_foreground=None,
    neighbours=None,
):
    role, w, h = view["id"], view["width"], view["height"]
    check(pixels.size == (w, h), f"{role}: styled frame dimensions changed")
    sub = folder / role
    mask = np.asarray(Image.open(sub / "mask.png")) > 0
    if painted_foreground is not None:
        mask &= ndimage.binary_erosion(painted_foreground, iterations=1)
    depth = np.load(sub / "depth.npy", allow_pickle=False)
    hit = np.load(sub / "triangles.npy", allow_pickle=False)
    check(
        depth.shape == hit.shape == mask.shape == (h, w) and depth.dtype == np.float32,
        "Invalid camera depth",
    )
    matrix = np.asarray(view["image_from_work"])
    coord = points @ matrix[:, :3].T + matrix[:, 3]
    x, y, d = coord.T
    forward = np.asarray(view["camera_dir_work"])
    dot = normals[tid] @ forward
    rgb = np.asarray(pixels.convert("RGB"))
    best = np.full(len(tid), np.inf)
    sample = np.zeros((len(tid), 3), dtype=np.uint8)
    sample_idx = np.zeros(len(tid), dtype=np.int32)
    # A texel on an inclined face has a different depth at the neighbouring pixel.
    # Test the target plane at the same ray as the saved depth sample.
    scale = np.linalg.norm(matrix[0, :3])
    slope_x = (normals[tid] @ matrix[0, :3]) / (scale**2 * np.maximum(dot, 1e-6))
    slope_y = (normals[tid] @ matrix[1, :3]) / (scale**2 * np.maximum(dot, 1e-6))
    in_frame = (x >= 0) & (y >= 0) & (x <= w - 1) & (y <= h - 1) & (dot > 1e-6)
    # Resolve a single agreeing neighbour. Bilinear colour across a depth edge leaks foreground.
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        px = np.clip(np.floor(x).astype(int) + dx, 0, w - 1)
        py = np.clip(np.floor(y).astype(int) + dy, 0, h - 1)
        other = np.maximum(hit[py, px], 0)
        same_plane = ((normals[other] * normals[tid]).sum(1) > 0.9999) & (
            np.abs(((tri[other, 0] - points) * normals[tid]).sum(1)) < 2e-6
        )
        shared_edge = False
        if neighbours is not None:
            shared_edge = (neighbours[tid] == other[:, None]).any(1) & (
                (normals[other] * normals[tid]).sum(1) > 0.94
            )
        ray_depth = d + slope_x * (px - x) + slope_y * (py - y)
        dist = (px - x) ** 2 + (py - y) ** 2
        ok = (
            in_frame
            & mask[py, px]
            & ((other == tid) | same_plane | shared_edge)
            & (np.abs(depth[py, px] - ray_depth) <= 0.80 / scale)
            & (dist < best)
        )
        best[ok] = dist[ok]
        sample[ok] = rgb[py[ok], px[ok]]
        sample_idx[ok] = py[ok] * w + px[ok]
    return np.isfinite(best), dot, sample, sample_idx


def project(
    folder,
    manifest,
    accepted,
    *,
    check_painted_foreground=False,
    concept=None,
    camera_references=None,
):
    start = time.perf_counter()
    folder = Path(folder)
    stored = json.loads((folder / "geometry.json").read_text())
    for k in (
        "mesh_version_id",
        "source_glb_sha256",
        "world_to_work",
        "uv_sha256",
        "views",
        "atlas_size",
    ):
        check(stored[k] == manifest[k], f"Projection package mismatch: {k}")
    check(
        accepted and set(accepted) <= set(ORDER),
        "Accept at least one valid camera before projecting",
    )
    prepared = (folder / "prepared.glb").read_bytes()
    check(
        sha(prepared) == manifest["prepared_glb_sha256"],
        "Prepared mesh fingerprint changed",
    )
    mesh = PaintGlb(prepared)
    tri, uv = mesh.arrays()
    check(
        f32_id(uv) == stored["uv_sha256"] and f32_id(tri) == stored["geometry_sha256"],
        "Prepared geometry or UV0 changed",
    )
    tri, normals, _ = work_geometry(tri)
    normals *= np.concatenate([np.full(len(f), sign) for _, _, f, sign in mesh.parts])[
        :, None
    ]
    size = stored["atlas_size"]
    y, x, tid, bary = uv_samples(uv, size)
    check(len(tid) > 0, "No UV texels fall inside the atlas")
    points = np.einsum("ni,nij->nj", bary, tri[tid])
    best = np.full(len(tid), -1.0)
    owner = np.full(len(tid), -1, dtype=np.int8)
    color = np.full((len(tid), 3), 155, dtype=np.uint8)
    low, high = np.full_like(color, 255), np.zeros_like(color)
    images = {k: np.asarray(im.convert("RGB")) for k, im in accepted.items()}
    for rec in stored["views"]:
        if rec["id"] in accepted:
            check(
                accepted[rec["id"]].size == (rec["width"], rec["height"]),
                f"{rec['id']}: styled frame dimensions changed",
            )
            for name in ("guide.png", "mask.png", "depth.npy", "triangles.npy"):
                check(
                    file_hash(folder / rec["id"] / name) == rec["hashes"][name],
                    f"{rec['id']}: camera {name} has changed",
                )
    masks = {k: np.asarray(Image.open(folder / k / "mask.png")) > 0 for k in images}
    if check_painted_foreground:
        masks = {k: mask & styled_foreground(accepted[k]) for k, mask in masks.items()}
    pigments = paint_materials.Pigments(list(images.values()), list(masks.values()))
    reliefs = paint_materials.find_reliefs(
        folder, stored["views"], images, masks, tri, normals, pigments
    )
    exemplar = paint_exemplar.match_reference(concept, images, masks, pigments)
    paint_materials.reference_facet_tints(folder, exemplar, reliefs, normals, pigments)
    recovered, view_matches = paint_exemplar.recover_view_accents(
        folder,
        stored["views"],
        camera_references or {},
        images,
        masks,
        tri,
        normals,
        pigments,
        reliefs,
    )
    reliefs.extend(recovered)
    registered = paint_materials.register_images(
        folder, stored["views"], images, masks, reliefs, pigments
    )
    reference_pixels = paint_exemplar.reference_finish(
        exemplar, registered, masks, pigments
    )
    edges = paint_materials._mesh_edges(tri)
    a, b = np.concatenate(edges), np.concatenate(edges[::-1])
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    degree = np.bincount(a, minlength=len(tri))
    slots = np.arange(len(a)) - np.repeat(np.cumsum(degree) - degree, degree)
    neighbours = np.full((len(tri), 3), -2, dtype=np.int32)
    manifold = slots < 3
    neighbours[a[manifold], slots[manifold]] = b[manifold]
    observations = []
    for i, rec in enumerate(stored["views"]):
        role = rec["id"]
        if role not in accepted:
            continue
        painted = (
            styled_foreground(accepted[role], for_sampling=True)
            if check_painted_foreground
            else None
        )
        valid, dot, sample, idx = camera_samples(
            folder, rec, accepted[role], points, tid, normals, tri, painted, neighbours
        )
        low[valid] = np.minimum(low[valid], sample[valid])
        high[valid] = np.maximum(high[valid], sample[valid])
        win = valid & (dot > best + 1e-7)
        best[win], owner[win], color[win] = dot[win], i, sample[win]
        base = paint_materials.low_frequency(registered[role], masks[role], pigments)
        observations.append(
            paint_materials.Observation(
                role,
                i,
                np.where(valid, dot, 0).astype("f4"),
                registered[role].reshape(-1, 3)[idx],
                base.reshape(-1, 3)[idx],
            )
        )
    projected = owner >= 0
    conflict = projected & ((high.astype(int) - low).max(1) > 64)
    color, appearance_report = paint_materials.harmonize(observations, pigments, owner)
    appearance_report["approved_view_matches"] = view_matches
    inferred = np.zeros(len(tid), dtype=bool)
    for r in reliefs:
        patch = r.faces[tid]
        color[patch] = r.face_colors[tid[patch]]
        inferred |= patch
    wrapped, bands = paint_exemplar.wrap_materials(
        folder,
        tri,
        normals,
        points,
        tid,
        color,
        owner,
        stored["views"],
        registered,
        masks,
        pigments,
        exemplar,
        inferred,
    )
    inferred |= wrapped
    grain_texels = paint_exemplar.share_fine_grain(
        exemplar,
        stored["views"],
        masks,
        pigments,
        observations,
        points,
        normals,
        tid,
        color,
        owner,
        inferred,
    )
    appearance_report.update(
        round_material_bands=bands,
        reference_detail_pixels=reference_pixels,
        shared_grain_texels=grain_texels,
    )
    if exemplar is not None:
        appearance_report["reference_match"] = {
            "view": exemplar.role,
            "silhouette_iou": exemplar.score,
            "material_agreement": exemplar.color_agreement,
        }
    atlas = np.full((size, size, 3), 155, dtype=np.uint8)
    atlas[y, x] = color
    islands = np.zeros((size, size), dtype=np.int32)
    face_islands = uv_islands(tri, uv)
    islands[y, x] = face_islands[tid]
    antialias_reliefs(atlas, islands, face_islands, uv, y, x, tid, reliefs)
    valid = np.zeros((size, size), dtype=bool)
    valid[y, x] = projected
    donors = valid.copy()
    donors[y[inferred], x[inferred]] = True
    fill_islands(atlas, islands, donors, max(3, size // 128))
    coverage = np.zeros_like(atlas)
    coverage[y, x] = [150, 150, 150]
    coverage[valid] = [44, 178, 112]
    coverage[y[conflict], x[conflict]] = [244, 64, 80]
    Image.fromarray(atlas).save(folder / "base_color.png")
    Image.fromarray(coverage).save(folder / "coverage.png")
    png = (folder / "base_color.png").read_bytes()
    glb = mesh.texture(png)
    exported, export_uv = PaintGlb(glb).arrays()
    check(
        f32_id(exported) == stored["geometry_sha256"]
        and f32_id(export_uv) == stored["uv_sha256"],
        "Textured GLB changed triangle geometry or UV0",
    )
    (folder / "textured.glb").write_bytes(glb)
    # Preview coverage on the very same surface.
    buffer = io.BytesIO()
    Image.fromarray(coverage).save(buffer, format="PNG")
    (folder / "coverage.glb").write_bytes(PaintGlb(prepared).texture(buffer.getvalue()))
    report = {
        "occupied_texels": len(tid),
        "projected_texels": int(projected.sum()),
        "conflict_texels": int(conflict.sum()),
        "projected_fraction": float(projected.mean()),
        "conflict_fraction": float(conflict.sum() / max(1, projected.sum())),
        "filled_texels": int((~projected).sum()),
        "view_contributions": {
            v["id"]: int((owner == i).sum()) for i, v in enumerate(stored["views"])
        },
        "accepted_views": [k for k in ORDER if k in accepted],
        "source_glb_sha256": stored["source_glb_sha256"],
        "mesh_version_id": stored["mesh_version_id"],
        "geometry_sha256": stored["geometry_sha256"],
        "uv_sha256": stored["uv_sha256"],
        "base_color_sha256": sha(png),
        "textured_glb_sha256": sha(glb),
        "geometry_preserved": True,
        "image_only_repaint": bool(
            mesh.replaced_base_color and stored["uv_preparation"] == "existing"
        ),
        "appearance_revision": "camera-references-v3",
        "registered_reliefs": [r.info for r in reliefs],
        "appearance": appearance_report,
        "projection_seconds": time.perf_counter() - start,
    }
    json_file(folder / "report.json", report)
    return report
