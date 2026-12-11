"""Pigment observations in calibrated mesh cameras, independent of atlas UV seams."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.color import rgb2lab
from skimage.morphology import convex_hull_image


def _bin(rgb):
    a = np.asarray(rgb, dtype=np.uint16) >> 3
    return (a[..., 0] << 10) | (a[..., 1] << 5) | a[..., 2]


class Pigments:
    """Quantize secondarily by luminance so shading on one material stays together."""

    def __init__(self, images, masks):
        counts = np.zeros(32768)
        for rgb, mask in zip(images, masks):
            counts += np.bincount(_bin(rgb[mask]), minlength=len(counts))
        idx = np.arange(len(counts))
        table = np.stack((idx >> 10, (idx >> 5) & 31, idx & 31), axis=-1)
        lab = rgb2lab((table * 8 + 4).astype(np.uint8)[None])[0].astype(np.float32)
        lab[:, 0] *= 0.33
        used = counts > 0
        samples, weight = lab[used], counts[used]
        if not len(samples):
            raise ValueError(
                "No visible painted foreground in the accepted camera frames"
            )
        centers = [samples[weight.argmax()]]
        distance = np.full(len(samples), np.inf)
        for _ in range(13):
            distance = np.minimum(
                distance, np.sum((samples - centers[-1]) ** 2, axis=1)
            )
            choice = np.argmax(
                distance * np.minimum(weight, np.quantile(weight, 0.9)) ** 0.35
            )
            if distance[choice] < 13**2:
                break
            centers.append(samples[choice])
        centers = np.asarray(centers)
        for _ in range(6):
            nearest = np.argmin(((samples[:, None] - centers) ** 2).sum(2), axis=1)
            centers = np.array(
                [
                    np.average(
                        samples[nearest == i], axis=0, weights=weight[nearest == i]
                    )
                    for i in np.unique(nearest)
                ]
            )
        self.centers = centers
        self.lookup = np.argmin(((lab[:, None] - centers) ** 2).sum(2), axis=1).astype(
            np.uint8
        )
        self.lab = lab

    def labels(self, rgb):
        return self.lookup[_bin(rgb)]


@dataclass
class Relief:
    camera: str
    faces: np.ndarray
    color: np.ndarray
    observed_mask: np.ndarray
    bounds: tuple
    geometry_mask: np.ndarray
    info: dict
    face_colors: np.ndarray


def _mesh_edges(tri):
    _, indices = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    faces = indices.reshape(-1, 3)
    edges = np.sort(
        np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1
    )
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    same = np.all(edges[order[:-1]] == edges[order[1:]], axis=1)
    a, b = order[:-1][same] % len(tri), order[1:][same] % len(tri)
    return a, b


def _pigment_regions(rgb, foreground, pigments):
    labels = ndimage.median_filter(pigments.labels(rgb), size=3)
    foreground_area = int(foreground.sum())
    # Nearby pigment classes can describe different facets of the same small insert.
    seen = []
    for i, center in enumerate(pigments.centers):
        close = np.linalg.norm(pigments.centers - center, axis=1) < 17
        chroma = np.linalg.norm(pigments.centers[:, 1:], axis=1)
        if chroma[i] > 32:
            cosine = (pigments.centers[:, 1:] @ center[1:]) / np.maximum(
                chroma * chroma[i], 1
            )
            close |= (
                (cosine > np.cos(np.deg2rad(17)))
                & (chroma > 0.64 * chroma[i])
                & (chroma < 1.56 * chroma[i])
                & (abs(pigments.centers[:, 0] - center[0]) < 12)
            )
        candidate = close[labels] & foreground
        regions, _ = ndimage.label(ndimage.binary_closing(candidate, iterations=1))
        for rid, box in enumerate(ndimage.find_objects(regions), 1):
            if box is None:
                continue
            height, width = (s.stop - s.start for s in box)
            if (
                min(height, width) < 6
                or max(height, width) > min(rgb.shape[:2]) * 0.34
                or min(height, width) < 0.28 * max(height, width)
            ):
                continue
            on = ndimage.binary_fill_holes(regions[box] == rid)
            area = int(on.sum())
            if (
                not max(30, foreground_area * 0.0006) <= area <= foreground_area * 0.15
                or area < height * width * 0.32
            ):
                continue
            hull = convex_hull_image(on)
            if area < hull.sum() < 1.38 * area:
                # Shaded facets of the same pigment can belong to a darker colour class.
                ab = pigments.lab[_bin(rgb[box])][:, :, 1:]
                chroma_ref = np.linalg.norm(center[1:])
                chroma_px = np.linalg.norm(ab, axis=2)
                hue = (ab @ center[1:]) / np.maximum(chroma_px * chroma_ref, 1)
                if chroma_ref > 20:
                    on |= (
                        hull
                        & (hue > 0.84)
                        & (chroma_px > 0.42 * chroma_ref)
                        & foreground[box]
                    )
                    area = int(on.sum())
            if np.mean(labels[box][on] == i) < 0.19:
                continue
            cy, cx = ndimage.center_of_mass(on)
            centroid = np.array([cx + box[1].start, cy + box[0].start])
            if any(
                np.linalg.norm(centroid - c) < 0.12 * min(width, height)
                and 0.65 < n / area < 1.5
                for c, n in seen
            ):
                continue
            seen.append((centroid, area))
            yield box, on, centroid


def _support_plane(x, y, z, ring, pixel):
    yy, xx = np.where(ring)
    if len(xx) < 64:
        return None
    stride = max(1, len(xx) // 1100)
    xx, yy = xx[::stride], yy[::stride]
    samples = np.column_stack((x[yy, xx], y[yy, xx], np.ones(len(xx))))
    values = z[yy, xx]
    # Pick a local tangent plane from geometrically non-collinear triples, then refit to
    # its inliers. A handle or silhouette behind the mount must not move this plane.
    rng = np.random.default_rng(173)
    choices = rng.integers(len(xx), size=(64, 3))
    mats = samples[choices]
    good = abs(np.linalg.det(mats)) > 8
    if not good.any():
        return None
    planes = np.linalg.solve(mats[good], values[choices[good]][..., None])[:, :, 0]
    planes = planes[np.linalg.norm(planes[:, :2], axis=1) < pixel * 0.9]
    if not len(planes):
        return None
    error = np.abs(samples @ planes.T - values[:, None])
    plane = planes[np.argmax(np.maximum(0, 1 - error / (2.4 * pixel)).sum(0))]
    for _ in range(3):
        err = abs(samples @ plane - values)
        inliers = err < 2.2 * pixel
        if inliers.mean() < 0.52:
            return None
        plane = np.linalg.lstsq(samples[inliers], values[inliers], rcond=None)[0]
    return plane, float(np.median(abs(samples[inliers] @ plane - values[inliers])))


def _shape_agreement(image, target):
    a, b = (
        ndimage.find_objects(image.astype("u1"))[0],
        ndimage.find_objects(target.astype("u1"))[0],
    )

    def square(mask, box):
        crop = mask[box]
        y = np.rint(np.linspace(0, crop.shape[0] - 1, 32)).astype(int)
        x = np.rint(np.linspace(0, crop.shape[1] - 1, 32)).astype(int)
        return crop[np.ix_(y, x)]

    d, e = square(image, a), square(target, b)
    return np.count_nonzero(d & e) / np.count_nonzero(d | e)


def _facet_colors(rgb, pixels, footprint, hits, normals, faces, pigment):
    """Re-estimate the approved tints in the normal directions of the *actual* facets."""
    target_y, target_x = np.where(footprint)
    src_y, src_x = np.where(pixels)
    nearest = ndimage.distance_transform_edt(
        ~pixels, return_distances=False, return_indices=True
    )

    def contour_coords(axis, source):
        return np.rint(
            np.interp(axis, [axis.min(), axis.max()], [source.min(), source.max()])
        ).astype(int)

    sy, sx = contour_coords(target_y, src_y), contour_coords(target_x, src_x)
    sy, sx = nearest[0, sy, sx], nearest[1, sy, sx]
    samples = rgb[sy, sx].astype(float)
    directions = normals[hits[footprint]]
    coords = np.column_stack(
        (
            (target_x - target_x.mean()) / max(1, np.ptp(target_x)),
            (target_y - target_y.mean()) / max(1, np.ptp(target_y)),
        )
    )
    ids = hits[footprint]
    colors = np.empty((len(faces), 3), np.uint8)
    colors[:] = np.rint(pigment)
    for tid in np.flatnonzero(faces):
        alignment = directions @ normals[tid]
        # A robust, compact neighbourhood prevents an edit's artificial highlight or
        # drop shadow from straddling a crease. Sub-pixel sidewalls inherit like normals.
        score = (1 - alignment) * 3
        if (ids == tid).any():
            centroid = coords[ids == tid].mean(0)
            score += 0.82 * np.sum((coords - centroid) ** 2, axis=1)
        neighbors = score <= np.quantile(score, 0.07)
        tone = np.median(samples[neighbors], axis=0)
        colors[tid] = np.rint(0.90 * tone + 0.10 * pigment).clip(0, 255)
    return colors


def _trim_host_rim(faces, tri, normals, edges, support_normal, lift, peak, pixel):
    """Follow a curved mount into the low rim until the surface forms a crease."""
    i, j = edges
    src, dst = np.r_[i, j], np.r_[j, i]
    low = (lift.max(1) < max(0.48 * peak, 3 * pixel)) & (
        (normals @ support_normal > 0.88) | (lift.max(1) < 0.13 * peak)
    )
    host = (~faces) & (normals @ support_normal > 0.79)
    smooth = np.einsum("ij,ij->i", normals[src], normals[dst]) > np.cos(np.deg2rad(16))
    distance = np.abs(
        np.einsum("ikj,ij->ik", tri[dst] - tri[src, 0, None, :], normals[src])
    ).max(1)
    connected = smooth & (distance < max(0.8 * pixel, 0.045 * peak)) & low[dst]
    for _ in range(12):
        reached = dst[connected & host[src] & faces[dst]]
        if not len(reached):
            break
        faces[reached] = False
        host[reached] = True
    return faces


def _include_convex_bevel(
    faces, footprint, ids, edges, normals, matrix, normal_dot, lift, peak
):
    """Include a shallow bevel only on the immediate, outward-facing rim of a convex insert."""
    hull = convex_hull_image(footprint)
    if footprint.sum() < 0.94 * hull.sum():
        return
    a, b = edges
    border = np.zeros(len(faces), bool)
    border[a[faces[b]]] = True
    border[b[faces[a]]] = True
    border &= (
        (~faces)
        & (normal_dot > 0.5)
        & (normal_dot < 0.98)
        & (lift.min(1) > -0.1 * peak)
        & (lift.max(1) > 0)
    )
    y, x = np.where((ids >= 0) & border[ids])
    if not len(x):
        return
    indices = ids[y, x]
    cy, cx = ndimage.center_of_mass(footprint)
    radial = np.column_stack((x - cx, y - cy))
    direction = normals[indices] @ matrix[:2, :3].T
    alignment = (direction * radial).sum(1) / np.maximum(
        np.linalg.norm(direction, axis=1) * np.linalg.norm(radial, axis=1), 1e-8
    )
    margin = np.ceil(0.035 * np.sqrt(footprint.sum()))
    near = ndimage.distance_transform_edt(~hull)[y, x] <= margin
    count = np.bincount(indices, minlength=len(faces))
    supported = np.bincount(indices[near & (alignment > 0.9)], minlength=len(faces))
    faces |= supported > 0.5 * count


def _match_relief(
    box,
    mark,
    centroid,
    rgb,
    depth,
    hit,
    normal_dot,
    screen,
    matrix,
    tri,
    normals,
    edges,
):
    sy, sx = box
    h, w = mark.shape
    pad = round(0.85 * max(w, h))
    y0, x0 = max(0, sy.start - pad), max(0, sx.start - pad)
    sl = np.s_[
        y0 : min(depth.shape[0], sy.stop + pad), x0 : min(depth.shape[1], sx.stop + pad)
    ]
    z, ids = depth[sl], hit[sl]
    yy, xx = np.indices(z.shape)
    xx = xx + x0 - centroid[0]
    yy = yy + y0 - centroid[1]
    color_mask = np.zeros(z.shape, bool)
    color_mask[sy.start - y0 : sy.stop - y0, sx.start - x0 : sx.stop - x0] = mark
    d = ndimage.distance_transform_edt(~color_mask)
    pixel = 1.0 / np.linalg.norm(matrix[0, :3])
    ring = (
        (d > max(3, 0.13 * min(w, h)))
        & (d < pad)
        & (ids >= 0)
        & (normal_dot[np.maximum(ids, 0)] > 0.81)
    )
    fit = _support_plane(xx, yy, z, ring, pixel)
    if fit is None:
        return
    plane, noise = fit
    support = xx * plane[0] + yy * plane[1] + plane[2]
    height = support - z
    near = (d < max(4, 0.46 * min(w, h))) & (ids >= 0)
    peak = np.quantile(height[near], 0.97)
    if peak < max(4 * pixel, 9 * noise):
        return
    core = near & (height > max(2.2 * pixel, 4 * noise, 0.28 * peak))
    blobs, _ = ndimage.label(core)
    ids_on, counts = np.unique(blobs[color_mask & core], return_counts=True)
    if not len(counts):
        return
    core = blobs == ids_on[counts.argmax()]
    area = core.sum()
    overlap = (core & color_mask).sum() / (core | color_mask).sum()
    cy, cx = ndimage.center_of_mass(core)
    offset = np.linalg.norm([cx + x0 - centroid[0], cy + y0 - centroid[1]])
    if (
        not 0.40 < area / mark.sum() < 2.65
        or overlap < 0.25
        or offset > 0.5 * min(w, h)
        or _shape_agreement(color_mask, core) < 0.48
    ):
        return
    support_normal = plane[0] * matrix[0, :3] + plane[1] * matrix[1, :3] - matrix[2, :3]
    support_normal /= np.linalg.norm(support_normal)
    # Grow on the actual mesh to the raised part's foot. This includes steep side faces
    # that another camera would otherwise paint with the surrounding material.
    ax, ay, az = (screen[:, :, k] for k in range(3))
    lift = plane[0] * (ax - centroid[0]) + plane[1] * (ay - centroid[1]) + plane[2] - az
    by, bx = np.where(core)
    rim = max(3, 0.22 * min(w, h))
    local = (
        (ax.min(1) >= x0 + bx.min() - rim)
        & (ax.max(1) <= x0 + bx.max() + rim)
        & (ay.min(1) >= y0 + by.min() - rim)
        & (ay.max(1) <= y0 + by.max() + rim)
    )
    epsilon = max(1.7 * pixel, 2.5 * noise)
    eligible = (
        local
        & (lift.min(1) > -2.5 * epsilon)
        & (lift.max(1) > 0.65 * epsilon)
        & (
            ((normals @ support_normal < 0.965) & (lift.mean(1) > 0.40 * epsilon))
            | (lift.min(1) > max(2.3 * epsilon, peak * 0.42))
        )
    )
    if not eligible.any():
        return
    a, b = edges
    adjacent = eligible[a] & eligible[b]
    graph = coo_matrix(
        (np.ones(adjacent.sum()), (a[adjacent], b[adjacent])),
        shape=(len(screen), len(screen)),
    )
    groups = connected_components(graph, directed=False)[1]
    seed = ids[core]
    seed = seed[eligible[seed]]
    if not len(seed):
        return
    keys, counts = np.unique(groups[seed], return_counts=True)
    faces = eligible & (groups == keys[counts.argmax()])
    faces = _trim_host_rim(
        faces, tri, normals, edges, support_normal, lift, peak, pixel
    )
    footprint = (ids >= 0) & faces[np.maximum(ids, 0)]
    # A thin sliver of the mounting bevel can share the raised surface's slope.
    # Only trim low, peripheral triangles with no substantial interior footprint.
    radius = max(2, round(0.08 * min(w, h)))
    inner = ndimage.distance_transform_edt(footprint) > radius
    if inner.any():
        supported = ndimage.distance_transform_edt(~inner) <= radius
        pixels = np.bincount(ids[footprint], minlength=len(faces))
        keep = np.bincount(ids[footprint & supported], minlength=len(faces))
        spurs = (pixels >= 4) & (keep < 0.35 * pixels) & (lift.max(1) < 0.25 * peak)
        faces[spurs] = False
        footprint = (ids >= 0) & faces[np.maximum(ids, 0)]
    if (
        footprint.sum() < 0.72 * area
        or footprint.sum() > 2.1 * area
        or _shape_agreement(color_mask, footprint) < 0.56
    ):
        return
    _include_convex_bevel(
        faces, footprint, ids, edges, normals, matrix, normal_dot, lift, peak
    )
    footprint = (ids >= 0) & faces[ids]
    rim_pixels = (
        ndimage.binary_dilation(
            footprint | color_mask, iterations=max(3, round(0.1 * min(w, h)))
        )
        & ~(footprint | color_mask)
        & (ids >= 0)
        & (normal_dot[np.maximum(ids, 0)] > 0.66)
    )
    if rim_pixels.sum() < 16:
        return
    clean = ndimage.binary_erosion(
        color_mask, iterations=max(1, round(min(w, h) * 0.04))
    )
    pigment = np.median(rgb[sl][clean if clean.any() else color_mask], axis=0)
    host = np.median(rgb[sl][rim_pixels], axis=0)
    if np.linalg.norm(pigment - host) < 48:
        return
    gy, gx = ndimage.center_of_mass(footprint)
    return (
        faces,
        pigment,
        color_mask,
        footprint,
        sl,
        dict(
            source_center_px=centroid.tolist(),
            surface_center_px=[float(gx + x0), float(gy + y0)],
            source_offset_px=float(
                np.linalg.norm([gx + x0 - centroid[0], gy + y0 - centroid[1]])
            ),
            source_mask_iou=float(
                (color_mask & footprint).sum() / (color_mask | footprint).sum()
            ),
            surface_pixels=int(footprint.sum()),
            triangles=int(faces.sum()),
            surface_height=float(peak),
            pigment_rgb=pigment.tolist(),
        ),
    )


def find_reliefs(folder, views, images, masks, tri, normals, pigments, *, existing=()):
    edges = _mesh_edges(tri)
    found = []
    for rec in views:
        name = rec["id"]
        if name not in images:
            continue
        rgb = images[name]
        mask = masks[name]
        matrix = np.asarray(rec["image_from_work"])
        screen = tri @ matrix[:, :3].T + matrix[:, 3]
        dot = normals @ np.asarray(rec["camera_dir_work"])
        hit = np.load(folder / name / "triangles.npy", allow_pickle=False)
        depth = np.load(folder / name / "depth.npy", allow_pickle=False)
        for box, mark, centroid in _pigment_regions(rgb, mask, pigments):
            match = _match_relief(
                box,
                mark,
                centroid,
                rgb,
                depth,
                hit,
                dot,
                screen,
                matrix,
                tri,
                normals,
                edges,
            )
            if match is None:
                continue
            faces, color, paint, footprint, sl, info = match
            if any(
                np.count_nonzero(faces & old.faces)
                > 0.25 * min(faces.sum(), old.faces.sum())
                for old in (*existing, *found)
            ):
                continue
            info["view"] = name
            tones = _facet_colors(
                rgb[sl], paint, footprint, hit[sl], normals, faces, color
            )
            found.append(Relief(name, faces, color, paint, sl, footprint, info, tones))
    return found


def reference_facet_tints(folder, reference, reliefs, normals, pigments):
    """Use a matching concept accent as a palette on the calibrated raised surface."""
    if reference is None:
        return
    hits = np.load(folder / reference.role / "triangles.npy", allow_pickle=False)
    for r in reliefs:
        if r.camera != reference.role:
            continue
        rgb = reference.rgb[r.bounds]
        lab = pigments.lab[_bin(rgb)]
        pigment = pigments.lab[_bin(r.color.astype("u1"))]
        similar = np.linalg.norm(lab - pigment, axis=2) < 21
        chroma = np.linalg.norm(pigment[1:])
        if chroma > 24:
            magnitude = np.linalg.norm(lab[:, :, 1:], axis=2)
            hue = (lab[:, :, 1:] @ pigment[1:]) / np.maximum(magnitude * chroma, 1)
            similar |= (hue > 0.88) & (magnitude > 0.22 * chroma)
        regions, _ = ndimage.label(similar & reference.mask[r.bounds])
        indices, counts = np.unique(
            regions[r.geometry_mask & (regions > 0)], return_counts=True
        )
        if not len(indices):
            continue
        mark = regions == indices[counts.argmax()]
        overlap = (mark & r.geometry_mask).sum() / (mark | r.geometry_mask).sum()
        if overlap < 0.30 or _shape_agreement(mark, r.geometry_mask) < 0.55:
            continue
        median = np.median(rgb[mark], axis=0)
        tones = _facet_colors(
            rgb, mark, r.geometry_mask, hits[r.bounds], normals, r.faces, median
        )
        # Keep a share of the accepted paint; compress baked lighting around the
        # material's midtone since the game renderer also lights the geometric facets.
        r.face_colors = (
            np.rint(0.68 * tones + 0.17 * r.face_colors + 0.15 * median)
            .clip(0, 255)
            .astype("u1")
        )
        r.info["reference_pigment_rgb"] = median.tolist()


def register_images(folder, views, images, masks, reliefs, pigments):
    """Keep accepted frames immutable. Remove their displaced pigment before surface fusion."""
    corrected = {role: image.copy() for role, image in images.items()}
    for rec in views:
        role = rec["id"]
        if role not in images or not reliefs:
            continue
        rgb = corrected[role]
        hit = np.load(folder / role / "triangles.npy", allow_pickle=False)
        for r in reliefs:
            on = (hit >= 0) & r.faces[np.maximum(hit, 0)]
            if not np.any(on):
                continue
            bounds = ndimage.find_objects(on.astype("u1"))[0]
            scale = min(s.stop - s.start for s in bounds)
            if r.camera == role and r.info.get("source") != "approved_view":
                # The edit's cast edge can lie outside both the raised part and the painted fill.
                old = np.zeros(hit.shape, bool)
                old[r.bounds] = r.observed_mask
            else:
                if scale < 3:
                    old = np.zeros_like(on)
                else:
                    dist = ndimage.distance_transform_edt(~on)
                    lab = pigments.lab[_bin(rgb)]
                    accent = pigments.lab[_bin(r.color.astype("u1"))]
                    old = (dist <= min(22, max(4, scale * 0.33))) & (
                        np.linalg.norm(lab - accent, axis=2) < 18
                    )
            halo = max(1, round(scale * 0.07))
            clean = ndimage.binary_dilation(old, iterations=halo) & ~on & masks[role]
            if clean.any():
                donors = masks[role] & ~ndimage.binary_dilation(
                    old | on, iterations=halo
                )
                if donors.any():
                    nearest = ndimage.distance_transform_edt(
                        ~donors, return_distances=False, return_indices=True
                    )
                    rgb[clean] = rgb[nearest[0][clean], nearest[1][clean]]
            rgb[on] = r.face_colors[hit[on]]
    return corrected


def low_frequency(rgb, mask, pigments):
    """A low-pass estimate per pigment, excluding the background and other materials."""
    labels = pigments.labels(rgb)
    result = rgb.copy()
    sigma = max(1.6, min(rgb.shape[:2]) * 0.009)
    for label in np.unique(labels[mask]):
        write = mask & (labels == label)
        support = (
            np.linalg.norm(pigments.centers - pigments.centers[label], axis=1) < 12
        )
        use = mask & support[labels]
        whole = ndimage.find_objects(use.astype("u1"))[0]
        sl = tuple(
            slice(max(0, s.start - round(4 * sigma)), min(n, s.stop + round(4 * sigma)))
            for s, n in zip(whole, mask.shape)
        )
        weight = use[sl].astype(np.float32)
        denom = ndimage.gaussian_filter(weight, sigma)
        filt = ndimage.gaussian_filter(rgb[sl] * weight[:, :, None], (sigma, sigma, 0))
        result[sl][write[sl]] = np.rint(
            filt[write[sl]] / np.maximum(denom[write[sl], None], 1e-8)
        ).clip(0, 255)
    return result


@dataclass
class Observation:
    role: str
    index: int
    weight: np.ndarray
    rgb: np.ndarray
    base: np.ndarray


def _level_offsets(observations, pigments):
    # Measure per-material exposure/cast differences on the same *visible world points*.
    # Give a well-observed front material a stable reference. One-sided marks have no
    # corroborating overlaps and receive no estimated offset.
    n = len(observations)
    k = len(pigments.centers)
    stride = max(1, len(observations[0].weight) // 55000)
    colors = np.stack([o.base[::stride] for o in observations]).astype(np.float32)
    lab = pigments.lab[_bin(colors.astype("u1"))]
    weights = np.stack([o.weight[::stride] for o in observations])
    offsets = np.zeros((n, k, 3), np.float32)
    for label, center in enumerate(pigments.centers):
        distance = np.linalg.norm(lab - center, axis=2)
        good = (distance < 21) & (weights > 0.14)
        equations = []
        targets = []
        for i in range(n):
            for j in range(i):
                shared = (
                    good[i] & good[j] & (np.linalg.norm(lab[i] - lab[j], axis=1) < 22)
                )
                if shared.sum() < 24:
                    continue
                delta = colors[j, shared] - colors[i, shared]
                median = np.median(delta, axis=0)
                spread = np.median(np.linalg.norm(delta - median, axis=1))
                if spread > 36:
                    continue
                strength = np.sqrt(min(800, shared.sum())) / (1 + spread / 24)
                row = np.zeros(n)
                row[i] = strength
                row[j] = -strength
                equations.append(row)
                targets.append(strength * median)
        if not equations:
            continue
        anchor = int(np.argmax(good.sum(1)))
        if observations[0].role == "front" and good[0].sum() >= max(
            28, 0.45 * good[anchor].sum()
        ):
            anchor = 0
        pin = np.ones(n) * 2.5
        pin[anchor] = 65
        A = np.vstack([equations, np.diag(pin)])
        Y = np.vstack([targets, np.zeros((n, 3))])
        offsets[:, label] = np.linalg.lstsq(A, Y, rcond=None)[0].clip(-52, 52)
    # Continuous offsets avoid introducing contours at the palette-cell boundaries.
    distances = ((pigments.lab[:, None] - pigments.centers) ** 2).sum(2)
    soft = np.exp(-(distances - distances.min(1, keepdims=True)) / (2 * 7**2))
    soft /= soft.sum(1, keepdims=True)
    return np.einsum("uk,nkc->nuc", soft, offsets).astype(np.float32), offsets


def harmonize(observations, pigments, owner):
    lookup, offsets = _level_offsets(observations, pigments)
    out = np.full((len(owner), 3), 155, np.uint8)
    mix_count = 0
    for start in range(0, len(owner), 65536):
        s = slice(start, start + 65536)
        raw = np.stack([o.rgb[s] for o in observations]).astype(np.float32)
        base = np.stack([o.base[s] for o in observations]).astype(np.float32)
        ref = np.zeros(len(owner[s]), dtype=int)
        for j, o in enumerate(observations):
            ref[owner[s] == o.index] = j
        cols = np.arange(len(ref))
        bins = _bin(base.astype("u1"))
        matched = base + lookup[np.arange(len(observations))[:, None], bins]
        lab = pigments.lab[_bin(matched.clip(0, 255).astype("u1"))]
        near = np.linalg.norm(lab - lab[ref, cols], axis=2)
        w = np.stack([o.weight[s] for o in observations])
        # Smooth only the low-frequency tone of agreeing material. Artwork and its
        # high-frequency detail follow the single most direct accepted camera.
        blend = np.maximum(w, 0) ** 3 * np.clip((24 - near) / 10, 0, 1)
        total = blend.sum(0)
        observed = total > 1e-8
        mix_count += int(((blend > 1e-6).sum(0) > 1).sum())
        level = (matched * blend[:, :, None]).sum(0) / np.maximum(total[:, None], 1e-8)
        color = level + raw[ref, cols] - base[ref, cols]
        out[s][observed] = np.rint(color[observed]).clip(0, 255).astype("u1")
    return out, {
        "overlap_tone_texels": mix_count,
        "max_view_rgb_offset": float(np.abs(offsets).max()),
    }
