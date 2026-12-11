"""Use verified material swatches on the measured surface of a static game prop."""

from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .paint_materials import Pigments, _bin, find_reliefs, low_frequency


def _subject(image):
    rgba = np.asarray(image.convert("RGBA"))
    if rgba[:, :, 3].min() < 64:
        return rgba[:, :, 3] > 150
    rgb = rgba[:, :, :3].astype(float)
    border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    bg = np.median(border, axis=0)
    noise = np.percentile(np.max(abs(border - bg), axis=1), 85)
    if noise > 43:
        return None
    delta = np.max(abs(rgb - bg), axis=2)
    mask = delta > max(31, noise + 12)
    if np.ptp(bg) < 26 and bg.mean() > 145:
        mask &= (np.ptp(rgb, axis=2) > 17) | (delta > 68)
    mask = ndimage.binary_closing(mask, iterations=2)
    labels, _ = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())[1:]
    if not len(sizes) or sizes.max() < 0.65 * sizes.sum():
        return None
    return labels == (1 + sizes.argmax())


def _bounds(mask):
    y, x = np.where(mask)
    if not len(x):
        return None
    return int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)


@dataclass
class MaterialReference:
    role: str
    rgb: np.ndarray
    mask: np.ndarray
    score: float
    color_agreement: float


def match_reference(concept, images, masks, pigments):
    """A silhouette and material-layout agreement is required even for sampling fine detail."""
    if concept is None:
        return None
    source = _subject(concept)
    if source is None or not source.any():
        return None
    box = _bounds(source)
    art = concept.convert("RGB").crop(box)
    matte = Image.fromarray(np.uint8(source) * 255).crop(box)
    best = None
    for role, mask in masks.items():
        bounds = _bounds(mask)
        if bounds is None:
            continue
        x, y, u, v = bounds
        w, h = u - x, v - y
        ratio = (w / h) / (art.width / art.height)
        if min(ratio, 1 / ratio) < 0.83:
            continue
        aligned = np.zeros(mask.shape, bool)
        aligned[y:v, x:u] = (
            np.asarray(matte.resize((w, h), Image.Resampling.NEAREST)) > 0
        )
        iou = np.sum(mask & aligned) / max(1, np.sum(mask | aligned))
        if iou < 0.84:
            continue
        rgb = np.full(images[role].shape, 220, dtype=np.uint8)
        rgb[y:v, x:u] = np.asarray(art.resize((w, h), Image.Resampling.LANCZOS))
        sample = ndimage.binary_erosion(mask & aligned, iterations=2)
        if sample.sum() < 90:
            continue
        a = pigments.lab[_bin(rgb[sample][::5])]
        b = pigments.lab[_bin(images[role][sample][::5])]
        same = float((np.linalg.norm(a - b, axis=1) < 24).mean())
        score = iou + 0.24 * same
        if same >= 0.67 and (best is None or score > best[0]):
            best = (score, MaterialReference(role, rgb, aligned, float(iou), same))
    return best[1] if best else None


def recover_view_accents(
    folder, views, references, images, masks, tri, normals, pigments, existing
):
    """Recover missing pigments only where the approved camera and its own relief agree."""
    aligned, visible, matches = {}, {}, {}
    for role, reference in references.items():
        if role not in images:
            continue
        match = match_reference(
            reference, {role: images[role]}, {role: masks[role]}, pigments
        )
        if match is None:
            continue
        aligned[role] = match.rgb
        visible[role] = match.mask & masks[role]
        matches[role] = {
            "silhouette_iou": match.score,
            "material_agreement": match.color_agreement,
        }
    if not aligned:
        return [], matches
    # Derive a separate palette: the generated paint may have lost the accent entirely.
    palette = Pigments(list(aligned.values()), list(visible.values()))
    additional = find_reliefs(
        folder, views, aligned, visible, tri, normals, palette, existing=existing
    )
    for relief in additional:
        relief.info["source"] = "approved_view"
        _match_accent_finish(relief, existing, views, pigments)
    return additional, matches


def _match_accent_finish(relief, existing, views, pigments):
    """Unify the pigment of independently observed paired inserts, keeping local facets."""
    cameras = {v["id"]: v for v in views}
    view = cameras[relief.camera]
    center = np.asarray(relief.info["surface_center_px"])
    size = np.sqrt(relief.info["surface_pixels"])
    signature = pigments.lab[_bin(relief.color.astype("u1"))]
    if np.linalg.norm(signature[1:]) < 24:
        return
    for other in existing:
        opposite = cameras[other.camera]
        if np.dot(view["camera_dir_work"], opposite["camera_dir_work"]) > -0.99:
            continue
        # Compare screen positions in the other camera's actual right/up basis.
        src = np.asarray(view["image_from_work"])[:2]
        dst = np.asarray(opposite["image_from_work"])[:2]
        projected = (
            dst[:, :3] @ np.linalg.pinv(src[:, :3]) @ (center - src[:, 3]) + dst[:, 3]
        )
        if np.linalg.norm(projected - other.info["surface_center_px"]) > 0.45 * size:
            continue
        if not 0.5 < other.info["surface_pixels"] / relief.info["surface_pixels"] < 2:
            continue
        pigment = np.asarray(other.info.get("reference_pigment_rgb", other.color))
        if np.linalg.norm(pigments.lab[_bin(pigment.astype("u1"))] - signature) > 21:
            continue
        anchor = 0.62 * pigment + 0.38 * other.color
        faces = relief.faces
        original = relief.face_colors[faces].astype(float)
        luma = np.array([0.2126, 0.7152, 0.0722])
        ratio = np.clip((original @ luma) / max(1, relief.color @ luma), 0.70, 1.26)
        matched = ratio[:, None] * anchor
        relief.face_colors[faces] = (
            np.rint(0.78 * matched + 0.22 * original).clip(0, 255).astype("u1")
        )
        relief.info["paired_pigment_view"] = other.camera
        return


def reference_finish(reference, registered, masks, pigments):
    if reference is None:
        return 0
    role = reference.role
    target = registered[role]
    ref = reference.rgb
    delta = np.linalg.norm(pigments.lab[_bin(target)] - pigments.lab[_bin(ref)], axis=2)
    same = reference.mask & masks[role] & (delta < 22)
    if not same.any():
        return 0
    # Transfer measured pigment/texture only inside matching materials. The camera
    # remains the mesh camera and its silhouette, trims and markings remain authoritative.
    weight = np.clip(ndimage.distance_transform_edt(same) / 5, 0, 1) * np.clip(
        (24 - delta) / 12, 0, 1
    )
    low_ref = low_frequency(ref, reference.mask, pigments).astype(float)
    low_target = low_frequency(target, masks[role], pigments).astype(float)
    detail = ref.astype(float) - low_ref
    proposal = (
        low_target
        + 0.72 * np.clip(low_ref - low_target, -43, 43)
        + np.clip(detail, -28, 28)
    )
    registered[role] = (
        np.rint(target + (proposal - target) * weight[:, :, None])
        .clip(0, 255)
        .astype("u1")
    )
    return int((weight > 0.4).sum())


def share_fine_grain(
    reference,
    views,
    masks,
    pigments,
    observations,
    points,
    normals,
    tid,
    color,
    owner,
    protected,
):
    """Share only a material's small-scale luminance variation on its smooth unseen sides."""
    if reference is None:
        return 0
    view = next(v for v in views if v["id"] == reference.role)
    scale = np.linalg.norm(np.asarray(view["image_from_work"])[0, :3])
    source = pigments.lab[_bin(reference.rgb)]
    source_mask = reference.mask & masks[reference.role]
    light = reference.rgb.astype("f4") @ np.array([0.2126, 0.7152, 0.0722], dtype="f4")
    fine = ndimage.gaussian_filter(light, 0.6) - ndimage.gaussian_filter(light, 6)
    activity = ndimage.uniform_filter(np.minimum(abs(fine), 12), size=25)
    observed_detail = np.zeros(len(owner), "f4")
    for o in observations:
        seen = owner == o.index
        observed_detail[seen] = abs(o.rgb[seen].astype("i2") - o.base[seen]).max(1)
    strength = (
        1 - np.maximum(0, normals[tid] @ view["camera_dir_work"]) ** 2
    ) * np.clip((10 - observed_detail) / 7, 0, 1)
    labels = pigments.labels(color)
    count = 0
    for label, center in enumerate(pigments.centers):
        take = (labels == label) & (owner >= 0) & (~protected) & (strength > 0.05)
        if take.sum() < 100 or not source_mask.any():
            continue
        inside = source_mask & (np.linalg.norm(source - center, axis=2) < 14)
        clearance = ndimage.distance_transform_edt(inside)
        radius = min(28, int(clearance.max() / 1.6))
        if radius < 10:
            continue
        score = np.where(clearance >= 1.55 * radius, activity, -1)
        y, x = np.unravel_index(score.argmax(), score.shape)
        patch = fine[y - radius : y + radius + 1, x - radius : x + radius + 1].copy()
        if patch.shape != (2 * radius + 1, 2 * radius + 1):
            continue
        patch -= np.median(patch)
        amplitude = np.percentile(abs(patch), 85)
        if not 2.5 < amplitude < 15:
            continue
        # Transfer grain size and direction without mirroring an actual scratch into
        # a repeating design. A random phase with the swatch's spectrum is periodic.
        window = np.outer(np.hanning(patch.shape[0]), np.hanning(patch.shape[1]))
        spectrum = abs(np.fft.rfft2(window * patch))
        phase = np.fft.rfft2(
            np.random.default_rng(907 + label).normal(size=patch.shape)
        )
        grain_tile = np.fft.irfft2(
            spectrum * phase / np.maximum(abs(phase), 1e-8), s=patch.shape, axes=(0, 1)
        )
        grain_tile *= patch.std() / max(grain_tile.std(), 1e-6)
        grain_tile = np.clip(
            grain_tile, -min(16, 2 * amplitude), min(16, 2 * amplitude)
        )
        coords = points[take] * scale
        weights = abs(normals[tid[take]]) ** 4
        weights /= np.maximum(weights.sum(1, keepdims=True), 1e-8)
        grain = np.zeros(len(coords), "f4")
        for axis, (u, v) in enumerate(((1, 2), (2, 0), (0, 1))):
            grain += weights[:, axis] * ndimage.map_coordinates(
                grain_tile, [coords[:, u], coords[:, v]], order=1, mode="grid-wrap"
            )
        change = 0.68 * grain * strength[take]
        color[take] = np.rint(color[take] + change[:, None]).clip(0, 255).astype("u1")
        count += int((abs(change) >= 1).sum())
    return count


def _round_loop(p, normals, other):
    a, b = p[::2], p[1::2]
    length = np.linalg.norm(a - b, axis=1)
    if length.sum() < 1e-6:
        return None
    center = (p.max(0) + p.min(0)) / 2
    rad = np.ptp(p, axis=0) / 2
    if min(rad[other]) < 0.003 or min(rad[other]) < 0.56 * max(rad[other]):
        return None
    dirs = ((a + b) / 2 - center)[:, other] / rad[other]
    outer = dirs / rad[other]
    outer /= np.maximum(np.linalg.norm(outer, axis=1, keepdims=True), 1e-8)
    n = normals[:, other]
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    agree = np.average((outer * n).sum(1), weights=length)
    deviation = np.average(abs(np.linalg.norm(dirs, axis=1) - 1), weights=length)
    if agree < 0.80 or deviation > 0.18:
        return None
    try:
        hull = ConvexHull(p[:, other])
    except QhullError:
        return None
    if length.sum() > 1.14 * hull.area:
        return None
    angles = (np.arctan2(n[:, 1], n[:, 0]) + np.pi) / (2 * np.pi)
    mass = np.bincount(
        np.minimum((angles * 12).astype(int), 11), weights=length, minlength=12
    )
    strong = (
        (mass > 0.018 * length.sum()).sum() >= 7 and agree > 0.89 and deviation < 0.145
    )
    return center, rad, strong


def _sections(tri, normals, axis, steps=180):
    other = [i for i in range(3) if i != axis]
    za = tri[:, :, axis]
    low, high = za.min(1), za.max(1)
    lo, hi = low.min(), high.max()
    levels = lo + (np.arange(steps) + 0.5) * (hi - lo) / steps
    tracks = []
    for k, t in enumerate(levels):
        active = (low <= t) & (t < high)
        cuts = tri[active]
        if len(cuts) < 7:
            continue
        start = cuts
        end = np.roll(cuts, -1, axis=1)
        crossing = (start[:, :, axis] > t) != (end[:, :, axis] > t)
        start, end = start[crossing], end[crossing]
        p = (
            start
            + (end - start)
            * ((t - start[:, axis]) / (end[:, axis] - start[:, axis]))[:, None]
        )
        if len(p) != 2 * len(cuts):
            continue
        # A silhouette may contain another part in front of this one. Trace connected
        # cross-section loops in 3D before measuring a radius.
        _, ids = np.unique(
            np.rint(p[:, other] * 1e5).astype("i4"), axis=0, return_inverse=True
        )
        pairs = ids.reshape(-1, 2)
        graph = coo_matrix(
            (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
            shape=(ids.max() + 1,) * 2,
        )
        group = connected_components(graph, directed=False)[1][pairs[:, 0]]
        for g in np.unique(group):
            use = group == g
            if use.sum() < 7:
                continue
            sample = _round_loop(p[np.repeat(use, 2)], normals[active][use], other)
            if sample is None:
                continue
            center, rad, strong = sample
            surface_faces = np.flatnonzero(active)[use]
            choices = []
            for j, track in enumerate(tracks):
                last, old, size, _, _ = track[-1]
                if 1 <= k - last <= 3:
                    drift = np.linalg.norm((center - old)[other] / size[other])
                    growth = np.max(abs(np.log(rad[other] / size[other])))
                    if drift < 0.56 and growth < 0.42:
                        choices.append((drift + growth, j))
            if choices:
                track = tracks[min(choices)[1]]
            else:
                track = []
                tracks.append(track)
            track.append((k, center, rad, strong, surface_faces))
    for track in tracks:
        if len(track) < 7 or np.mean([s[3] for s in track]) < 0.40:
            continue
        idx = np.array([s[0] for s in track])
        indices = np.arange(len(levels))
        valid = (indices >= idx[0]) & (indices <= idx[-1])
        centers = np.column_stack(
            [np.interp(indices, idx, [s[1][k] for s in track]) for k in range(3)]
        )
        radii = np.column_stack(
            [np.interp(indices, idx, [s[2][k] for s in track]) for k in range(3)]
        )
        centers[:, axis] = levels
        # Test membership using the actual intersected surface, not an inscribed
        # cylinder. Polygonal rounded corners can lie well outside the fitted ellipse.
        membership = np.zeros(len(tri), bool)
        for sample in track:
            membership[sample[4]] = True
        yield levels, centers, radii, valid, membership


def _line(rgb, mask, rec, center, lateral, radius, n=25, depth=None, front_radius=None):
    mat = np.asarray(rec["image_from_work"])
    u = np.linspace(-0.75, 0.75, n)
    p = center + u[:, None] * radius * lateral
    xy = np.rint(p @ mat[:2, :3].T + mat[:2, 3]).astype(int)
    x, y = xy.T
    if (
        x.min() < 0
        or y.min() < 0
        or x.max() >= mask.shape[1]
        or y.max() >= mask.shape[0]
    ):
        return None
    good = mask[y, x].copy()
    if depth is not None:
        expected = (center @ mat[2, :3] + mat[2, 3]) - front_radius * np.sqrt(1 - u**2)
        good &= abs(depth[y, x] - expected) < max(
            front_radius * 0.29, 2.5 / np.linalg.norm(mat[0, :3])
        )
    return rgb[y, x][good] if good.mean() > 0.62 else None


def wrap_materials(
    folder,
    tri,
    normals,
    points,
    tid,
    color,
    owner,
    records,
    registered,
    masks,
    pigments,
    reference,
    protected,
):
    """Build a periodic material strip only on a measured, single convex round section
    whose underlying material is independently visible from at least three sides.
    This avoids joining dissimilar wood-grain phases at arbitrary camera boundaries.
    """
    inferred = np.zeros(len(tid), bool)
    runs = []
    axis = int(np.argmax(np.ptp(tri.reshape(-1, 3), axis=0)))
    axial = np.eye(3)[axis]
    cameras = [
        v
        for v in records
        if v["id"] in registered and abs(np.dot(v["camera_dir_work"], axial)) < 0.1
    ]
    pole_owners = [
        i
        for i, v in enumerate(records)
        if v["id"] in registered and abs(np.dot(v["camera_dir_work"], axial)) > 0.99
    ]
    if len(cameras) < 3:
        return inferred, runs
    depths = {
        v["id"]: np.load(folder / v["id"] / "depth.npy", allow_pickle=False)
        for v in cameras
    }
    for profile in _sections(tri, normals, axis):
        used, materials = _wrap_profile(
            profile,
            axis,
            cameras,
            depths,
            normals,
            points,
            tid,
            color,
            owner,
            registered,
            masks,
            pigments,
            reference,
            protected | inferred,
            pole_owners,
        )
        inferred |= used
        runs.extend(materials)
    return inferred, runs


def _wrap_profile(
    profile,
    axis,
    cameras,
    depths,
    normals,
    points,
    tid,
    color,
    owner,
    registered,
    masks,
    pigments,
    reference,
    protected,
    pole_owners,
):
    levels, centers, radii, geometry, track_faces = profile
    valid = geometry.copy()
    inferred = np.zeros(len(tid), bool)
    runs = []
    axial = np.eye(3)[axis]
    anchor = next(
        (v for v in cameras if reference is not None and v["id"] == reference.role),
        cameras[0],
    )
    ref_role = anchor["id"]
    front = np.asarray(anchor["camera_dir_work"], float)
    side = np.cross(axial, front)
    lr = int(np.argmax(abs(side)))
    fb = int(np.argmax(abs(front)))
    swatch = registered[ref_role]
    swatch_mask = masks[ref_role]
    from_concept = reference is not None and reference.role == ref_role
    if from_concept:
        swatch, swatch_mask = reference.rgb, reference.mask
    medians = np.zeros((len(valid), 3))
    reference_tones = np.full_like(medians, np.nan)
    votes = np.zeros(len(valid), np.uint8)
    for k in np.flatnonzero(valid):
        exemplar = _line(swatch, swatch_mask, anchor, centers[k], side, radii[k, lr])
        if exemplar is not None:
            reference_tones[k] = np.median(pigments.lab[_bin(exemplar)], axis=0)
        tones = []
        for rec in cameras:
            lateral = np.cross(axial, rec["camera_dir_work"])
            width = radii[k, np.argmax(abs(lateral))]
            view_axis = np.argmax(np.abs(rec["camera_dir_work"]))
            line = _line(
                registered[rec["id"]],
                masks[rec["id"]],
                rec,
                centers[k],
                lateral,
                width,
                depth=depths[rec["id"]],
                front_radius=radii[k, view_axis],
            )
            if line is not None:
                lab = pigments.lab[_bin(line)]
                med = np.median(lab, axis=0)
                if (np.linalg.norm(lab - med, axis=1) < 18).mean() >= 0.80:
                    tones.append(med)
        if len(tones) < 2:
            valid[k] = False
            continue
        tones = np.asarray(tones)
        together = np.linalg.norm(tones[:, None] - tones, axis=2) < 24
        supported = together[together.sum(1).argmax()]
        if supported.sum() < 2 or 2 * supported.sum() <= len(tones):
            valid[k] = False
            continue
        med = np.median(tones[supported], axis=0)
        if (
            exemplar is None
            or (np.linalg.norm(pigments.lab[_bin(exemplar)] - med, axis=1) < 24).mean()
            < 0.78
        ):
            valid[k] = False
            continue
        medians[k] = med
        votes[k] = supported.sum()
    # Split at a material transition even if the radius and silhouette are continuous.
    # Interpolate short gaps in observations only along an already verified surface.
    # When materials differ, put their boundary at the measured change in cross-section.
    step = levels[1] - levels[0]
    known = np.flatnonzero(valid)
    for left, right in zip(known, known[1:]):
        if (
            right - left <= 1
            or not geometry[left : right + 1].all()
            or (right - left) * step > 1.3 * radii[left, lr]
        ):
            continue
        if np.linalg.norm(medians[left] - medians[right]) < 17:
            medians[left + 1 : right] = (medians[left] + medians[right]) / 2
        else:
            size = np.linalg.norm(radii[left : right + 1], axis=1)
            shift = abs(np.diff(size))
            samples = reference_tones[left : right + 1]
            if np.isfinite(samples).all():
                # The registered material swatch locates the change within this *observed*
                # bracket. The measured shoulder disambiguates similar neighbouring rows.
                a = np.linalg.norm(samples - medians[left], axis=1).clip(0, 42)
                b = np.linalg.norm(samples - medians[right], axis=1).clip(0, 42)
                cost = np.cumsum(a)[:-1] + np.cumsum(b[::-1])[::-1][1:]
                boundary = (
                    left + 1 + int(np.argmin(cost - 3 * shift / max(shift.max(), 1e-8)))
                )
            else:
                boundary = (
                    left
                    + 1
                    + (
                        int(shift.argmax())
                        if shift.max() > 0.016 * size.mean()
                        else (right - left) // 2
                    )
                )
            medians[left + 1 : boundary] = medians[left]
            medians[boundary:right] = medians[right]
        valid[left + 1 : right] = True
    regions = []
    i = 0
    while i < len(valid):
        if not valid[i]:
            i += 1
            continue
        first = i
        i += 1
        while (
            i < len(valid)
            and valid[i]
            and np.linalg.norm(medians[i] - np.median(medians[first:i], axis=0)) < 17
        ):
            i += 1
        if i - first >= 3:
            regions.append((first, i))
    # A short band is credible when it terminates a verified long section and
    # multiple independent views agree. A short arc on a blade is not such a section.
    long_bands = [
        (first, end)
        for first, end in regions
        if levels[end - 1] - levels[first] > 2.5 * np.median(radii[first:end, lr])
        and np.count_nonzero(votes[first:end] >= 3) >= 3
    ]
    regions = [
        (first, end)
        for first, end in regions
        if (first, end) in long_bands
        or (
            from_concept
            and np.count_nonzero(votes[first:end] >= 3) >= 2
            and any(min(abs(first - b), abs(end - a)) <= 2 for a, b in long_bands)
        )
    ]
    height = points[:, axis]
    matrix = np.asarray(anchor["image_from_work"])
    screen_side = matrix[:2, :3] @ side
    for first, end in regions:
        idx = np.arange(first, end)
        lo, hi = levels[first] - 0.5 * step, levels[end - 1] + 0.5 * step
        terminal = (first <= np.flatnonzero(geometry)[0] + 3 and first <= 3) or (
            end >= np.flatnonzero(geometry)[-1] - 2 and end >= len(levels) - 3
        )
        if terminal and first <= 3:
            lo = levels[0] - 0.5 * step
        if terminal and end >= len(levels) - 3:
            hi = levels[-1] + 0.5 * step
        choose = (
            (height >= lo)
            & (height <= hi)
            & (~protected)
            & ((abs(normals[tid, axis]) < 0.88) | terminal)
        )
        sel = np.flatnonzero(choose)
        if not len(sel):
            continue
        t = height[sel]
        c = np.column_stack(
            [np.interp(t, levels[idx], centers[idx, k]) for k in range(3)]
        )
        rr = np.interp(t, levels[idx], radii[idx, lr])
        rf = np.interp(t, levels[idx], radii[idx, fb])
        horizontal = ((points[sel] - c) @ side) / rr
        depth = ((points[sel] - c) @ front) / rf
        real_radius = np.hypot(horizontal, depth)
        phase = np.arctan2(horizontal, depth)
        # A continuous mirrored repeat at the material's native scale. Adjacent faces
        # sample the same field on either side of UV splits and lighting changes.
        # Match the swatch's physical sample density around the circumference.
        a, b = float(np.median(rr)), float(np.median(rf))
        circumference = np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b)))
        repeats = max(1, round(circumference / (2 * 1.54 * a)))
        u = np.arcsin(np.sin(repeats * phase)) * 2 / np.pi
        rows = max(12, round((hi - lo) * np.linalg.norm(matrix[0, :3])) + 1)
        samples_t = np.linspace(lo, hi, rows)
        if terminal and first <= 3:
            samples_t = np.maximum(samples_t, lo + 0.21 * float(np.median(rr)))
        if terminal and end >= len(levels) - 3:
            samples_t = np.minimum(samples_t, hi - 0.21 * float(np.median(rr)))
        ring_center = np.column_stack(
            [np.interp(samples_t, levels[idx], centers[idx, k]) for k in range(3)]
        )
        ring_center[:, axis] = samples_t
        width = np.interp(samples_t, levels[idx], radii[idx, lr])
        xy = ring_center @ matrix[:2, :3].T + matrix[:2, 3]
        coords = xy[:, None, :] + screen_side[None, None, :] * (
            width[:, None, None] * np.linspace(-0.77, 0.77, 160)[None, :, None]
        )
        strip = np.stack(
            [
                ndimage.map_coordinates(
                    swatch[:, :, k].astype(np.float32),
                    [coords[:, :, 1], coords[:, :, 0]],
                    order=1,
                    mode="nearest",
                )
                for k in range(3)
            ],
            axis=2,
        )
        signature = np.median(medians[idx], axis=0)
        compatible = (
            np.linalg.norm(pigments.lab[_bin(np.uint8(strip))] - signature, axis=2) < 25
        )
        if compatible.mean() < 0.80:
            continue
        # Avoid pulling markings or the background into a repeated material swatch.
        nearest = ndimage.distance_transform_edt(
            ~compatible, return_distances=False, return_indices=True
        )
        strip = strip[nearest[0], nearest[1]]
        luma = np.median(strip @ [0.2126, 0.7152, 0.0722], axis=0)
        light = ndimage.gaussian_filter1d(luma, 18)
        strip *= (
            np.clip(np.median(light) / np.maximum(light, 8), 0.76, 1.31)[None, :, None]
            ** 0.85
        )
        row = (t - lo) / (hi - lo) * (rows - 1)
        col = (u * 0.5 + 0.5) * (strip.shape[1] - 1)
        texture = np.column_stack(
            [
                ndimage.map_coordinates(
                    strip[:, :, k], [row, col], order=1, mode="nearest"
                )
                for k in range(3)
            ]
        )
        colored_lab = pigments.lab[_bin(color[sel])]
        delta = np.linalg.norm(colored_lab - signature, axis=1)
        # Include sub-slice triangles when their surface position and radial normal
        # agree with this track. A separate occluder cannot inherit the shaft's paint.
        radial = np.column_stack([horizontal, depth])
        outward = (normals[tid[sel]] @ side) * radial[:, 0] + (
            normals[tid[sel]] @ front
        ) * radial[:, 1]
        belonging = track_faces[tid[sel]] | (
            (real_radius > 0.77) & (real_radius < 1.47) & (outward > 0.79)
        )
        near_end = np.minimum(t - lo, hi - t) < 0.45 * np.median(rr)
        for a, b in regions:
            if a == end or b == first:
                # An accepted side may draw the neighbouring material past a measured
                # shoulder. Correct that pigment near this boundary, preserving decals.
                other = np.median(medians[a:b], axis=0)
                distance = (hi - t) if a == end else (t - lo)
                near_end |= (distance < rr) & (
                    np.linalg.norm(colored_lab - other, axis=1) < 24
                )
        if (first, end) not in long_bands:
            near_end[:] = True
        eligible = belonging & (
            (delta < 32) | (owner[sel] < 0) | (near_end & track_faces[tid[sel]])
        )
        # Taper the transition only at the two ends of the band. Camera azimuth never
        # determines the boundary of the shared material.
        amount = np.minimum((t - lo) / (step * 0.8), (hi - t) / (step * 0.8)).clip(0, 1)
        if terminal and first <= 3:
            amount = ((hi - t) / (step * 0.8)).clip(0, 1)
        if terminal and end >= len(levels) - 3:
            amount = ((t - lo) / (step * 0.8)).clip(0, 1)
        if terminal and pole_owners:
            # End grain comes from the direct pole view. Fade the lateral swatch
            # across its bevel instead of closing a periodic strip over the pole.
            pole = np.isin(owner[sel], pole_owners) & (delta < 28)
            amount[pole] *= np.clip(
                (0.87 - abs(normals[tid[sel[pole]], axis])) / 0.30, 0, 1
            )
        amount *= eligible
        color[sel] = (
            np.rint(color[sel] + amount[:, None] * (texture - color[sel]))
            .clip(0, 255)
            .astype("u1")
        )
        mapped = sel[amount > 0.5]
        inferred[mapped] = True
        runs.append(
            {
                "axis": "xyz"[axis],
                "axis_interval_work": [float(lo), float(hi)],
                "texels": int(len(mapped)),
                "material_source": (
                    "approved_concept" if from_concept else "accepted_view"
                ),
                "source_view": ref_role,
            }
        )
    return inferred, runs
