"""Screen an unregistered four-side + two-pole prediction before rendering it.

The checks flag geometric contradictions. They cannot verify unseen artwork.
Inputs are in Ludium camera coordinates, including the corrected underside.
"""
import math

import numpy as np
from PIL import Image
from scipy import ndimage

from app.multiview import VIEWS, _silhouette, reconstruct
from app.object_views import _basis, _box, _fit_concept
from app.view_guides import _camera

SIDES_FOR_REVIEW = ("front", "back", "left", "right")


def normalize(mask, size=160):
    x0, y0, x1, y1 = _box(mask)
    crop = mask[y0:y1, x0:x1]
    h, w = crop.shape
    scale = (size - 4) / max(h, w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    out = np.zeros((size, size), dtype=bool)
    left, top = (size - width) // 2, (size - height) // 2
    out[top:top + height, left:left + width] = np.asarray(
        Image.fromarray(crop).resize((width, height), Image.Resampling.NEAREST)
    ) > 0
    return out


def overlap(a, b):
    return float((a & b).sum() / max(1, (a | b).sum()))


def lower_gap(mask):
    """Fraction of rows split around the center by a large passage open below."""
    x0, y0, x1, y1 = _box(mask)
    crop = np.asarray(Image.fromarray(mask[y0:y1, x0:x1]).resize((100, 100), Image.Resampling.NEAREST))
    split = ((crop[:, :36].sum(1) >= 6) & (crop[:, 64:].sum(1) >= 6)
             & (crop[:, 41:59].sum(1) <= 1))
    return float(split[28:94].mean()) if split[78:94].mean() >= 0.6 else 0.0


def relief(mask, outer_right):
    """Height-normalized excess of a localized protrusion beyond the body wall."""
    x0, y0, x1, y1 = _box(mask)
    part = mask[y0:y1, x0:x1]
    if not outer_right:
        part = part[:, ::-1]
    height, width = part.shape
    edge = width - np.argmax(part[:, ::-1], axis=1)
    inside = np.argmax(part, axis=1)
    # Exclude thin handles and antennae. Demand support above and below the ledge.
    body = (edge - inside >= width * 0.45) & part.any(axis=1)
    if body.sum() < max(8, height * 0.3):
        return 0.0
    edge = ndimage.median_filter(edge.astype(float), size=max(3, height // 40))
    spans = np.flatnonzero(body)
    gap = max(2, round(height * 0.05))
    maximum = 0.0
    for y in spans:
        before, after = spans[spans < y - gap], spans[spans > y + gap]
        if min(len(before), len(after)) < gap:
            continue
        upper = np.quantile(edge[before], 0.22)
        lower = np.quantile(edge[after], 0.22)
        maximum = max(maximum, edge[y] - max(upper, lower))
    return float(maximum / height)


def assess(frames, concept, guide, foreground, pose, dimensions):
    masks, colors, ratios, clipped = {}, {}, {}, []
    for role in VIEWS:
        m, box, _ = _silhouette(frames[role], role, foreground)
        masks[role] = m
        colors[role] = np.asarray(frames[role].convert("RGB"))
        ratios[role] = (box[2] - box[0]) / (box[3] - box[1])
        if sum(int(edge.sum()) for edge in (m[0], m[-1], m[:, 0], m[:, -1])) >= 0.04 * max(m.shape):
            clipped.append(role)
    pairs = (("front", "back"), ("left", "right"), ("top", "bottom"))
    agreement = {a: overlap(normalize(masks[a]), np.fliplr(normalize(masks[b]))) for a, b in pairs}
    frontal, profile, polar = [math.sqrt(ratios[a] * ratios[b]) for a, b in pairs]
    # Both estimates should equal depth / width. This test precedes any rescaling.
    mismatch = abs(math.log(profile * polar / frontal))
    source = np.asarray(foreground(concept))
    source_mask = source[:, :, 3] >= 128
    front_mask = np.asarray(foreground(guide))[:, :, 3] >= 128
    guide_iou = overlap(normalize(front_mask), normalize(masks["front"]))
    mesh, _, info = reconstruct(frames, foreground, grid_size=56)
    calibration = info["view_calibration"]
    fit, angles = _fit_concept(mesh, source[:, :, :3], source_mask, calibration, colors, _box(source_mask), pose)
    _, _, face_map, *_ = _camera(mesh.vertices, mesh.faces, *_basis(*angles), 184)
    source_iou = overlap(normalize(source_mask), normalize(face_map >= 0))
    projections = {role: cal["coarse_mask_iou"] for role, cal in calibration.items()}
    gaps = {r: lower_gap(masks[r]) for r in ("front", "back", "left", "right")}
    source_relief = max(relief(source_mask, right) for right in (True, False))
    side_relief = [relief(masks["left"], True), relief(masks["right"], False)]
    excess = min(side_relief) - source_relief
    reasons = []
    if clipped:
        reasons.append("clipped_frame")
    if min(agreement.values()) < .70:
        reasons.append("opposite_silhouettes")
    if mismatch > math.log(1.35):
        reasons.append("depth_disagreement")
    if min(projections.values()) < .70:
        reasons.append("missing_volume")
    if guide_iou < .70:
        reasons.append("front_disagreement")
    if source_iou < .75:
        reasons.append("concept_disagreement")
    if min(gaps["front"], gaps["back"]) > .58 and max(gaps["left"], gaps["right"]) > .58:
        reasons.append("opening_on_both_axes")
    if excess > .10:
        reasons.append("unexpected_front_extension")
    depth_error = None
    if (dimensions.get("width_m") or 0) > 0 and (dimensions.get("depth_m") or 0) > 0:
        depth_error = abs(math.log(profile / frontal * dimensions["width_m"] / dimensions["depth_m"]))
        if depth_error > math.log(1.35):
            reasons.append("spec_depth_disagreement")
    # Rank without using file names or benchmark labels. No automatic release on a high score.
    score = (.35 * fit[0] + .20 * source_iou + .15 * guide_iou
             + .15 * np.mean(list(projections.values())) + .15 * np.mean(list(agreement.values()))
             - .15 * mismatch - .1 * (depth_error or 0) - .18 * max(0, excess))
    return dict(score=float(score), review=reasons, clipped=clipped, opposite=agreement, gaps=gaps,
                source_iou=source_iou, guide_iou=guide_iou, source_score=fit[0], estimated_pose=list(angles),
                projected_iou=projections, profile_depth_width=profile / frontal, polar_depth_width=1 / polar,
                depth_factor=math.exp(mismatch), spec_factor=math.exp(depth_error) if depth_error is not None else None,
                source_relief=source_relief, side_relief=side_relief)


def choose(entries):
    """Return a review candidate even when all sets fail. Never mark it approved."""
    if not entries:
        raise ValueError("No complete camera candidates")
    return min(entries, key=lambda k: (bool(entries[k]["review"]), len(entries[k]["review"]),
                                       -entries[k]["score"], k))


def _interior(image, mask):
    box = tuple(_box(mask))
    colors = image.convert("RGB").crop(box).resize((96, 96), Image.Resampling.BILINEAR)
    m = Image.fromarray(mask).crop(box).resize((96, 96), Image.Resampling.NEAREST)
    return np.asarray(colors, dtype=float), np.asarray(m, dtype=bool)


def _contrast(colors, mask):
    # Compare each interior pixel with the outer material at the same height.
    # Excluding the rim avoids treating an identical silhouette as a copied detail.
    base = np.zeros_like(colors[:, :1, :])
    for i, row in enumerate(mask):
        x = np.flatnonzero(row)
        if len(x) < 14:
            continue
        n = max(2, round(.18 * len(x)))
        base[i, 0] = np.median(colors[i, np.r_[x[:n], x[-n:]]], axis=0)
    # Lighting changes all channels together. A local colour accent changes
    # their differences, and is spatially confined rather than a whole panel.
    signal = ((np.ptp(colors - base, axis=2) > 48) & (np.ptp(colors, axis=2) > 45)
              & ndimage.binary_erosion(mask, iterations=2))
    return ndimage.binary_closing(signal, iterations=1)


def repeated_feature(front, back):
    rgb, mask = front
    target = _contrast(rgb, mask)
    groups, _ = ndimage.label(target)
    rear, rear_mask = back
    other = _contrast(rear, rear_mask)
    scores = [0.0]
    for index, (ys, xs) in enumerate(ndimage.find_objects(groups), 1):
        area = groups == index
        if area.sum() < max(45, .012 * mask.sum()) or area.sum() > .33 * mask.sum():
            continue
        if xs.start < 10 or xs.stop > 86 or ys.start < 6 or ys.stop > 90:
            continue
        for candidate, salient in ((rear, other), (rear[:, ::-1], other[:, ::-1])):
            similar = np.max(np.abs(rgb - candidate), axis=2) < 46
            scores.append((area & salient & similar).sum() / area.sum())
    return float(max(scores))


def _base_angle(mask):
    spans = np.flatnonzero(mask.any(axis=0))
    x = spans[len(spans) // 6:len(spans) * 5 // 6]
    if len(x) < 20:
        return 0.0
    y = mask.shape[0] - 1 - np.argmax(mask[::-1, x], axis=0)
    slope, intercept = np.polyfit(x, y, 1)
    deviation = abs(y - (x * slope + intercept))
    if np.quantile(deviation, .75) > max(2, .025 * len(x)):
        return 0.0
    return float(np.degrees(np.arctan(slope)))


def _chroma_distribution(rgb, mask):
    values = rgb[mask].astype(float)
    r, g, b = values.T
    hue = np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)
    strong = np.ptp(values, axis=1) > 50
    return np.array([np.mean(strong & (np.cos(hue - angle) > .84))
                     for angle in np.linspace(-np.pi, np.pi, 16, endpoint=False)])


def check_details(frames, concept, foreground):
    """Conservative review signals. Shared motifs and unseen materials can be intentional."""
    data = {}
    for role in SIDES_FOR_REVIEW:
        mask, _, _ = _silhouette(frames[role], role, foreground)
        data[role] = _interior(frames[role], mask)
    ref = np.asarray(foreground(concept))
    baseline = _chroma_distribution(ref[:, :, :3], ref[:, :, 3] >= 128)
    unexpected = {}
    for role, (colors, mask) in data.items():
        dist = _chroma_distribution(colors, mask)
        extra = np.where(baseline < .09, dist - baseline, 0)
        unexpected[role] = float(max(extra))
    angles = [_base_angle(data[role][1]) for role in ("left", "right")]
    repeat = repeated_feature(data["front"], data["back"])
    reasons = []
    if repeat >= .55:
        reasons.append("similar_front_and_back_detail")
    if angles[0] * angles[1] < 0 and min(map(abs, angles)) > 5:
        reasons.append("tilted_profiles")
    if max(unexpected.values()) > .34:
        reasons.append("unexpected_dominant_color")
    return dict(repeated_feature=repeat, base_angles=angles, new_colors=unexpected, review=reasons)
