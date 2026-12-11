"""Recover a raised rectangular louver from the *front faces* visible in a wall atlas."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal


@dataclass
class Louver:
    center: float
    aperture: tuple
    upper: tuple
    lower: tuple
    jamb: float
    relief: float
    blades: np.ndarray
    upper_face: np.ndarray
    lower_face: np.ndarray
    jamb_color: np.ndarray
    removal: np.ndarray
    slat_count: int


def _material(rgb):
    return rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1)


def _center_span(valid, center):
    labels, _ = ndimage.label(valid)
    if not valid[center]:
        return None
    xs = np.flatnonzero(labels == labels[center])
    return int(xs[0]), int(xs[-1] + 1)


def _bar(texture, top, bottom, left, right, center):
    if bottom - top < 5:
        return None
    band = texture[top:bottom, left:right].astype(float)
    h, w = band.shape[:2]
    middle = band[max(1, h // 4) : max(2, 3 * h // 4)]
    profile = np.median(middle, axis=0)
    reference = np.median(profile[w // 3 : 2 * w // 3], axis=0)
    distance = np.linalg.norm(profile - reference, axis=1)
    tolerance = max(17.0, 3 * np.quantile(distance[w // 3 : 2 * w // 3], 0.90))
    span = _center_span(distance <= tolerance, int(np.clip(center - left, 0, w - 1)))
    if span is None or span[1] - span[0] < 0.50 * w:
        return None
    a, b = span
    # Do not put an oblique end cap or a jamb's shadow in the front-face UV.
    pad = max(1, round(0.025 * (b - a)))
    face = band[max(0, round(0.12 * h)) : max(2, round(0.89 * h)), a + pad : b - pad].astype(np.uint8)
    if min(face.shape[:2]) < 2:
        return None
    return b - a, max(a, w - b), face


def _candidate(tex, attached, rect):
    ys, xs = rect
    top, bottom, left, right = ys.start, ys.stop, xs.start, xs.stop
    h, w = tex.shape[:2]
    th, tw = bottom - top, right - left
    if not (0.18 * w < tw < 0.91 * w and 0.13 * h < th < 0.81 * h and 0.55 < tw / th < 4):
        return None
    if attached[rect].mean() < 0.63:
        return None
    rgb = tex.astype(float)
    center_x = (left + right) // 2
    core = rgb[top:bottom, left + tw // 3 : left + 2 * tw // 3]
    rows = np.median(core, axis=1)
    ch = _material(rows)
    trim = np.median(ch[max(1, th // 13) : max(3, th // 5)], axis=0)
    slat = np.median(ch[int(0.42 * th) : int(0.76 * th)], axis=0)
    if np.linalg.norm(slat - trim) < 0.052:
        return None
    inside = np.linalg.norm(ch - slat, axis=1) < np.linalg.norm(ch - trim, axis=1)
    inside = ndimage.binary_closing(inside, structure=np.ones(3))
    band = _center_span(inside, th // 2)
    if band is None:
        return None
    start, end = band
    if start < 0.04 * th or end - start < 0.40 * th or end > th - 4:
        return None
    panel = rgb[top + start : top + end, left:right]
    brightness = panel @ np.array([0.213, 0.715, 0.072])
    guide = np.median(brightness[:, tw // 3 : 2 * tw // 3], axis=1)
    peaks, _ = signal.find_peaks(
        -guide, prominence=max(5.0, 0.13 * np.ptp(guide)), distance=max(3, int(len(guide) * 0.032))
    )
    if len(peaks) < 4:
        return None
    periods = np.diff(peaks)
    period = np.median(periods)
    if not 3 <= period <= len(guide) / 3 or np.quantile(abs(periods - period), 0.75) > 0.30 * period:
        return None
    ref = np.gradient(ndimage.gaussian_filter1d(guide, 0.7))
    edge = np.gradient(ndimage.gaussian_filter1d(brightness, 0.7, axis=0), axis=0)
    # Real blade faces share a periodic relief profile. The shaded jamb and
    # projected blade ends on an adjacent plane do not belong in this rectangle.
    shift_limit = max(1, int(period * 0.17))
    scores = []
    for shift in range(-shift_limit, shift_limit + 1):
        shifted = np.roll(ref, shift)
        numerator = np.sum(edge * shifted[:, None], axis=0)
        scores.append(numerator / np.maximum(np.linalg.norm(edge, axis=0) * np.linalg.norm(shifted), 1))
    scores = np.max(scores, axis=0)
    flat = (scores > 0.72) & (abs(np.median(brightness, axis=0) - np.median(guide)) < 31)
    flat = ndimage.binary_closing(flat, structure=np.ones(3))
    span = _center_span(flat, tw // 2)
    if span is None or span[1] - span[0] < 0.45 * tw:
        return None
    a, b = span
    # Keep the actual front of each slat, including its material variation.
    margin = max(2, round(0.035 * (b - a)))
    blades = panel[:, a + margin : b - margin].astype(np.uint8)
    upper = _bar(tex, top, top + start, left, right, center_x)
    lower = _bar(tex, top + end, bottom, left, right, center_x)
    if upper is None or lower is None:
        return None
    uw, uc, uf = upper
    lw, lc, lf = lower
    aperture_bounds = np.flatnonzero(np.mean(attached[top + start : top + end], axis=0) > 0.74)
    aperture_bounds = aperture_bounds[(aperture_bounds >= left) & (aperture_bounds < right)]
    if not len(aperture_bounds):
        return None
    center = (aperture_bounds[0] + aperture_bounds[-1] + 1) / 2
    opening = (b - a) / w
    width = np.median([uw, lw]) / w
    if not opening < width:
        return None
    # Paired stiles and rails share a centerline. Their visible return faces
    # supply a depth estimate; they are rendered only by cameras that see them.
    jamb = min((width - opening) * 0.28, 0.022)
    jamb_color = np.median(blades.reshape(-1, 3), axis=0) * 0.91
    return Louver(
        center / w,
        (opening, (top + start) / h, (top + end) / h),
        (width, top / h, (top + start) / h),
        (width, (top + end) / h, bottom / h),
        jamb,
        min(0.09, max(0.013, np.median([uc, lc]) / w)),
        blades,
        uf,
        lf,
        jamb_color,
        attached,
        len(peaks),
    )


def find_louver(texture, wall_chroma):
    distinct = np.linalg.norm(_material(texture.astype(float)) - wall_chroma, axis=2) > 0.15
    labels, count = ndimage.label(ndimage.binary_closing(distinct, iterations=2))
    if not count:
        return None
    candidates = []
    for index, rect in enumerate(ndimage.find_objects(labels), 1):
        if (
            rect is not None
            and (rect[0].stop - rect[0].start) * (rect[1].stop - rect[1].start) > 0.028 * labels.size
        ):
            fit = _candidate(texture, labels == index, rect)
            if fit is not None:
                candidates.append(fit)
    # Ambiguous layouts keep their observed artwork.
    return candidates[0] if len(candidates) == 1 else None


def unpaint_fitting(texture, hidden, fitting, roof_chroma):
    """Continue the underlying planks through the old, perspective-baked frame."""
    h, w = texture.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    roof_bleed = np.linalg.norm(_material(texture.astype(float)) - roof_chroma, axis=2) < 0.15
    eave = roof_bleed & (yy < 0.08 * h) & ((xx < 0.12 * w) | (xx > 0.88 * w))
    distance = ndimage.distance_transform_edt(~(fitting.removal | eave))
    # Keep cutout seams out of the texture where the old frame cast a shadow.
    weight = np.clip((0.088 * w - distance) / (0.066 * w), 0.0, 1.0)
    weight = weight * weight * (3 - 2 * weight)
    return np.uint8(np.rint(weight[:, :, None] * hidden + (1 - weight[:, :, None]) * texture))


def observed_front(texture, plain, wall_chroma, profile):
    """Keep the original facade and turn a counter below an opening into a separate ledge.

    The guide can estimate depth. It cannot supply an unseen decoration on a wall
    already present in the artwork. Both the opening and ledge material are sampled
    on this measured wall plane.
    """
    h, w = texture.shape[:2]
    rgb = texture.astype(float)
    lum = rgb @ np.array([0.213, 0.715, 0.072])
    wall_lum = float(np.median(plain @ np.array([0.213, 0.715, 0.072])))
    dark = ndimage.binary_opening(lum < 0.60 * wall_lum, iterations=max(1, h // 160))
    labels, _ = ndimage.label(dark)
    openings = []
    for i, rect in enumerate(ndimage.find_objects(labels), 1):
        if rect is None:
            continue
        ys, xs = rect
        region = labels[rect] == i
        if (
            0.12 * w < xs.stop - xs.start < 0.80 * w
            and 0.12 * h < ys.stop - ys.start < 0.83 * h
            and ys.start < 0.5 * h
            and region.mean() > 0.71
        ):
            openings.append((region.sum(), ys, xs))
    if not openings:
        return texture, None
    _, ys, xs = max(openings, key=lambda item: item[0])
    yy, xx = np.mgrid[:h, :w]
    below = (yy > ys.stop - 0.07 * h) & (yy < min(0.89 * h, ys.stop + 0.43 * h))
    distinguish = np.linalg.norm(_material(rgb) - wall_chroma, axis=2) > 0.12
    if profile is not None:
        ledge = (np.linalg.norm(rgb - profile["color"], axis=2) < 74) & distinguish
    else:
        ledge = (lum > wall_lum + 35) & distinguish
    regions, _ = ndimage.label(ndimage.binary_closing(ledge & below, iterations=2))
    selected = None
    for i, rect in enumerate(ndimage.find_objects(regions), 1):
        if rect is None:
            continue
        yr, xr = rect
        if (
            xr.stop - xr.start > 0.32 * w
            and 0.045 * h < yr.stop - yr.start < 0.42 * h
            and xr.start < (xs.start + xs.stop) / 2 < xr.stop
            and abs(yr.start - ys.stop) < 0.11 * h
        ):
            if selected is None or (regions[rect] == i).sum() > selected[0]:
                selected = ((regions[rect] == i).sum(), i, yr, xr)
    if selected is None:
        return texture, None
    _, i, yr, xr = selected
    mask = regions == i
    top, bottom = yr.start, yr.stop
    left, right = xr.start, xr.stop
    widths = np.sum(mask[top:bottom, left:right], axis=1)
    wide = np.flatnonzero(widths >= 0.92 * widths.max())
    cut = int(np.clip(top + wide[-1] + 1, top + 0.18 * (bottom - top), top + 0.46 * (bottom - top)))
    center = (left + right) // 2
    up = _bar(texture, top, cut, left, right, center)
    low = _bar(texture, cut, bottom, left, right, center)
    if low is None:
        return texture, None
    if up is None:
        # A horizontal lip shows its top AND its front in the corner view.
        # Sample only the front strip and add the measured lip overhang to the
        # lower front width. Treating the two planes as a single face skews it.
        lower_rows = widths[cut - top :]
        overhang = max(0.0, np.median(widths[wide]) - np.median(lower_rows))
        face = texture[
            int(top + 0.62 * (cut - top)) : max(int(top + 0.62 * (cut - top)) + 1, cut - 1),
            int(left + 0.33 * (right - left)) : int(left + 0.72 * (right - left)),
        ]
        up = (min(right - left, low[0] + overhang), low[1], face)
    uw, ue, upper_face = up
    lw, le, lower_face = low
    # The lip conceals the wall attachment in the oblique image. Its midpoint
    # in the wall plane is fixed by the opening it serves.
    u = (xs.start + xs.stop) / (2 * w)
    upper_w = min(0.96, uw / w)
    lower_w = min(upper_w * 0.97, lw / w)
    lip_profile = np.median(
        lum[top:cut, int(left + 0.42 * (right - left)) : int(left + 0.69 * (right - left))], axis=1
    )
    if len(lip_profile) >= 6:
        lo = max(1, int(0.23 * len(lip_profile)))
        hi = max(lo + 1, int(0.78 * len(lip_profile)))
        edge = np.abs(np.gradient(ndimage.gaussian_filter1d(lip_profile, 0.7)))
        split = lo + int(np.argmax(edge[lo:hi]))
        front_height = cut - top - split if edge[split] > 1.5 else 0.65 * (cut - top)
    else:
        front_height = cut - top
    y0 = ys.stop / h
    y1 = y0 + front_height / h
    y2 = y1 + (bottom - cut) / h
    if not 0 <= u - upper_w / 2 < u + upper_w / 2 <= 1.03 or y2 > 0.95:
        return texture, None
    ext = {
        "upper": [u - upper_w / 2, y0, u + upper_w / 2, y1],
        "lower": [u - lower_w / 2, y1, u + lower_w / 2, y2],
        "depth_fraction": max(0.025, min(0.25, max(ue, le) / w)),
        "color": np.median(lower_face.reshape(-1, 3), axis=0),
        "face_textures": (upper_face, lower_face),
    }
    if profile is not None:
        ext["depth_fraction"] = min(ext["depth_fraction"], profile["depth_fraction"])
    # The darker end of a protruding counter has the same material hue as its
    # front. Removing only its bright surface bakes a false side face into the wall.
    hue = _material(ext["color"])
    return_faces = (np.linalg.norm(_material(rgb) - hue, axis=2) < 0.095) & distinguish
    return_faces &= (
        (yy >= top - 0.02 * h)
        & (yy <= bottom + 0.018 * h)
        & (lum > 0.47 * (ext["color"] @ [0.213, 0.715, 0.072]))
    )
    mask = ndimage.binary_propagation(mask, mask=mask | return_faces)
    distance = ndimage.distance_transform_edt(~mask)
    weight = np.clip((0.09 * w - distance) / (0.065 * w), 0.0, 1.0)
    weight *= weight * (3 - 2 * weight)
    cleaned = np.uint8(np.rint(weight[:, :, None] * plain + (1 - weight[:, :, None]) * texture))
    # The near-black back of the recess, unlike its oblique return, faces
    # the camera. Rectify that observable surface inside the measured opening.
    inset_x = max(1, (xs.stop - xs.start) // 14)
    inset_y = max(1, (ys.stop - ys.start) // 32)
    inner_lum = lum[ys.start + inset_y : ys.stop - inset_y, xs]
    clear = np.median(inner_lum, axis=0) < max(30.0, 0.46 * wall_lum)
    span = _center_span(clear, len(clear) // 2)
    if span is not None and span[1] - span[0] > 0.46 * len(clear):
        x0 = xs.start + span[0] + inset_x
        x1 = xs.start + span[1] - inset_x
    else:
        x0 = xs.start + inset_x
        x1 = xs.stop - inset_x
    sample = texture[ys.start + inset_y : ys.stop - inset_y, x0:x1]
    if min(sample.shape[:2]) > 2:
        from PIL import Image

        cleaned[ys, xs] = np.asarray(
            Image.fromarray(sample).resize(
                (xs.stop - xs.start, ys.stop - ys.start), Image.Resampling.BILINEAR
            )
        )
    return cleaned, ext


def mount_louver(patches, fit, wall_x, wall_height, wall_depth):
    def point(u, v, depth):
        return [wall_x - depth, wall_height * (1 - v), wall_depth * (u - 0.5)]

    def panel(u0, u1, v0, v1, depth, texture, bevel):
        # A shallow chamfer catches the edge on both sides of projecting trim.
        du = min((u1 - u0) * 0.08, (v1 - v0) * wall_height / wall_depth * 0.14) if bevel else 0
        dv = du * wall_depth / wall_height
        corners = (
            [
                (u0 + du, v0),
                (u1 - du, v0),
                (u1, v0 + dv),
                (u1, v1 - dv),
                (u1 - du, v1),
                (u0 + du, v1),
                (u0, v1 - dv),
                (u0, v0 + dv),
            ]
            if du
            else [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        )
        face = [point(u, v, depth) for u, v in corners]
        uv = np.array([[(u - u0) / (u1 - u0), (v - v0) / (v1 - v0)] for u, v in corners])
        mean = np.median(texture.reshape(-1, 3), axis=0)
        if bevel:
            cx, cy = (u0 + u1) / 2, (v0 + v1) / 2
            inset = min((v1 - v0) * wall_height * 0.055, (u1 - u0) * wall_depth * 0.018)
            inner = [
                (
                    cx + (u - cx) * (1 - 2 * inset / ((u1 - u0) * wall_depth)),
                    cy + (v - cy) * (1 - 2 * inset / ((v1 - v0) * wall_height)),
                )
                for u, v in corners
            ]
            inner_face = [point(u, v, depth + inset * 0.55) for u, v in inner]
            patches.append((inner_face, uv, texture))
            for i, (u, v) in enumerate(corners):
                j = (i + 1) % len(corners)
                midpoint = (v + corners[j][1]) / 2
                shade = 1 + 0.09 * (cy - midpoint) / ((v1 - v0) / 2)
                patches.append(
                    (
                        [face[i], face[j], inner_face[j], inner_face[i]],
                        np.array([[0, 0], [1, 0], [1, 1], [0, 1]]),
                        mean * shade,
                    )
                )
        else:
            patches.append((face, uv, texture))
        for i, (u, v) in enumerate(corners):
            j = (i + 1) % len(corners)
            uj, vj = corners[j]
            patches.append(
                (
                    [face[i], face[j], point(uj, vj, 0), point(u, v, 0)],
                    np.array([[0, 0], [1, 0], [1, 1], [0, 1]]),
                    mean * (0.86 if max(v, vj) == v1 else 0.94),
                )
            )

    inner, top, bottom = fit.aperture
    a, b = fit.center - inner / 2, fit.center + inner / 2
    relief = wall_depth * fit.relief
    panel(a, b, top, bottom, relief * 0.31, fit.blades, False)
    for lo, hi in ((a - fit.jamb, a), (b, b + fit.jamb)):
        panel(lo, hi, top, bottom, relief * 0.49, fit.jamb_color, False)
    for (width, lo, hi), texture, depth in (
        (fit.upper, fit.upper_face, relief),
        (fit.lower, fit.lower_face, relief * 0.8),
    ):
        panel(fit.center - width / 2, fit.center + width / 2, lo, hi, depth, texture, True)
