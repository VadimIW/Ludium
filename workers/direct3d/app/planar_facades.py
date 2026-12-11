"""Rectification of two visible wall planes on simple pitched-roof buildings."""

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import theilslopes
from skimage.transform import ProjectiveTransform

from .camera_scene import describe
from .multiview import _silhouette
from .view_guides import CAMERAS, _camera, _rasterize


class UnsupportedStructure(ValueError):
    """The concept lacks the measurements required for a planar building."""


def _require(condition, message):
    if not condition:
        raise UnsupportedStructure(message)


def _line(x, y, tolerance):
    x, y = np.asarray(x), np.asarray(y)
    _require(len(x) >= 6 and np.ptp(x) > 3, "Too few edge samples")
    stride = max(1, len(x) // 110)
    slope = theilslopes(y[::stride], x[::stride]).slope
    offset = np.median(y - slope * x)
    residual = abs(y - (slope * x + offset))
    good = residual < tolerance
    _require(good.mean() > 0.67, "No dominant straight edge")
    return np.poly1d(np.polyfit(x[good], y[good], 1))


def _chroma(rgb):
    return rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 1)


def _extent(mask):
    y, x = np.nonzero(mask)
    _require(len(x) >= 24, "Empty surface")
    return np.array([x.min(), y.min(), x.max(), y.max()])


def _crossing(a, b):
    _require(abs(a[1] - b[1]) > 0.06, "Parallel footprint edges")
    x = (b[0] - a[0]) / (a[1] - b[1])
    return np.array([x, a(x)])


def inspect_facades(concept, visible_side):
    """Measure the footprint, eaves and gable directly in the three-quarter artwork."""
    rgba = np.asarray(concept.convert("RGBA"))
    if visible_side == "right":
        rgba = np.ascontiguousarray(rgba[:, ::-1])
    mask = rgba[:, :, 3] >= 128
    rgb = rgba[:, :, :3].astype(float)
    x0, y0, x1, y1 = _extent(mask)
    height, width = y1 - y0, x1 - x0
    floor = len(mask) - 1 - np.argmax(mask[::-1], axis=0)
    lower = mask.any(axis=0) & (floor > y0 + 0.76 * height)
    col = np.arange(mask.shape[1])
    outer = col[lower]
    _require(len(outer) > 0.53 * width, "No continuous building base")
    split = np.median(col[lower & (floor >= y1 - max(1, 0.004 * height))])
    lo, hi = outer.min(), outer.max()
    _require(0.20 < (split - lo) / (hi - lo) < 0.80, "Single face or off-center footprint")
    lines, ends = [], []
    for a, b in ((lo, split), (split, hi)):
        middle = lower & (col > a + 0.07 * (b - a)) & (col < b - 0.07 * (b - a))
        line = _line(col[middle], floor[middle], 0.015 * height)
        inliers = lower & (col >= a) & (col <= b) & (abs(floor - line(col)) < 0.018 * height)
        ends.append(col[inliers])
        lines.append(line)
    _require(
        0.045 < lines[0][1] < 0.85 and -0.85 < lines[1][1] < -0.045,
        "Base does not have two receding straight edges",
    )
    lower_mid = _crossing(*lines)
    lo, hi = float(ends[0].min()), float(ends[1].max())
    split = lower_mid[0]
    floors = [np.array([lo, lines[0](lo)]), lower_mid, np.array([hi, lines[1](hi)])]

    sample_col = np.round(np.linspace(lo + 0.08 * (hi - lo), hi - 0.08 * (hi - lo), 140)).astype(int)
    swatches = np.concatenate(
        [rgb[(floor[sample_col] - height * f).astype(int), sample_col] for f in (0.09, 0.12, 0.15)]
    )
    wall = np.median(_chroma(swatches), axis=0)
    upper = mask & (np.indices(mask.shape)[0] < y0 + 0.13 * height)
    roof = np.median(_chroma(rgb[upper]), axis=0)
    separation = np.linalg.norm(wall - roof)
    _require(separation > 0.14, "Roof and wall cannot be separated from their observed colors")
    chroma = _chroma(rgb)
    wall_mask = mask & (np.linalg.norm(chroma - wall, axis=2) < min(0.19, 0.62 * separation))
    wall_mask &= rgb.max(axis=2) > 28
    wall_mask = ndimage.binary_opening(wall_mask, structure=np.ones((3, 2)))
    roof_mask = mask & (np.linalg.norm(chroma - roof, axis=2) < min(0.20, 0.64 * separation))
    roof_mask &= np.indices(mask.shape)[0] < y0 + 0.50 * height
    labels, _ = ndimage.label(ndimage.binary_closing(roof_mask, iterations=2))
    ids = labels[upper & (labels > 0)]
    _require(ids.size > 0, "No roof surface")
    roof_mask = labels == np.bincount(ids).argmax()

    top = np.argmax(wall_mask, axis=0)
    present = wall_mask.any(axis=0)

    def wall_line(a, b, trim=0.08):
        used = present & (col > a + trim * (b - a)) & (col < b - trim * (b - a))
        return _line(col[used], top[used], 0.022 * height)

    front_eave = wall_line(split, hi)
    side_cols = col[present & (col > lo + 0.1 * (split - lo)) & (col < split - 0.1 * (split - lo))]
    _require(side_cols.size > 0.5 * (split - lo), "Gable is occluded")
    peak_x = side_cols[np.argmin(ndimage.median_filter(top[side_cols], size=7))]
    _require(0.15 < (peak_x - lo) / (split - lo) < 0.85, "Roof has no gable on the side")
    gable_a, gable_b = wall_line(lo, peak_x), wall_line(peak_x, split)
    _require(gable_a[1] < -0.23 and gable_b[1] > 0.23, "No pair of pitched gable edges")
    peak = _crossing(gable_a, gable_b)
    eave_mid = front_eave(split)
    _require(abs(eave_mid - gable_b(split)) < 0.075 * height, "Wall planes do not share an eave")
    side_top = np.array([lo, gable_a(lo)])
    mid_top = np.array([split, eave_mid])
    far_top = np.array([hi, front_eave(hi)])
    wall_height = np.median(
        [base[1] - upper[1] for base, upper in zip(floors, [side_top, mid_top, far_top])]
    )
    _require(0.45 * height < wall_height < 0.86 * height, "Unusable wall proportions")
    rise = np.interp(peak[0], [lo, split], [side_top[1], mid_top[1]]) - peak[1]
    _require(0.10 * height < rise < 0.46 * height, "Unusable roof pitch")
    holes = ndimage.binary_fill_holes(mask) & ~mask
    _require(holes.sum() < 0.015 * mask.sum(), "Through-openings in the building outline")
    # Front and side floor slopes determine the yaw and elevation of a corner view.
    yaw = np.arctan(np.sqrt(-lines[1][1] / lines[0][1]))
    elevation = np.arcsin(np.sqrt(-lines[0][1] * lines[1][1]))
    w, d = (hi - split) / np.cos(yaw), (split - lo) / np.sin(yaw)
    h, r = wall_height / np.cos(elevation), rise / np.cos(elevation)
    _require(0.35 < w / d < 3 and 0.35 < h / d < 4, "Incompatible footprint")

    # Intersections of the two outer slopes with the upper ridge and front eave.
    roof_top = np.argmax(roof_mask, axis=0)
    roof_bottom = len(mask) - 1 - np.argmax(roof_mask[::-1], axis=0)
    roof_cols = col[roof_mask.any(axis=0)]
    ridge = roof_cols[roof_top[roof_cols] < roof_top[roof_cols].min() + 0.055 * height]
    _require(len(ridge) > 0.18 * width, "No straight roof ridge")
    ridge_line = _line(ridge, roof_top[ridge], 0.025 * height)
    left_slope_cols = roof_cols[
        (roof_cols > roof_cols.min() + 0.01 * width) & (roof_cols < ridge.min() - 0.015 * width)
    ]
    right_slope_cols = roof_cols[
        (roof_cols > ridge.max() + 0.015 * width) & (roof_cols < roof_cols.max() - 0.01 * width)
    ]
    left_slope = _line(left_slope_cols, roof_top[left_slope_cols], 0.018 * height)
    right_slope = _line(right_slope_cols, roof_top[right_slope_cols], 0.018 * height)
    roof_l, roof_r = _crossing(left_slope, ridge_line), _crossing(ridge_line, right_slope)
    front_cols = roof_cols[
        (roof_cols > split + 0.11 * (hi - split)) & (roof_cols < hi - 0.05 * (hi - split))
    ]
    front_line = _line(front_cols, roof_bottom[front_cols], 0.02 * height)
    inner_slope = gable_b
    eave_l = _crossing(inner_slope, front_line)
    eave_r = _crossing(right_slope, front_line)
    _require(eave_r[0] > eave_l[0] and roof_r[0] > roof_l[0], "Unusable roof plane")
    plinth = np.concatenate(
        [rgb[(floor[sample_col] - height * f).astype(int), sample_col] for f in (0.008, 0.014)]
    )
    # Extend painted edge texels into transparent padding for bilinear sampling.
    near = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    sample_rgb = rgb.astype(np.uint8)
    sample_rgb[~mask] = sample_rgb[near[0, ~mask], near[1, ~mask]]
    return {
        "side_quad": np.array([side_top, mid_top, floors[1], floors[0]]),
        "front_quad": np.array([mid_top, far_top, floors[2], floors[1]]),
        "peak": peak,
        "roof_quad": np.array([roof_l, roof_r, eave_r, eave_l]),
        "dimensions": np.array([w, h, d, r]),
        "wall_chroma": wall,
        "roof_chroma": roof,
        "plinth_rgb": np.median(plinth, axis=0),
        "rgb": sample_rgb,
        "yaw": float(np.degrees(yaw)),
        "elevation": float(np.degrees(elevation)),
    }


def _sample(rgb, x, y):
    return np.stack(
        [ndimage.map_coordinates(rgb[:, :, c], [y, x], order=1, mode="nearest") for c in range(3)],
        axis=-1,
    )


def _rectify(rgb, quad, size=384):
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    transform = ProjectiveTransform()
    _require(transform.estimate(unit, quad), "Degenerate wall homography")
    v, u = np.mgrid[0:size, 0:size] / (size - 1)
    xy = transform(np.column_stack((u.ravel(), v.ravel())))
    return _sample(rgb, xy[:, 0], xy[:, 1]).reshape(size, size, 3)


def _plain_panel(texture, wall_chroma):
    """Continue sampled vertical wall material across details on an unobserved wall."""
    h, w = texture.shape[:2]
    rgb = texture.astype(float)
    wall = np.linalg.norm(_chroma(rgb) - wall_chroma, axis=2) < 0.13
    wall &= rgb.max(axis=2) > 28
    coverage = wall.mean(axis=1)
    rows = np.arange(h)
    usable = (
        (rows > 0.52 * h)
        & (rows < 0.94 * h)
        & (coverage > max(0.84, np.quantile(coverage, 0.82) - 0.04))
    )
    _require(usable.sum() > 0.045 * h, "No uninterrupted siding strip")
    # A full-width material strip below the fittings preserves plank seams.
    # Interpolating each column across a window would also copy its cast shadow.
    strip = rgb[usable]
    profile = np.median(strip, axis=0)
    shade = np.linspace(0.96, 1.0, h)[:, None, None]
    return np.uint8(np.clip(profile[None, :, :] * shade, 0, 255))


def _level_horizontal_edges(texture):
    """Use multiple observed horizontal edges to improve the wall homography."""
    h, w = texture.shape[:2]
    lum = texture @ np.array([0.213, 0.715, 0.072])
    fy, fx = np.gradient(ndimage.gaussian_filter(lum, 1))
    y, x = np.mgrid[:h, :w]
    area = (x > 0.10 * w) & (x < 0.90 * w) & (y > 0.06 * h) & (y < 0.82 * h)
    valid = area & (abs(fy) > max(3, np.quantile(abs(fy[area]), 0.87))) & (abs(fx) < 0.35 * abs(fy))
    samples = []
    for band in np.array_split(np.arange(int(0.06 * h), int(0.82 * h)), 9):
        used = valid[band]
        if used.sum() < w * 0.30 or np.ptp(x[band][used]) < 0.28 * w:
            continue
        slopes = -fx[band][used] / fy[band][used]
        samples.append(np.median(slopes * (w - 1) / (y[band][used] - (h - 1))))
    if len(samples) < 3:
        return texture, 0.0
    correction = float(np.median(samples))
    if not 0.019 < abs(correction) < 0.32 or np.median(abs(np.asarray(samples) - correction)) > 0.065:
        return texture, 0.0
    source_y = y + correction * (y - h + 1) * (x / (w - 1) - 0.5)
    return _sample(texture, x, source_y), correction


def _roof_face(guide, roof_chroma, wall_top):
    data = np.asarray(guide)
    rgb = data[:, :, :3]
    mask = (data[:, :, 3] >= 128) & (
        np.linalg.norm(_chroma(rgb.astype(float)) - roof_chroma, axis=2) < 0.15
    )
    mask[wall_top:] = False
    _, top, _, bottom = _extent(mask)
    height = bottom - top

    def span(fraction):
        y = int(top + height * fraction)
        xs = np.flatnonzero(mask[y])
        _require(len(xs) > 0.2 * guide.width, "Incomplete roof span")
        inset = max(1, int(0.008 * (xs[-1] - xs[0])))
        return [xs[0] + inset, y], [xs[-1] - inset, y]

    a, b = span(0.17)
    d, c = span(0.89)
    ridge = span(0.07)
    roof = _rectify(rgb, np.array([a, b, c, d]))
    _require(ridge[1][0] - ridge[0][0] > 0.70 * (c[0] - d[0]), "Front is not a broad eave elevation")
    return roof


def _panel_bounds(image, wall_chroma):
    rgb = np.asarray(image.convert("RGB"), dtype=float)
    mask = np.asarray(image.convert("RGBA"))[:, :, 3] >= 128
    x0, y0, x1, y1 = _extent(mask)
    height = y1 - y0
    wall = mask & (np.linalg.norm(_chroma(rgb) - wall_chroma, axis=2) < 0.15) & (rgb.max(axis=2) > 33)
    band = wall.copy()
    band[: int(y0 + 0.55 * height)] = False
    band[int(y0 + 0.91 * height) :] = False
    ys = np.flatnonzero(band.any(axis=1))
    _require(len(ys) > 0.09 * height, "Missing rectangular wall")
    left = int(np.median(np.argmax(band[ys], axis=1)))
    right = int(np.median(mask.shape[1] - 1 - np.argmax(band[ys, ::-1], axis=1)))
    _require(right - left > 0.45 * (x1 - x0), "Wall is not a broad face")
    edge_cols = np.r_[
        np.linspace(left + 0.05 * (right - left), left + 0.15 * (right - left), 14),
        np.linspace(right - 0.15 * (right - left), right - 0.05 * (right - left), 14),
    ].astype(int)
    top = int(np.median(np.argmax(wall[:, edge_cols], axis=0)))
    bottom = int(np.median(mask.shape[0] - 1 - np.argmax(mask[::-1, edge_cols], axis=0)))
    _require(top > y0 + 0.07 * height and bottom - top > 0.45 * height, "Missing eave or lower edge")
    return np.array([left, top, right, bottom])


def _front_overhang(front_tex, side_frame, wall_chroma):
    """Look for a projecting ledge in profile and measure the matching front material."""
    x0, y0, x1, y1 = _panel_bounds(side_frame, wall_chroma)
    mask = np.asarray(side_frame)[:, :, 3] >= 128
    band = np.zeros_like(mask)
    band[int(y0 + 0.13 * (y1 - y0)) : int(y1 - 0.16 * (y1 - y0)), int(x1 + 0.035 * (x1 - x0)) :] = True
    exposed = mask & band
    if exposed.sum() < 0.001 * (x1 - x0) * (y1 - y0):
        return None
    color = np.median(np.asarray(side_frame)[:, :, :3][exposed], axis=0)
    rgb = front_tex.astype(float)
    near = (np.linalg.norm(rgb - color, axis=2) < 65) & (
        np.linalg.norm(_chroma(rgb) - wall_chroma, axis=2) > 0.12
    )
    near[: int(len(near) * 0.12)] = False
    near[int(len(near) * 0.86) :] = False
    labels, count = ndimage.label(ndimage.binary_closing(near, iterations=2))
    if not count:
        return None
    component = labels == (1 + np.bincount(labels.ravel())[1:].argmax())
    l, t, r, b = _extent(component)
    h, w = rgb.shape[:2]
    if not (0.18 * w < r - l < 0.99 * w and 0.026 * h < b - t < 0.40 * h):
        return None
    rows = np.flatnonzero(component.any(axis=1))
    widths = np.count_nonzero(component[rows], axis=1)
    wide = rows[widths > 0.94 * widths.max()]
    cut = int(np.clip(wide.max() + 1, t + 0.12 * (b - t), t + 0.48 * (b - t)))
    lower = component.copy()
    lower[:cut] = False
    lower_coords = np.flatnonzero(lower.any(axis=0))
    depth_fraction = (_extent(exposed)[2] - x1) / (x1 - x0)
    return {
        "upper": [l / w, t / h, (r + 1) / w, cut / h],
        "lower": [lower_coords.min() / w, cut / h, (lower_coords.max() + 1) / w, (b + 1) / h],
        "depth_fraction": float(depth_fraction),
        "color": np.median(rgb[component], axis=0),
    }


def _quad_box(bounds):
    l, t, r, b = bounds
    return np.array([[l, t], [r, t], [r, b], [l, b]], dtype=float)


def _fit_source_camera(points, pixels, image_size):
    """Normalized DLT from measured floor/eave corners and the visible gable peak."""
    center = points.mean(axis=0)
    span = np.ptp(points, axis=0).max()
    normal = np.column_stack(((points - center) / span, np.ones(len(points))))
    pixel_center = np.array(image_size) / 2
    scale = max(image_size)
    observations = (pixels - pixel_center) / scale
    design = []
    zeros = np.zeros(4)
    for xyz, (u, v) in zip(normal, observations):
        design.extend([np.r_[xyz, zeros, -u * xyz], np.r_[zeros, xyz, -v * xyz]])
    _, _, vectors = np.linalg.svd(design)
    camera = vectors[-1].reshape(3, 4)
    predicted = normal @ camera.T
    if np.median(predicted[:, 2]) < 0:
        camera = -camera
        predicted = -predicted
    _require(
        predicted[:, 2].min() > 0.05 * predicted[:, 2].max(), "Source camera intersects the building"
    )
    residual = predicted[:, :2] / predicted[:, 2:] - observations
    rms = float(np.sqrt((residual**2).sum(axis=1).mean()))
    _require(rms < 0.028, "Inconsistent architectural landmarks")
    world_to_normal = np.eye(4)
    world_to_normal[:3, :3] /= span
    world_to_normal[:3, 3] = -center / span
    normal_to_image = np.array([[scale, 0, pixel_center[0]], [0, scale, pixel_center[1]], [0, 0, 1]])
    return normal_to_image @ camera @ world_to_normal, rms


def paint_projected(triangles, uv, materials, textures, proj, faces, inv_w=None):
    frame = np.zeros((*faces.shape, 4), dtype=np.uint8)
    for idx in np.unique(faces[faces >= 0]):
        y, x = np.nonzero(faces == idx)
        tri = triangles[idx]
        a, b, c = proj[tri, :2].astype(float)
        matrix = np.stack((b - a, c - a), axis=1)
        coord = np.column_stack((x - a[0], y - a[1])) @ np.linalg.inv(matrix).T
        weights = np.column_stack((1 - coord.sum(axis=1), coord))
        if inv_w is not None:
            weights *= inv_w[tri]
            weights /= weights.sum(axis=1, keepdims=True)
        texcoord = weights @ uv[tri]
        tex = textures[materials[idx]]
        if tex.ndim == 1:
            color = tex
        else:
            color = _sample(
                tex, texcoord[:, 0] * (tex.shape[1] - 1), texcoord[:, 1] * (tex.shape[0] - 1)
            )
        frame[y, x, :3] = np.clip(color, 0, 255).astype(np.uint8)
        frame[y, x, 3] = 255
    return Image.fromarray(frame)


def _render(patches, size, mirrored, source_camera, image_size):
    vertices, uv, triangles, material_ids, textures = [], [], [], [], []
    for points, coords, texture in patches:
        start = len(vertices)
        vertices.extend(points)
        uv.extend(coords)
        for i in range(1, len(points) - 1):
            triangles.append((start, start + i, start + i + 1))
            material_ids.append(len(textures))
        textures.append(texture)
    vertices = np.array(vertices, dtype=float)
    if mirrored:
        vertices[:, 0] *= -1
    world = vertices
    scale = np.ptp(world, axis=0).max()
    vertices = (world - (world.min(axis=0) + world.max(axis=0)) / 2) / scale
    triangles = np.asarray(triangles, dtype=np.int32)
    uv = np.asarray(uv)
    materials = np.asarray(material_ids)
    output, cameras = {}, {}
    for role in (*CAMERAS, "concept_validation"):
        inv_w = None
        if role == "concept_validation":
            uvw = np.column_stack((world, np.ones(len(world)))) @ source_camera.T
            _require(uvw[:, 2].min() > 0.025 * uvw[:, 2].max(), "Invalid depth at the roof or ledge")
            inv_w = 1 / uvw[:, 2]
            scale_px = (size - 1) / (max(image_size) - 1)
            offset = (size - 1 - (np.array(image_size) - 1) * scale_px) / 2
            proj = np.column_stack((uvw[:, :2] * inv_w[:, None] * scale_px + offset, inv_w)).astype(
                np.float32
            )
            _, faces = _rasterize(proj, triangles, size)
        else:
            proj, _, faces, right, up, toward = _camera(vertices, triangles, *CAMERAS[role], size)
            cameras[role] = {
                "toward_camera": toward.tolist(),
                "right": right.tolist(),
                "up": up.tolist(),
            }
        output[role] = paint_projected(triangles, uv, materials, textures, proj, faces, inv_w)
    scene = describe(1, size, vertices, triangles)
    scene.update(uv=uv, material_ids=materials)
    scene.update({f"tex_{i}": tex for i, tex in enumerate(textures)})
    return output, cameras, scene


def _compare_concept(render, concept):
    """Use the source camera's fixed frame, without independently aligning the image boxes."""
    observed = concept.copy()
    observed.thumbnail(render.size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", render.size)
    canvas.paste(
        observed, ((render.width - observed.width) // 2, (render.height - observed.height) // 2)
    )
    a, b = np.asarray(render), np.asarray(canvas)
    ma, mb = a[:, :, 3] >= 128, b[:, :, 3] >= 128
    intersection = ma & mb
    iou = float(intersection.sum() / np.count_nonzero(ma | mb))
    color_mae = float(np.abs(a[intersection, :3].astype(float) - b[intersection, :3]).mean() / 255)
    return iou, color_mae


def render_facades(
    concept,
    anchor,
    inputs,
    remove_background,
    visible_side,
    size,
    preserve_legacy_structure=False,
    automatic_front=False,
):
    """Use one measured prism, roof and supported projections for all six cameras."""
    layout = inspect_facades(concept, visible_side)
    rgb = layout["rgb"]
    wall = layout["wall_chroma"]
    front_guide = remove_background(anchor).convert("RGBA")
    if visible_side == "right":
        front_guide = front_guide.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    side_texture, edge_correction = _level_horizontal_edges(_rectify(rgb, layout["side_quad"]))
    hidden_side = _plain_panel(side_texture, wall)
    from .facade_fittings import find_louver, mount_louver, observed_front, unpaint_fitting

    fitting = None if preserve_legacy_structure else find_louver(side_texture, wall)
    if fitting is not None:
        # Replace just the original oblique fitting and its cast shadow on the
        # wall. Its material and depth now live on separate camera-facing faces.
        side_texture = unpaint_fitting(side_texture, hidden_side, fitting, layout["roof_chroma"])
    guide_supported = True
    try:
        fg_bounds = _panel_bounds(front_guide, wall)
        front_texture = _rectify(np.asarray(front_guide)[:, :, :3], _quad_box(fg_bounds))
        roof_tex = _roof_face(front_guide, layout["roof_chroma"], fg_bounds[1])
        guide_span = fg_bounds[2] - fg_bounds[0]
        front_full = _extent(np.asarray(front_guide)[:, :, 3] >= 128)
        roof_x_ratio = (front_full[2] - front_full[0]) / guide_span
    except UnsupportedStructure:
        if not automatic_front or preserve_legacy_structure:
            raise
        # A predicted elevation may disagree with the observed wall and eave.
        # Sample the measured roof plane and validate the resulting source view.
        guide_supported = False
        front_texture = _rectify(rgb, layout["front_quad"])
        roof_tex = _rectify(rgb, layout["roof_quad"])
        roof_ok = np.linalg.norm(_chroma(roof_tex.astype(float)) - layout["roof_chroma"], axis=2) < 0.15
        _require(roof_ok.mean() > 0.72, "The roof material cannot be registered to the source")
        nearest = ndimage.distance_transform_edt(~roof_ok, return_distances=False, return_indices=True)
        roof_tex = roof_tex[nearest[0], nearest[1]]
        span = np.ptp(layout["front_quad"][:, 0])
        roof_x_ratio = abs(layout["roof_quad"][2, 0] - layout["roof_quad"][3, 0]) / span
    _, _, side_frame = _silhouette(inputs[visible_side], visible_side, remove_background)
    if visible_side == "right":
        side_frame = side_frame.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    try:
        ext = _front_overhang(front_texture, side_frame, wall) if guide_supported else None
        side_bounds = _panel_bounds(side_frame, wall)
        cap = np.asarray(side_frame)[:, :, 3] >= 128
        cap[int(side_bounds[1] + 0.07 * (side_bounds[3] - side_bounds[1])) :] = False
        cap_box = _extent(cap)
        roof_z_ratio = (cap_box[2] - cap_box[0]) / (side_bounds[2] - side_bounds[0])
    except UnsupportedStructure:
        if not automatic_front or preserve_legacy_structure:
            raise
        ext = None
        roof_z_ratio = roof_x_ratio
        guide_supported = False
    hidden_front = _plain_panel(front_texture, wall) if preserve_legacy_structure else None
    if not preserve_legacy_structure:
        # Roof overhang and uncertain silhouette edges may occlude the last
        # few texels at the side of the observed wall.
        front_quad = layout["front_quad"].copy()
        for left_edge, right_edge in ((0, 1), (3, 2)):
            inset = 0.016 * (front_quad[right_edge] - front_quad[left_edge])
            front_quad[left_edge] += inset
            front_quad[right_edge] -= inset
        observed = _rectify(rgb, front_quad)
        hidden_front = _plain_panel(observed, wall)
        assisted_profile = ext
        front_texture, ext = observed_front(observed, hidden_front, wall, assisted_profile)
        if ext is None and assisted_profile is not None:
            front_texture, ext = observed_front(observed, hidden_front, wall, None)
        _require(
            guide_supported or ext is not None, "Source lacks a verifiable primary opening and ledge"
        )

    w, h, d, r = layout["dimensions"]
    l, u = -w / 2, w / 2
    rear, fore = -d / 2, d / 2
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    patches = []

    def quad(points, texture, coords=unit):
        patches.append((points, coords, np.asarray(texture)))

    quad([[l, h, fore], [u, h, fore], [u, 0, fore], [l, 0, fore]], front_texture)
    quad([[u, h, rear], [l, h, rear], [l, 0, rear], [u, 0, rear]], hidden_front)
    quad([[l, h, rear], [l, h, fore], [l, 0, fore], [l, 0, rear]], side_texture)
    quad([[u, h, fore], [u, h, rear], [u, 0, rear], [u, 0, fore]], hidden_side)
    if fitting is not None:
        mount_louver(patches, fitting, l, h, d)
    # The gable and the lower wall lie in the same plane. Continue its mapping
    # above the eave and use vertical siding in areas hidden by the roof trim.
    n = side_texture.shape[0]
    yy, xx = np.mgrid[:n, :n] / (n - 1)
    v = (yy - 1) * r / h
    source_v = v + edge_correction * (v - 1) * (xx - 0.5)
    homography = ProjectiveTransform()
    _require(homography.estimate(unit, layout["side_quad"]), "No gable homography")
    xy = homography(np.column_stack((xx.ravel(), source_v.ravel())))
    gable = _sample(rgb, xy[:, 0], xy[:, 1]).reshape(n, n, 3)
    a, b, c = layout["side_quad"][0], layout["peak"], layout["side_quad"][1]
    bary = (xy - a) @ np.linalg.inv(np.stack((b - a, c - a), axis=1)).T
    seen = ((bary.min(axis=1) >= 0.012) & (bary.sum(axis=1) <= 0.98)).reshape(n, n)
    roof_pixels = seen & (
        np.linalg.norm(_chroma(gable.astype(float)) - layout["roof_chroma"], axis=2) < 0.15
    )
    border = seen & ~ndimage.binary_erosion(seen, iterations=3)
    seen &= ~ndimage.binary_propagation(roof_pixels & border, mask=roof_pixels)
    gable = np.where(seen[:, :, None], gable, hidden_side)
    if fitting is not None:
        # Projecting trim can cross the eave in the source camera.
        trim = np.mean(fitting.upper_face.reshape(-1, 3), axis=0)
        trim_pixels = np.linalg.norm(_chroma(gable.astype(float)) - _chroma(trim), axis=2) < 0.095
        gable = np.where(trim_pixels[:, :, None], hidden_side, gable)
        interior = seen & (yy > 0.24) & (yy < 0.86)
        clean = np.linalg.norm(_chroma(gable.astype(float)) - wall, axis=2) < 0.13
        if interior.any() and clean[interior].mean() > 0.94:
            # A plain gable shares the wall plane. Continue its measured siding
            # through the part hidden behind the overhanging roof in the artwork.
            gable = hidden_side
    quad([[l, h, rear], [l, h + r, 0], [l, h, fore]], gable, [[0, 1], [0.5, 0], [1, 1]])
    quad([[u, h, rear], [u, h + r, 0], [u, h, fore]], hidden_side, [[1, 0.3], [0.5, 0], [0, 0.3]])

    # Roof overhang is measured in each independent elevation.
    ex = w * np.clip((roof_x_ratio - 1) / 2, 0.012, 0.16)
    ez = d * np.clip((roof_z_ratio - 1) / 2, 0.015, 0.15)
    eave = h - r * ez / (d / 2)
    thickness = (h + r) * 0.039
    roof_edge = np.median(roof_tex[-20:].reshape(-1, 3), axis=0)
    # The apparent taper of the frontal guide is perspective. Parallel roof
    # verges use one physical width from ridge to eave.
    ridge_half = w / 2 + ex
    for sign in (-1, 1):
        z = sign * (d / 2 + ez)
        pts = [
            [-ridge_half, h + r + thickness, 0],
            [ridge_half, h + r + thickness, 0],
            [u + ex, eave + thickness, z],
            [l - ex, eave + thickness, z],
        ]
        quad(pts, roof_tex if sign == 1 else (roof_tex * 0.94).astype(np.uint8))
        below = [[x, y - thickness, z0] for x, y, z0 in pts]
        quad(below, roof_edge * 0.81)
        for i, j in ((1, 2), (2, 3), (3, 0)):
            quad([pts[i], pts[j], below[j], below[i]], roof_edge * (0.92 if i == 2 else 0.81))
    ridge = h + r + thickness
    cap_depth = 0.021 * d
    cap_top = ridge + 0.012 * h
    cap_points = [
        [-ridge_half, cap_top, -cap_depth],
        [ridge_half, cap_top, -cap_depth],
        [ridge_half, cap_top, cap_depth],
        [-ridge_half, cap_top, cap_depth],
    ]
    quad(cap_points, np.median(roof_tex[:15].reshape(-1, 3), axis=0))
    for i in range(4):
        a, b = cap_points[i], cap_points[(i + 1) % 4]
        quad([a, b, [b[0], ridge - 0.014 * h, b[2]], [a[0], ridge - 0.014 * h, a[2]]], roof_edge * 0.94)
    # A continuous colored base band is visible in both source facades. Extend
    # that material underneath and keep the inferred underside explicit in provenance.
    base = layout["plinth_rgb"]
    _require(np.linalg.norm(_chroma(base) - wall) > 0.12, "No distinct continuous base material")
    rim = 0.009 * min(w, d)
    rail = 0.035 * h
    floor_tex = front_texture[int(0.969 * len(front_texture)) : int(0.989 * len(front_texture)), 8:-8]
    floor_tex = (0.65 * floor_tex + 0.35 * base) * 0.90
    quad(
        [
            [l - rim, 0, rear - rim],
            [u + rim, 0, rear - rim],
            [u + rim, 0, fore + rim],
            [l - rim, 0, fore + rim],
        ],
        floor_tex,
    )
    corners = [
        [l - rim, fore + rim],
        [u + rim, fore + rim],
        [u + rim, rear - rim],
        [l - rim, rear - rim],
    ]
    for i, (ax, az) in enumerate(corners):
        bx, bz = corners[(i + 1) % 4]
        quad([[ax, rail, az], [bx, rail, bz], [bx, 0, bz], [ax, 0, az]], base)
    if ext:
        ledge_h = (ext["lower"][3] - ext["upper"][1]) * h
        depth = min(ext["depth_fraction"] * d, ledge_h * 0.78)
        for tier, (bounds, length) in enumerate(((ext["upper"], depth), (ext["lower"], depth * 0.86))):
            x0, y0, x1, y1 = bounds
            a, b = l + x0 * w, l + x1 * w
            top, bottom = h * (1 - y0), h * (1 - y1)
            end = fore + length
            pts = [[a, top, end], [b, top, end], [b, bottom, end], [a, bottom, end]]
            if "face_textures" in ext:
                quad(pts, ext["face_textures"][tier])
            else:
                quad(pts, front_texture, _quad_box(bounds))
            back = [[x, y, fore] for x, y, _ in pts]
            for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
                quad(
                    [pts[i], pts[j], back[j], back[i]],
                    ext["color"] * (0.86 if i == 2 else 0.95 if i in (1, 3) else 1),
                )
    xyz = np.array(
        [
            [l, 0, rear],
            [l, 0, fore],
            [u, 0, fore],
            [l, h, rear],
            [l, h, fore],
            [u, h, fore],
            [l, h + r, 0],
        ]
    )
    p = layout["side_quad"]
    q = layout["front_quad"]
    xy = np.array([p[3], p[2], q[2], p[0], p[1], q[1], layout["peak"]])
    if visible_side == "right":
        xyz[:, 0] *= -1
        xy[:, 0] = concept.width - 1 - xy[:, 0]
    source_camera, landmark_error = _fit_source_camera(xyz, xy, concept.size)
    output, cameras, scene = _render(
        patches, size, visible_side == "right", source_camera, concept.size
    )
    witness = output.pop("concept_validation")
    iou, error = _compare_concept(witness, concept)
    _require(iou >= 0.88 and error < 0.19, "Fitted surfaces do not reproduce the concept")
    import hashlib

    digest = hashlib.sha256(
        scene["vertices"].astype("<f4").tobytes() + scene["faces"].astype("<u4").tobytes()
    ).hexdigest()
    evidence = {
        "kind": "observed_gabled_facades",
        "visible_side": visible_side,
        "observed_source_polygons": {
            k: layout[k].tolist() for k in ("side_quad", "front_quad", "roof_quad")
        },
        "width_height_depth_rise": layout["dimensions"].tolist(),
        "front_ledge": ext is not None,
        "visible_front_material": (
            "front_guide" if preserve_legacy_structure else "original_concept_plane"
        ),
        "predicted_elevations_support_fit": bool(guide_supported),
        "side_horizontal_edge_correction": edge_correction,
        "raised_louver": (
            None
            if fitting is None
            else {
                "slats_observed": fitting.slat_count,
                "frame_center_u": fitting.center,
                "upper": list(fitting.upper),
                "lower": list(fitting.lower),
                "aperture": list(fitting.aperture),
                "jamb_width_u": fitting.jamb,
                "depth_fraction": fitting.relief,
            }
        ),
        "underside_material": "visible base band",
        "unseen_walls": "continuation of observed wall material",
        "source_yaw_degrees": (-1 if visible_side == "left" else 1) * layout["yaw"],
        "source_elevation_degrees": layout["elevation"],
        "surface_mesh_sha256": digest,
    }
    evidence.update(
        concept_rerender_mask_iou=iou,
        concept_rerender_rgb_mae=error,
        source_landmark_rms_fraction=landmark_error,
        source_camera=source_camera.tolist(),
    )
    return output, cameras, evidence, scene
