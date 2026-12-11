"""Orthographic object views with observed surface colors reprojected from the concept."""

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from .camera_scene import describe
from .multiview import VIEWS, _silhouette, reconstruct
from .view_guides import CAMERAS, _camera


def _basis(yaw, elevation, roll=0):
    a, e, r = np.radians([yaw, elevation, roll])
    forward = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    right = np.array([np.cos(a), 0, -np.sin(a)])
    up = np.cross(forward, right)
    return forward, up * np.cos(r) + right * np.sin(r)


def _box(mask):
    y, x = np.nonzero(mask)
    if not len(x):
        raise ValueError("Camera guide has an empty outline")
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1])


def _fit(source, box, shape, nearest=False):
    crop = Image.fromarray(source).crop(tuple(box))
    return np.asarray(
        crop.resize(shape, Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR)
    )


def _camera_colors(points, pixels, role, settings):
    toward, up = CAMERAS[role]
    center = (np.array(settings["bbox_xyxy"][:2]) + settings["bbox_xyxy"][2:] - 1) / 2
    scale = settings["pixels_per_unit"]
    x = center[0] + (points @ np.cross(up, toward)) * scale
    y = center[1] - (points @ up) * scale
    return np.stack(
        [ndimage.map_coordinates(pixels[:, :, k], [y, x], order=1, mode="nearest") for k in range(3)],
        axis=1,
    )


def _concept_palette(rgb, mask):
    observed = rgb[mask][:: max(1, int(mask.sum()) // 20000)]
    quantized = Image.fromarray(observed.reshape(-1, 1, 3)).quantize(48)
    colors = np.array(quantized.getpalette(), dtype=float).reshape(-1, 3)
    used = np.unique(np.asarray(quantized))
    palette = colors[used]
    return cKDTree(palette), palette


def _interior_background(image, mask):
    """Keep only enclosed gaps supported by transparency or the studio backdrop."""
    enclosed = ndimage.binary_fill_holes(mask) & ~mask
    if "A" in image.getbands() and image.getchannel("A").getextrema()[0] < 128:
        return enclosed & (np.asarray(image.getchannel("A")) < 128)
    pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    background = np.median(border, axis=0)
    noise = np.percentile(np.max(abs(border - background), axis=1), 90)
    if noise > 24:
        return np.zeros_like(mask)
    return enclosed & (np.max(abs(pixels - background), axis=2) < max(18, noise + 8))


def _confirm_openings(concept, concept_mask, artwork, guide):
    """Use the concept as independent evidence before carving the frontal silhouette."""
    mask = np.asarray(guide.getchannel("A")) >= 128
    guide_box = guide.getchannel("A").point(lambda x: 255 if x >= 128 else 0).getbbox()
    if not guide_box or not concept_mask.any():
        return None
    gaps = _interior_background(artwork, mask)
    if not gaps.any():
        return None
    source = _interior_background(concept, concept_mask)
    x0, y0, x1, y1 = guide_box
    gaps = gaps[y0:y1, x0:x1]
    source = _fit(source.astype(np.uint8), _box(concept_mask), (x1 - x0, y1 - y0), True)
    labels, count = ndimage.label(gaps)
    area = np.bincount(labels.ravel(), minlength=count + 1)
    overlap = np.bincount(labels[source > 0], minlength=count + 1)
    confirmed = (area >= max(18, 0.002 * gaps.size)) & (overlap >= 0.42 * area)
    confirmed[0] = False
    return confirmed[labels] if confirmed.any() else None


def _recover_openings(inputs, openings, remove_background):
    """Clear only neutral background trapped inside a supported through-opening."""
    if openings is None:
        return {}
    labels, count = ndimage.label(openings)
    supported = np.ones(count + 1, dtype=bool)
    supported[0] = False
    candidates = {}
    for role in ("front", "back"):
        mask, box, frame = _silhouette(inputs[role], role, remove_background)
        x0, y0, x1, y1 = box.astype(int)
        template = labels if role == "front" else np.fliplr(labels)
        regions = np.zeros(mask.shape, dtype=np.int32)
        regions[y0:y1, x0:x1] = np.asarray(
            Image.fromarray(template).resize((x1 - x0, y1 - y0), Image.Resampling.NEAREST)
        )
        rgb = np.asarray(frame.convert("RGB"), dtype=np.int16)
        border = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        neutral = (np.ptp(rgb, axis=2) < 20) & (
            np.max(abs(rgb - np.median(border, axis=0)), axis=2) < 52
        )
        # A visible solid on either side vetoes this gap, independently of other gaps.
        area = np.bincount(regions.ravel(), minlength=count + 1)
        occupied = np.bincount(regions[mask & ~neutral], minlength=count + 1)
        supported &= (area >= 8) & (occupied <= 0.15 * area)
        candidates[role] = (frame, mask & neutral, regions)
    changed = {}
    for role, (frame, neutral, regions) in candidates.items():
        clear = supported[regions] & neutral
        if clear.any():
            rgba = np.array(frame)
            rgba[clear, 3] = 0
            inputs[role] = Image.fromarray(rgba)
            changed[role] = int(clear.sum())
    return changed


def _restore_observed_front(inputs, artwork, remove_background, *, guide=None):
    """Keep opaque features that match the studio background in a predicted view."""
    if guide is None:
        guide = remove_background(artwork).convert("RGBA")
    guide_box = guide.getchannel("A").point(lambda x: 255 if x >= 128 else 0).getbbox()
    if not guide_box:
        return {}
    restored = {}
    for role in ("front", "back"):
        mask, box, frame = _silhouette(inputs[role], role, remove_background)
        holes = ndimage.binary_fill_holes(mask) & ~mask
        if not holes.any():
            continue
        reference = guide.crop(guide_box)
        if role == "back":
            reference = reference.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        box = box.astype(int)
        reference = reference.resize(tuple(box[2:] - box[:2]), Image.Resampling.BILINEAR)
        aligned = Image.new("RGBA", frame.size)
        aligned.paste(reference, tuple(box[:2]))
        rgba = np.asarray(aligned)
        labels, count = ndimage.label(holes)
        areas = np.bincount(labels.ravel(), minlength=count + 1)
        evidence = np.bincount(labels[rgba[:, :, 3] >= 224], minlength=count + 1)
        accepted = (areas >= 8) & (evidence >= 0.90 * areas)
        accepted[0] = False
        repair = accepted[labels]
        if repair.any():
            fixed = np.array(frame)
            fixed[repair, :3] = rgba[repair, :3]
            fixed[repair, 3] = 255
            inputs[role] = Image.fromarray(fixed)
            restored[role] = int(repair.sum())
    return restored


def _fit_concept(mesh, rgb, masks, cameras, pixels, concept_box, source_pose):
    shape = (72, 72)
    observed_mask = _fit(masks.astype(np.uint8), concept_box, shape, True).astype(bool)
    observed_rgb = _fit(rgb, concept_box, shape).astype(float)
    centers = mesh.triangles_center
    face_colors = np.zeros((len(mesh.faces), 3))
    weights = np.zeros(len(mesh.faces))
    for role, settings in cameras.items():
        weight = np.maximum(0, mesh.face_normals @ CAMERAS[role][0]) ** 4
        face_colors += _camera_colors(centers, pixels[role], role, settings) * weight[:, None]
        weights += weight
    face_colors = (face_colors / np.maximum(weights[:, None], 1e-8)).clip(0, 255).astype(np.uint8)
    target_ratio = (concept_box[2] - concept_box[0]) / (concept_box[3] - concept_box[1])

    def evaluate(pose):
        direction, up = _basis(*pose)
        _, _, visible, *_ = _camera(mesh.vertices, mesh.faces, direction, up, 96)
        mask = visible >= 0
        box = _box(mask)
        projected = _fit(mask.astype(np.uint8), box, shape, True).astype(bool)
        common = projected & observed_mask
        iou = common.sum() / np.count_nonzero(projected | observed_mask)
        image = np.zeros((96, 96, 3), dtype=np.uint8)
        image[mask] = face_colors[visible[mask]]
        prediction = _fit(image, box, shape).astype(float)
        error = np.abs(prediction[common] - observed_rgb[common]).mean() / 255 if common.any() else 1
        ratio = (box[2] - box[0]) / (box[3] - box[1])
        return float(iou - 0.90 * error - 0.20 * abs(np.log(ratio / target_ratio))), float(iou)

    yaw_options = {
        "auto": (-95, -70, -48, -28, 0, 28, 48, 70, 95, 150, 180, -150),
        "three_quarter": (-52, -42, -32, 32, 42, 52),
        "front_left": (-52, -42, -32),
        "front_right": (32, 42, 52),
        "straight_on": (0,),
    }
    if source_pose not in yaw_options:
        raise ValueError("Invalid source camera pose")
    elevations = (-14, 0, 17, 32, 58) if source_pose == "auto" else (0, 10, 20, 30)
    if source_pose == "straight_on":
        elevations = (0,)
    poses = [(yaw, elev, 0) for yaw in yaw_options[source_pose] for elev in elevations]
    best = max(((evaluate(p), p) for p in poses), key=lambda item: item[0][0])
    (yaw, elev, _) = best[1]
    fine = [
        (yaw + dy, elev + de, roll) for dy in (-6, 0, 6) for de in (-5, 0, 5) for roll in (-5, 0, 5)
    ]
    if source_pose == "straight_on":
        return best
    return max([best, *((evaluate(p), p) for p in fine)], key=lambda item: item[0][0])


def object_views(
    images,
    concept,
    remove_background,
    size=512,
    source_pose="three_quarter",
    front_artwork=None,
    structure_kind="generic",
    scene_out=None,
    preserve_legacy_structure=False,
    automatic_front=False,
    recover_openings=False,
):
    if structure_kind not in ("generic", "building"):
        raise ValueError("Unknown building projection option")
    # CRM's underside has the opposite in-plane basis from the other Ludium cameras.
    inputs = dict(images)
    inputs["bottom"] = inputs["bottom"].transpose(Image.Transpose.ROTATE_180)
    restored, cleared = {}, {}
    if front_artwork is not None:
        guide = remove_background(front_artwork).convert("RGBA")
        restored = _restore_observed_front(inputs, front_artwork, remove_background, guide=guide)
    source = concept
    concept = remove_background(concept).convert("RGBA")
    rgba = np.asarray(concept)
    mask = rgba[:, :, 3] >= 128
    concept_box = _box(mask)
    if recover_openings and front_artwork is not None:
        openings = _confirm_openings(source, mask, front_artwork, guide)
        cleared = _recover_openings(inputs, openings, remove_background)
    mesh, _, info = reconstruct(inputs, remove_background, grid_size=100)
    cameras = info["view_calibration"]
    pixels = {role: np.asarray(im.convert("RGB")) for role, im in inputs.items()}
    coarse, _, _ = reconstruct(inputs, remove_background, grid_size=42)
    (score, iou), pose = _fit_concept(
        coarse, rgba[:, :, :3], mask, cameras, pixels, concept_box, source_pose
    )
    metadata = {
        "source_pose": source_pose,
        "concept_pose_degrees": list(pose),
        "concept_pose_mask_iou": iou,
        "concept_pose_score": score,
        "coarse_geometry_sha256": info["coarse_geometry_sha256"],
        "structure_kind": structure_kind,
        "projection_revision": "4",
        "camera_basis": "ludium_orthographic_v2",
        "camera_guide_source": "front_conditioned_crm",
        "projection": "orthographic",
        "frame_size": size,
        "pixels_per_unit": size * 0.76,
        "image_center": [(size - 1) / 2, (size - 1) / 2],
        "restored_front_mask_pixels": restored,
    }
    if recover_openings:
        metadata.update(opening_recovery_revision=1, recovered_opening_pixels=cleared)
    use_source_measurements = (
        automatic_front and source_pose in ("auto", "three_quarter") and not preserve_legacy_structure
    )
    if (
        structure_kind == "building"
        and front_artwork is not None
        and (22 <= abs(pose[0]) <= 66 or use_source_measurements)
    ):
        from .planar_facades import UnsupportedStructure, render_facades

        preferred = "left" if pose[0] < 0 else "right"
        sides = (
            (preferred,)
            if source_pose in ("front_left", "front_right")
            else (preferred, "right" if preferred == "left" else "left")
        )
        for side in sides:
            try:
                frames, calibrated, evidence, scene = render_facades(
                    concept,
                    front_artwork,
                    inputs,
                    remove_background,
                    side,
                    size,
                    preserve_legacy_structure,
                    automatic_front,
                )
            except UnsupportedStructure as exc:
                metadata["structure"] = {"kind": "silhouette_proxy", "reason": str(exc)}
            else:
                metadata.update(
                    output_cameras=calibrated,
                    structure=evidence,
                    camera_guide_source="observed_planar_facades_and_front_guide",
                )
                if scene_out is not None:
                    scene_out.update(scene)
                return frames, metadata
    normals = np.asarray(mesh.vertex_normals)[mesh.faces].mean(axis=1)
    normals /= np.maximum(1e-8, np.linalg.norm(normals, axis=1, keepdims=True))
    scene = describe(2, size, mesh.vertices, mesh.faces)
    scene.update(
        normals=normals,
        concept=rgba,
        pose=np.asarray(pose),
        iou=np.array([iou]),
        boxes=np.asarray([cameras[k]["bbox_xyxy"] for k in VIEWS]),
        scales=np.asarray([cameras[k]["pixels_per_unit"] for k in VIEWS]),
    )
    scene.update({f"image_{k}": v for k, v in pixels.items()})
    if scene_out is not None:
        scene_out.update(scene)
    output, output_cameras, coverage = render_registered_surface(scene, VIEWS)
    metadata.update(output_cameras=output_cameras, concept_projection_weight=coverage)
    return output, metadata


def _projection_agreement(base, observed):
    """Keep contrast from the predicted face when the source lands on a different material."""
    distance = np.max(np.abs(base.astype(float) - observed.astype(float)), axis=1)
    fraction = np.clip((distance - 24) / 56, 0, 1)
    return 1 - fraction * fraction * (3 - 2 * fraction)


def render_registered_surface(scene, roles):
    vertices, triangles = scene["vertices"], scene["faces"]
    size = int(scene["size"][0])
    normals = scene["normals"]
    rgba = scene["concept"]
    if (
        normals.shape != (len(triangles), 3)
        or rgba.ndim != 3
        or rgba.shape[2] != 4
        or max(rgba.shape[:2]) > 1536
        or scene["boxes"].shape != (6, 4)
        or scene["scales"].shape != (6,)
        or scene["pose"].shape != (3,)
        or scene["iou"].shape != (1,)
        or rgba.dtype != np.uint8
    ):
        raise ValueError("Invalid registered surface data")
    mask = rgba[:, :, 3] >= 128
    concept_box = _box(mask)
    pose = scene["pose"]
    iou = float(scene["iou"][0])
    cameras = {
        k: {"bbox_xyxy": scene["boxes"][i], "pixels_per_unit": scene["scales"][i]}
        for i, k in enumerate(VIEWS)
    }
    pixels = {k: scene[f"image_{k}"] for k in roles}
    if any(
        v.ndim != 3 or v.shape[2] != 3 or v.dtype != np.uint8 or max(v.shape[:2]) > 1536
        for v in pixels.values()
    ):
        raise ValueError("Invalid camera projection input")
    tree, palette = _concept_palette(rgba[:, :, :3], mask)
    forward, up = _basis(*pose)
    _, source_z, source_faces, right, vertical, forward = _camera(
        vertices, triangles, forward, up, size
    )
    source_box = _box(source_faces >= 0)
    source_size = source_box[2:] - source_box[:2]
    mapping = (concept_box[2:] - concept_box[:2]) / source_size
    colors = rgba[:, :, :3]
    cusp = ndimage.distance_transform_edt(mask)
    output, coverage = {}, {}
    output_cameras = {}
    for role in roles:
        _, depth, faces, horizontal, ver, toward = _camera(
            vertices, triangles, *scene["axes"][VIEWS.index(role)], size
        )
        output_cameras[role] = {
            "toward_camera": toward.tolist(),
            "right": horizontal.tolist(),
            "up": ver.tolist(),
        }
        yy, xx = np.nonzero(faces >= 0)
        origin = (size - 1) / 2
        p = (
            ((xx - origin) / (size * 0.76))[:, None] * horizontal
            - ((yy - origin) / (size * 0.76))[:, None] * ver
            + depth[yy, xx, None] * toward
        )
        base = _camera_colors(p, pixels[role], role, cameras[role])
        distance, index = tree.query(base)
        amount = np.clip((distance - 45) / 45, 0, 1)[:, None]
        base = base * (1 - amount) + palette[index] * amount
        u = origin + (p @ right) * size * 0.76
        v = origin - (p @ vertical) * size * 0.76
        x = concept_box[0] + (u - source_box[0]) * mapping[0]
        y = concept_box[1] + (v - source_box[1]) * mapping[1]
        observed = np.stack(
            [
                ndimage.map_coordinates(colors[:, :, c], [y, x], order=1, mode="nearest")
                for c in range(3)
            ],
            axis=1,
        )
        occlusion = (
            source_z[
                np.clip(np.rint(v).astype(int), 0, size - 1),
                np.clip(np.rint(u).astype(int), 0, size - 1),
            ]
            - p @ forward
        )
        visibility = np.clip((0.025 - np.maximum(0, occlusion)) / 0.019, 0, 1)
        incidence = np.clip((normals[faces[yy, xx]] @ forward - 0.12) / 0.40, 0, 1)
        inside = np.clip(ndimage.map_coordinates(cusp, [y, x], order=1, mode="constant") / 4, 0, 1)
        strength = visibility * incidence * inside * np.clip((iou - 0.50) / 0.25, 0, 1)
        # This opt-in flag travels with an experimental hybrid snapshot. Old
        # scenes must remain pixel-identical when a single camera is replayed.
        if "color_guard_revision" in scene:
            if np.array_equal(scene["color_guard_revision"], [1]):
                strength *= _projection_agreement(base, observed)
            elif np.array_equal(scene["color_guard_revision"], [2]):
                # Suppress the whole conflicting edge, including the narrow ring
                # where the projected mark happens to share a few base colours.
                agreement = np.ones(faces.shape, dtype=np.float32)
                agreement[yy, xx] = _projection_agreement(base, observed)
                radius = max(1, round(size / 128))
                strength *= ndimage.minimum_filter(agreement, size=2 * radius + 1)[yy, xx]
            else:
                raise ValueError("Unsupported projection color guard revision")
        # Front geometry and feature placement come from the frontal anchor. A
        # three-quarter concept adds most information to adjacent, visible faces.
        if role == "front":
            strength *= 0.12
        elif role in ("top", "bottom"):
            strength *= abs(forward[1])
        final = np.zeros((size, size, 4), dtype=np.uint8)
        final[yy, xx, :3] = (
            np.rint(base * (1 - strength[:, None]) + observed * strength[:, None])
            .clip(0, 255)
            .astype(np.uint8)
        )
        final[yy, xx, 3] = 255
        output[role] = Image.fromarray(final)
        coverage[role] = float(strength.mean())
    return output, output_cameras, coverage
