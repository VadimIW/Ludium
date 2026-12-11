"""Reconstruct an aligned coarse mesh from six labelled orthographic silhouettes."""

import hashlib

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes
import trimesh

from .view_guides import CAMERAS


VIEWS = ("front", "back", "left", "right", "top", "bottom")
GRID_SIZE = 128


def _silhouette(image, name, remove_background):
    rgba = image.convert("RGBA")
    pixels = np.asarray(rgba)
    if pixels[:, :, 3].min() < 128:
        mask = pixels[:, :, 3] >= 128
    else:
        rgb = pixels[:, :, :3].astype(np.int16)
        edge = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        background = np.median(edge, axis=0)
        variation = np.max(np.abs(edge - background), axis=1)
        # Both supplied reference workers use flat studio backgrounds. Preserve
        # enclosed spaces (such as the inside of a handle) when extracting them.
        if np.percentile(variation, 95) <= 16:
            mask = np.max(np.abs(rgb - background), axis=2) > max(10, np.percentile(variation, 95) + 6)
        else:
            rgba = remove_background(image)
            mask = np.asarray(rgba.getchannel("A")) >= 128
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= max(3, round(mask.sum() * 0.0004))
    keep[0] = False
    mask = keep[labels]
    ys, xs = np.nonzero(mask)
    if len(xs) < 16 or mask.mean() > 0.95:
        raise ValueError(f"{name} view has no usable object silhouette")
    box = np.array([xs.min(), ys.min(), xs.max()+1, ys.max()+1], dtype=np.float64)
    rgba.putalpha(Image.fromarray(mask.astype(np.uint8)*255))
    return mask, box, rgba


def reconstruct(images, remove_background, grid_size=GRID_SIZE):
    """Intersect all six silhouette distance fields in one right-handed glTF frame.

    The generative cameras may center or zoom independently. Fit one set of X/Y/Z
    proportions from all bounding-box aspect ratios, then estimate one isotropic
    pixel scale per camera. No previously generated mesh is an input.
    """
    if set(images) != set(VIEWS):
        raise ValueError("Geometry reconstruction needs front, back, left, right, top and bottom views")
    masks, boxes, axes = {}, {}, {}
    observations, equations = [], []
    front = None
    for name in VIEWS:
        mask, box, rgba = _silhouette(images[name], name, remove_background)
        masks[name], boxes[name] = mask, box
        if name == "front":
            front = rgba
        toward, up = CAMERAS[name]
        right = np.cross(up, toward)
        horizontal, vertical = int(np.argmax(np.abs(right))), int(np.argmax(np.abs(up)))
        axes[name] = (horizontal, int(right[horizontal]), vertical, int(up[vertical]))
        row = np.zeros(3)
        row[horizontal], row[vertical] = 1, -1
        equations.append(row)
        observations.append(np.log((box[2] - box[0]) / (box[3] - box[1])))
    # Log ratios determine shape up to one global scale. The mean log-extent fixes that scale.
    extents = np.exp(np.linalg.lstsq([*equations, [1,1,1]], [*observations, 0], rcond=None)[0])
    extents /= extents.max()
    spacing = 1.16 / (grid_size - 1)
    coordinates = np.linspace(-0.58, 0.58, grid_size, dtype=np.float32)
    field = np.full((grid_size,)*3, np.inf, dtype=np.float32)
    calibration = {}
    for name in VIEWS:
        mask, box = masks[name], boxes[name]
        width, height = box[2:] - box[:2]
        h, hs, v, vs = axes[name]
        scale = np.sqrt(width * height / (extents[h] * extents[v]))
        center = (box[:2] + box[2:] - 1) / 2
        u = center[0] + hs * coordinates * scale
        y = center[1] - vs * coordinates * scale
        grid_u, grid_y = np.meshgrid(u, y, indexing="ij")
        distance = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
        signed = ndimage.map_coordinates(distance, [grid_y, grid_u], order=1, mode="constant",
                                         cval=-max(mask.shape)).astype(np.float32) / scale
        texture_axes = [h, v, 3-h-v]
        plane = np.transpose(signed[:, :, None], np.argsort(texture_axes))
        # Half a voxel tolerates quantization at thin silhouette boundaries.
        np.minimum(field, plane + 0.5*spacing, out=field)
        calibration[name] = {"bbox_xyxy":box.astype(int).tolist(),"pixels_per_unit":float(scale),
                             "mask_pixels":int(mask.sum())}
    field = ndimage.gaussian_filter(field, sigma=0.55)
    for axis in range(3):
        boundary = np.swapaxes(field, 0, axis)
        boundary[0] = boundary[-1] = -spacing
    if field.max() <= 0:
        raise ValueError("The six aligned silhouettes have no common volume")
    occupied = field > 0
    for name in VIEWS:
        h, hs, v, vs = axes[name]
        projection = np.transpose(occupied, [h, v, 3-h-v]).any(axis=2)
        mask, box = masks[name], boxes[name]
        scale = calibration[name]["pixels_per_unit"]
        center = (box[:2] + box[2:] - 1) / 2
        xx = ((np.arange(mask.shape[1])-center[0])/(hs*scale)+0.58)/spacing
        yy = ((np.arange(mask.shape[0])-center[1])/(-vs*scale)+0.58)/spacing
        gx, gy = np.meshgrid(xx, yy)
        observed = ndimage.map_coordinates(projection.astype(np.uint8), [gx,gy], order=0,
                                          mode="constant", cval=0).astype(bool)
        calibration[name]["coarse_mask_iou"] = float(np.count_nonzero(mask & observed) / np.count_nonzero(mask | observed))
    verts, faces, _, _ = marching_cubes(field, level=0, spacing=(spacing,)*3, allow_degenerate=False)
    mesh = trimesh.Trimesh(verts - 0.58, faces, process=True)
    if mesh.is_empty or not np.isfinite(mesh.vertices).all():
        raise ValueError("The multiview surface extraction produced no finite triangles")
    mesh.fix_normals(multibody=True)
    digest = hashlib.sha256(np.ascontiguousarray(mesh.vertices, dtype="<f4").tobytes() +
                            np.ascontiguousarray(mesh.faces, dtype="<u4").tobytes()).hexdigest()
    metadata = {"coarse_geometry_sha256":digest,"coarse_triangles":len(mesh.faces),
                "coarse_grid":grid_size,"coarse_extents_xyz":extents.tolist(),
                "view_calibration":calibration}
    return mesh, front, metadata
