"""Fit one rigid orientation to all six masks, without deforming an existing surface."""
from itertools import permutations, product

import numpy as np
from scipy.spatial.transform import Rotation

from .multiview import VIEWS
from .multiview_refine import _mask_tile, axes_for
from .view_guides import _rasterize


def _proper_frames(basis):
    for order in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            candidate = basis[list(order)] * np.array(signs)[:, None]
            if np.linalg.det(candidate) > 0:
                yield candidate


def _principal_axes(vertices, faces):
    # Area weighting prevents a dense patch of detail from defining the whole frame.
    triangles = vertices[faces]
    weights = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                      triangles[:, 2] - triangles[:, 0]), axis=1)
    if not np.any(weights > 0):
        raise ValueError("Invalid area for camera registration")
    points = triangles.mean(axis=1)
    origin = np.average(points, axis=0, weights=weights)
    centered = points - origin
    _, axes = np.linalg.eigh((centered * weights[:, None]).T @ centered)
    return axes.T


def fit_orientation(mesh, frames, *, minimum_gain=.04, view_warnings=()):
    """Return a world-to-canonical rotation and diagnostics. Require support on every axis."""
    if set(frames) != set(VIEWS):
        raise ValueError("Expected the six registered views")
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    if not len(v) or not len(f) or not np.isfinite(v).all():
        raise ValueError("Invalid mesh for registration")
    v = v - (v.max(0) + v.min(0)) * .5
    radius = np.linalg.norm(v, axis=1).max()
    if radius <= 0:
        raise ValueError("Zero-size mesh")
    v = (v / radius).astype("f4")
    targets = {role: _mask_tile(np.asarray(frames[role].getchannel("A")) >= 128) for role in VIEWS}
    axes = {role: axes_for(role).astype("f4") for role in VIEWS}

    def evaluate(rotation):
        rotated = v @ rotation.astype("f4").T
        per_camera = {}
        for role in VIEWS:
            p = np.ascontiguousarray(rotated @ axes[role].T, dtype="f4")
            p[:, :2] = p[:, :2] * [89, -89] + 95.5
            mask = _mask_tile(_rasterize(p, f, 192)[1] >= 0)
            per_camera[role] = float((targets[role] & mask).sum() / (targets[role] | mask).sum())
        mean = float(np.mean(list(per_camera.values())))
        distance = Rotation.from_matrix(rotation).magnitude() / np.pi
        # A tiny tolerance keeps ambiguous symmetries close to the starting pose.
        score = mean - .02 * distance
        return score, mean, per_camera, rotation

    original = evaluate(np.eye(3))
    choices = [original]
    for basis in (np.eye(3), _principal_axes(v, f)):
        choices.extend(evaluate(r) for r in _proper_frames(basis))
    primary = max(choices, key=lambda x: x[0])
    for step in (15, 8, 4, 2):
        for axis in "yxz":
            pool = [primary]
            for sign in (-1, 1):
                rot = Rotation.from_euler(axis, sign * step, degrees=True).as_matrix()
                pool.append(evaluate(rot @ primary[3]))
            primary = max(pool, key=lambda x: x[0])
    gain = primary[1] - original[1]
    if view_warnings:
        reason = "unreliable_reference_views"
    elif gain < minimum_gain:
        reason = "insufficient_gain"
    elif min(primary[2].values()) < .5:
        reason = "inconsistent_axis"
    elif primary[3][1, 1] < np.cos(np.radians(5)) and original[1] >= .50:
        # A viable upright pose must not inherit the inclination of a noisy
        # view set. Only change the up axis if the original alignment failed.
        reason = "preserve_upright"
    else:
        reason = "accepted"
    accepted = reason == "accepted"
    chosen = primary if accepted else original
    report = dict(accepted=accepted, reason=reason, view_warnings=list(view_warnings),
                  native_mean=original[1], proposed_mean=primary[1],
                  applied_mean=chosen[1], by_camera=chosen[2], rotation=chosen[3].tolist(),
                  degrees=float(np.degrees(Rotation.from_matrix(chosen[3]).magnitude())))
    return chosen[3], report
