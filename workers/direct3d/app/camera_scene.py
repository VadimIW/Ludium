"""Versioned, immutable renderer inputs for one object and its six registered cameras."""

import io
import math
import zipfile

import numpy as np

from .view_guides import CAMERAS, _camera


ROLES = tuple(CAMERAS)
SCENE_LIMIT = 32 * 1024 * 1024
ARRAY_LIMIT = 160 * 1024 * 1024


def describe(kind, size, vertices, faces):
    return {
        "version": np.array([1], dtype=np.uint8),
        "kind": np.array([kind], dtype=np.uint8),
        "size": np.array([size], dtype=np.int32),
        "axes": np.asarray([CAMERAS[role] for role in ROLES], dtype=np.float64),
        "vertices": np.asarray(vertices),
        "faces": np.asarray(faces, dtype=np.int32),
    }


def encode(scene):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for key in sorted(scene):
            payload = io.BytesIO()
            np.lib.format.write_array(payload, np.asarray(scene[key]), allow_pickle=False)
            member = zipfile.ZipInfo(key + ".npy", (1980, 1, 1, 0, 0, 0))
            archive.writestr(
                member, payload.getbuffer(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=3
            )
    if out.tell() > SCENE_LIMIT:
        raise ValueError("The calibrated camera scene exceeds 32 MiB")
    return out.getvalue()


def _read_array(payload):
    stream = io.BytesIO(payload)
    version = np.lib.format.read_magic(stream)
    if version != (1, 0):
        raise ValueError("Unknown camera scene array format")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    if (
        len(shape) > 4
        or any(n < 0 for n in shape)
        or dtype.kind not in "iuf"
        or dtype.itemsize not in (1, 2, 4, 8)
        or math.prod(shape) * dtype.itemsize != len(payload) - stream.tell()
    ):
        raise ValueError("Invalid camera scene array dimensions")
    return np.frombuffer(payload, dtype=dtype, offset=stream.tell()).reshape(
        shape, order="F" if fortran else "C"
    )


def decode(data):
    if not 0 < len(data) <= SCENE_LIMIT:
        raise ValueError("Invalid camera scene size")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = archive.infolist()
        if (
            len(members) > 256
            or len({m.filename for m in members}) != len(members)
            or sum(m.file_size for m in members) > ARRAY_LIMIT
        ):
            raise ValueError("Invalid camera scene archive")
        scene = {}
        for m in members:
            if not m.filename.endswith(".npy") or not m.filename[:-4].replace("_", "").isalnum():
                raise ValueError("Invalid camera scene array name")
            scene[m.filename[:-4]] = _read_array(archive.read(m))
    for key in ("version", "size", "kind"):
        if key not in scene or scene[key].shape != (1,) or scene[key].dtype.kind not in "iu":
            raise ValueError("Missing camera scene header")
    if scene["version"][0] != 1 or not 64 <= scene["size"][0] <= 1024 or scene["kind"][0] not in (1, 2):
        raise ValueError("Unsupported camera scene")
    axes = scene.get("axes")
    if axes is None or not np.array_equal(axes, [CAMERAS[v] for v in ROLES]):
        raise ValueError("Invalid camera axes")
    vertices, faces = scene["vertices"], scene["faces"]
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not 3 <= len(vertices) <= 1_000_000
        or faces.ndim != 2
        or faces.shape[1] != 3
        or not 1 <= len(faces) <= 1_000_000
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= len(vertices)
        or not np.isfinite(vertices).all()
        or np.max(np.abs(vertices)) > 2
    ):
        raise ValueError("Invalid camera scene geometry")
    return scene


def render(data, role):
    if role not in ROLES:
        raise ValueError("Unknown camera role")
    scene = decode(data)
    if scene["kind"][0] == 2:
        from .object_views import render_registered_surface

        frames, _, _ = render_registered_surface(scene, (role,))
        return frames[role]
    from .planar_facades import paint_projected

    uv, materials = scene["uv"], scene["material_ids"]
    textures = [scene[f"tex_{i}"] for i in range(len([k for k in scene if k.startswith("tex_")]))]
    if (
        len(scene["faces"]) > 4096
        or uv.shape != (len(scene["vertices"]), 2)
        or materials.shape != (len(scene["faces"]),)
        or materials.dtype.kind not in "iu"
        or not len(textures)
        or materials.min() < 0
        or materials.max() >= len(textures)
        or not np.isfinite(uv).all()
    ):
        raise ValueError("Invalid surface materials")
    for tex in textures:
        if tex.shape != (3,) and not (
            tex.ndim == 3
            and tex.shape[2] == 3
            and 0 < min(tex.shape[:2])
            and max(tex.shape[:2]) <= 1536
        ):
            raise ValueError("Invalid surface texture")
    proj, _, visible, *_ = _camera(
        scene["vertices"], scene["faces"], *scene["axes"][ROLES.index(role)], int(scene["size"][0])
    )
    return paint_projected(scene["faces"], uv, materials, textures, proj, visible)
