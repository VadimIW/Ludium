"""Static GLB input for UV painting. Material edits never round-trip the mesh through a renderer."""

import copy
import hashlib
import json
import struct

import numpy as np
from numba import njit
from trimesh.transformations import quaternion_matrix


DTYPES = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def node_matrix(node):
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=float).reshape(4, 4).T
    rotation = node.get("rotation", [0, 0, 0, 1])
    matrix = quaternion_matrix([rotation[3], *rotation[:3]])
    matrix[:3, :3] *= np.asarray(node.get("scale", [1, 1, 1]))
    matrix[:3, 3] = node.get("translation", [0, 0, 0])
    return matrix


@njit
def overlapping(a, b):
    # Separating-axis test for positive-area intersection. A shared UV edge is valid.
    for tri in (a, b):
        for i in range(3):
            e = tri[(i + 1) % 3] - tri[i]
            aa = a[:, 0] * e[1] - a[:, 1] * e[0]
            bb = b[:, 0] * e[1] - b[:, 1] * e[0]
            if min(aa.max(), bb.max()) - max(aa.min(), bb.min()) <= 2e-8 * np.sqrt(
                e @ e
            ):
                return False
    return True


def uv_problem(uv):
    if uv is None:
        return "missing UV0"
    if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
        return "UV0 is outside the unit square or non-finite"
    uv = uv.astype(np.float64)
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    if np.any(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 1e-13):
        return "degenerate UV0 triangles"
    bins = max(4, min(256, int(np.sqrt(len(uv)))))
    low, high = (uv.min(1) * bins).astype(int), (uv.max(1) * bins).astype(int)
    buckets = {}
    for i, ((x0, y0), (x1, y1)) in enumerate(zip(low, high)):
        seen = set()
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                bucket = buckets.setdefault((x, y), [])
                for j in bucket:
                    if j not in seen and overlapping(uv[i], uv[j]):
                        return "overlapping UV0 triangles"
                    seen.add(j)
                bucket.append(i)
    return None


class PaintGlb:
    def __init__(self, data):
        check(len(data) >= 28 and data[:4] == b"glTF", "Choose a binary glTF 2.0 mesh")
        _, version, size, n, kind = struct.unpack_from("<4sIII4s", data)
        check(
            version == 2 and size == len(data) and kind == b"JSON" and n <= size - 28,
            "Invalid GLB header",
        )
        self.doc = json.loads(data[20 : 20 + n])
        m, kind = struct.unpack_from("<I4s", data, 20 + n)
        check(kind == b"BIN\0" and 28 + n + m == size, "Invalid GLB binary chunk")
        self.bin = bytes(data[28 + n :])
        d = self.doc
        check(
            len(d.get("buffers", [])) == 1 and "uri" not in d["buffers"][0],
            "External geometry is unsupported",
        )
        check(
            all("bufferView" in im for im in d.get("images", [])),
            "Embed images in the GLB before painting",
        )
        check(
            not d.get("extensionsRequired"),
            "Decode required glTF extensions before painting",
        )
        check(
            not d.get("animations") and not d.get("skins"),
            "Choose a static mesh without animation or skinning",
        )
        self.parts = []
        used = set()
        nodes = d.get("nodes", [])

        def visit(index, parent, ancestors):
            check(
                index not in ancestors and len(ancestors) < 128,
                "Invalid GLB scene hierarchy",
            )
            node = nodes[index]
            world = parent @ node_matrix(node)
            check(
                np.isfinite(world).all() and abs(np.linalg.det(world[:3, :3])) > 1e-15,
                "Invalid node transform",
            )
            if "mesh" in node:
                mesh_id = node["mesh"]
                if mesh_id in used:
                    # Different physical instances need distinct regions on the shared atlas.
                    node["mesh"] = len(d["meshes"])
                    d["meshes"].append(copy.deepcopy(d["meshes"][mesh_id]))
                used.add(mesh_id)
                for prim in d["meshes"][node["mesh"]]["primitives"]:
                    attrs = prim["attributes"]
                    check(
                        prim.get("mode", 4) == 4 and not prim.get("targets"),
                        "Only static triangle primitives can be painted",
                    )
                    check(
                        "COLOR_0" not in attrs,
                        "COLOR_0 multiplies Base Color. Choose a version without vertex colors.",
                    )
                    mat = d["materials"][prim["material"]] if "material" in prim else {}
                    check(
                        mat.get("alphaMode", "OPAQUE") == "OPAQUE",
                        "Choose an opaque mesh",
                    )
                    points = self.array(attrs["POSITION"])
                    idx = (
                        self.array(prim["indices"]).reshape(-1)
                        if "indices" in prim
                        else np.arange(len(points))
                    )
                    check(
                        len(idx)
                        and len(idx) % 3 == 0
                        and idx.min() >= 0
                        and idx.max() < len(points),
                        "Invalid triangle indices",
                    )
                    vertices = points @ world[:3, :3].T + world[:3, 3]
                    self.parts.append(
                        (
                            prim,
                            vertices,
                            idx.reshape(-1, 3).astype(np.int32),
                            np.sign(np.linalg.det(world[:3, :3])),
                        )
                    )
            for child in node.get("children", []):
                visit(child, world, ancestors | {index})

        for root in d["scenes"][d.get("scene", 0)]["nodes"]:
            visit(root, np.eye(4), set())
        check(
            self.parts and sum(len(f) for _, _, f, _ in self.parts) <= 1_000_000,
            "Choose a mesh with 1 to 1,000,000 triangles",
        )

    def array(self, index):
        a = self.doc["accessors"][index]
        width, dt = WIDTHS[a["type"]], np.dtype(DTYPES[a["componentType"]])
        count = a["count"]
        check(0 < count <= 4_000_000, "Invalid mesh accessor size")

        def read(view_id, offset, rows, cols, dtype):
            v = self.doc["bufferViews"][view_id]
            stride = v.get("byteStride", dtype.itemsize * cols)
            check(
                offset >= 0
                and offset + (rows - 1) * stride + cols * dtype.itemsize
                <= v["byteLength"],
                "Invalid accessor bounds",
            )
            return np.ndarray(
                (rows, cols),
                dtype,
                self.bin,
                offset=v.get("byteOffset", 0) + offset,
                strides=(stride, dtype.itemsize),
            )

        out = (
            read(a["bufferView"], a.get("byteOffset", 0), count, width, dt)
            if "bufferView" in a
            else np.zeros((count, width), dt)
        )
        if "sparse" in a:
            s = a["sparse"]
            indices, values = s["indices"], s["values"]
            ids = read(
                indices["bufferView"],
                indices.get("byteOffset", 0),
                s["count"],
                1,
                np.dtype(DTYPES[indices["componentType"]]),
            ).ravel()
            check(ids.max() < count, "Invalid sparse accessor")
            out = out.copy()
            out[ids] = read(
                values["bufferView"], values.get("byteOffset", 0), len(ids), width, dt
            )
        return out

    def arrays(self):
        triangles = np.concatenate([v[f] for _, v, f, _ in self.parts])
        check(np.isfinite(triangles).all(), "Non-finite mesh positions")
        uv = []
        for prim, _, f, _ in self.parts:
            index = prim["attributes"].get("TEXCOORD_0")
            if index is None:
                return triangles, None
            coords = self.array(index)
            if self.doc["accessors"][index].get("normalized"):
                coords = coords / np.iinfo(coords.dtype).max
            uv.append(coords[f])
        return triangles, np.concatenate(uv)

    def append_view(self, payload, target=None):
        padding = (-len(self.bin)) % 4
        offset = len(self.bin) + padding
        self.bin = self.bin + bytes(padding) + payload
        entry = {"buffer": 0, "byteOffset": offset, "byteLength": len(payload)}
        if target:
            entry["target"] = target
        views = self.doc.setdefault("bufferViews", [])
        views.append(entry)
        return len(views) - 1

    def put_array(self, values, desc, target):
        arr = np.ascontiguousarray(values, dtype=DTYPES[desc["componentType"]])
        a = {k: desc[k] for k in ("type", "componentType", "normalized") if k in desc}
        a.update(count=len(arr), bufferView=self.append_view(arr.tobytes(), target))
        if "min" in desc or "max" in desc:
            a.update(
                min=arr.min(0).reshape(-1).tolist(), max=arr.max(0).reshape(-1).tolist()
            )
        accessors = self.doc["accessors"]
        accessors.append(a)
        return len(accessors) - 1

    def prepare_uv(self, size):
        triangles, uv = self.arrays()
        reason = uv_problem(uv)
        if not reason:
            return "existing"

        def uses_uv0(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if (
                        key.endswith("Texture")
                        and isinstance(item, dict)
                        and "index" in item
                    ):
                        transform = item.get("extensions", {}).get(
                            "KHR_texture_transform", {}
                        )
                        if transform.get("texCoord", item.get("texCoord", 0)) == 0:
                            return True
                    if uses_uv0(item):
                        return True
            return isinstance(value, list) and any(uses_uv0(v) for v in value)

        for prim, _, _, _ in self.parts:
            mat = self.doc["materials"][prim["material"]] if "material" in prim else {}
            check(
                not uses_uv0(mat),
                f"{reason}; existing maps depend on this UV set. Unwrap and transfer them first.",
            )
        import xatlas

        atlas = xatlas.Atlas()
        for _, v, f, _ in self.parts:
            atlas.add_mesh(v.astype(np.float32), f.astype(np.uint32))
        options = xatlas.PackOptions()
        options.resolution, options.padding = size, max(2, size // 256)
        atlas.generate(pack_options=options)
        check(atlas.atlas_count == 1, "The mesh could not fit in one UV atlas")
        for i, (prim, _, faces, _) in enumerate(self.parts):
            remap, idx, coords = atlas[i]
            check(
                np.array_equal(remap[idx], faces),
                "UV unwrapping changed triangle order or winding",
            )
            attrs = prim["attributes"]
            for key, index in list(attrs.items()):
                if key != "TEXCOORD_0":
                    attrs[key] = self.put_array(
                        self.array(index)[remap], self.doc["accessors"][index], 34962
                    )
            attrs["TEXCOORD_0"] = self.put_array(
                coords, {"type": "VEC2", "componentType": 5126}, 34962
            )
            prim["indices"] = self.put_array(
                idx.reshape(-1, 1), {"type": "SCALAR", "componentType": 5125}, 34963
            )
        return "unwrapped: " + reason

    def _replace_own_atlas(self, png):
        """A re-paint of our one-material prop can replace the final PNG in place in
        this *derived* container. Never overwrite shared images or authored maps."""
        d = self.doc
        if (
            len(d.get("images", [])) != 1
            or d.get("textures") != [{"source": 0}]
            or len(d.get("materials", [])) != 1
            or d.get("extensionsUsed")
        ):
            return False
        mat = d["materials"][0]
        pbr = mat.get("pbrMetallicRoughness", {})
        if (
            set(mat) - {"name", "pbrMetallicRoughness"}
            or mat.get("name") != "Painted surface"
            or set(pbr)
            - {
                "baseColorTexture",
                "baseColorFactor",
                "roughnessFactor",
                "metallicFactor",
            }
            or pbr.get("baseColorTexture") != {"index": 0, "texCoord": 0}
            or pbr.get("baseColorFactor") != [1, 1, 1, 1]
            or any(prim.get("material") != 0 for prim, *_ in self.parts)
        ):
            return False
        view_id = len(d["bufferViews"]) - 1
        if d["images"][0] != {
            "name": "Ludium Base Color",
            "bufferView": view_id,
            "mimeType": "image/png",
        }:
            return False
        view = d["bufferViews"][view_id]
        offset = view.get("byteOffset", 0)
        if (
            not 0 <= len(self.bin) - (offset + view["byteLength"]) <= 3
            or any(
                v.get("byteOffset", 0) + v["byteLength"] > offset
                for v in d["bufferViews"][:-1]
            )
            or any(
                a.get("bufferView") == view_id or a.get("sparse")
                for a in d["accessors"]
            )
        ):
            return False
        old = self.bin[offset : offset + 24]
        if (
            old[:8] != b"\x89PNG\r\n\x1a\n"
            or png[:8] != old[:8]
            or old[16:24] != png[16:24]
        ):
            return False
        self.bin = self.bin[:offset] + png
        view["byteLength"] = len(png)
        return True

    def texture(self, png):
        d = self.doc
        self.replaced_base_color = self._replace_own_atlas(png)
        if self.replaced_base_color:
            return self.encode()
        view = self.append_view(png)
        images = d.setdefault("images", [])
        images.append(
            {"name": "Ludium Base Color", "bufferView": view, "mimeType": "image/png"}
        )
        textures = d.setdefault("textures", [])
        textures.append({"source": len(images) - 1})
        materials = d.setdefault("materials", [])
        new = {}
        for prim, *_ in self.parts:
            source = prim.get("material")
            if source not in new:
                mat = (
                    copy.deepcopy(materials[source])
                    if source is not None
                    else {
                        "name": "Painted surface",
                        "pbrMetallicRoughness": {
                            "metallicFactor": 0.0,
                            "roughnessFactor": 0.8,
                        },
                    }
                )
                mat.setdefault("pbrMetallicRoughness", {}).update(
                    baseColorTexture={"index": len(textures) - 1, "texCoord": 0},
                    baseColorFactor=[1, 1, 1, 1],
                )
                new[source] = len(materials)
                materials.append(mat)
            prim["material"] = new[source]
        return self.encode()

    def encode(self):
        self.doc["buffers"][0]["byteLength"] = len(self.bin)
        header = json.dumps(self.doc, separators=(",", ":"), allow_nan=False).encode()
        header += b" " * ((-len(header)) % 4)
        data = self.bin + bytes((-len(self.bin)) % 4)
        return (
            struct.pack(
                "<4sIII4s",
                b"glTF",
                2,
                28 + len(header) + len(data),
                len(header),
                b"JSON",
            )
            + header
            + struct.pack("<I4s", len(data), b"BIN\0")
            + data
        )
