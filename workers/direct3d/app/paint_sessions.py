"""Persistent, version-bound paint drafts. The geometry worker only uses CPU on these routes."""

import io
import json
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

import numpy as np
from fastapi import APIRouter, Body, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.spatial import cKDTree

from . import mesh_paint
from .paint_glb import check, sha


router = APIRouter(prefix="/paint")
ROOT = Path(os.environ.get("OUTPUT_DIR", "/outputs")) / "paint-drafts"
LIMIT = 64 * 1024 * 1024


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def locked(key, create=False):
    import fcntl

    folder = ROOT / str(key)
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    if not folder.is_dir():
        raise HTTPException(404, "Paint session not found")
    with (folder / "lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield folder
        except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc


def state(folder):
    if not (folder / "manifest.json").is_file():
        raise HTTPException(404, "Paint session was not prepared")
    return read(folder / "manifest.json")


def store(folder, m):
    m["updated_at"] = time.time()
    mesh_paint.json_file(folder / "manifest.json", m)
    return m


def inherit_reviewed_frames(folder, m, *, reuse_published=False):
    # A UV-only derivative has a new GLB hash, but exactly the same cameras and artwork.
    matches = []
    for path in ROOT.glob("*/manifest.json"):
        previous = read(path)
        same_style = previous["prompt"] == m["prompt"] and previous.get(
            "view_references", {}
        ) == m.get("view_references", {})
        # A CPU repaint can reuse the raw observations that actually produced its
        # immediate parent. New reference evidence is applied during projection.
        direct_parent = (
            reuse_published
            and previous["status"] == "published"
            and previous.get("published_version_id") == m["mesh_version_id"]
            and (previous.get("report") or {}).get("textured_glb_sha256")
            == m["source_glb_sha256"]
        )
        if (
            previous["id"] != m["id"]
            and previous["mesh_version_id"] != m["mesh_version_id"]
            and previous["status"] != "cancelled"
            and (same_style or direct_parent)
            and all(
                previous.get(k) == m.get(k)
                for k in (
                    "asset_id",
                    "camera_cache_key",
                    "concept_sha256",
                    "preset_revision",
                )
            )
        ):
            matches.append((direct_parent, previous))
    if not matches:
        return
    _, old = max(matches, key=lambda item: (item[0], item[1]["updated_at"]))
    for v, source in zip(m["views"], old["views"]):
        if (
            source["id"] != v["id"]
            or source["hashes"] != v["hashes"]
            or source["style_status"] != "accepted"
        ):
            continue
        image = ROOT / old["id"] / source["styled"]
        if (
            not image.is_file()
            or mesh_paint.file_hash(image) != source["styled_sha256"]
        ):
            continue
        shutil.copyfile(image, folder / source["styled"])
        for field in (
            "styled",
            "styled_sha256",
            "seed",
            "style_model_revision",
            "metrics",
            "active_attempt",
            "style_status",
        ):
            v[field] = source[field]
        v["attempts"] = [dict(source["attempts"][-1], inherited_from_session=old["id"])]


def _read_artwork(upload, expected):
    data = upload.file.read(20 * 1024 * 1024 + 1)
    check(
        0 < len(data) <= 20 * 1024 * 1024 and sha(data) == expected,
        "The supplied material reference does not match the approved image",
    )
    with Image.open(io.BytesIO(data)) as im:
        check(
            max(im.size) <= 8192 and im.width * im.height <= 32_000_000,
            "Material reference is too large",
        )
        im.verify()
    return data


def _stored_reference(path, expected):
    check(
        mesh_paint.file_hash(path) == expected,
        "The approved material reference changed",
    )
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        image.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
        return image


def project_preview(folder, m, images):
    name = "preview-" + uuid4().hex
    staging = Path(tempfile.mkdtemp(dir=folder))
    try:
        for file in ("geometry.json", "prepared.glb"):
            os.link(folder / file, staging / file)
        for v in m["views"]:
            role = v["id"]
            (staging / role).mkdir()
            for file in v["hashes"]:
                os.link(folder / role / file, staging / role / file)
        reference = None
        if m.get("style_reference"):
            reference = _stored_reference(
                folder / "style-reference.img", m["concept_sha256"]
            )
        camera_refs = {
            role: _stored_reference(folder / role / "approved.img", meta["sha256"])
            for role, meta in m.get("view_references", {}).items()
            if role in images
        }
        report = mesh_paint.project(
            staging,
            read(staging / "geometry.json"),
            images,
            check_painted_foreground=True,
            concept=reference,
            camera_references=camera_refs,
        )
        staging.rename(folder / name)
        return name, report
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def review_metrics(folder, rec, image):
    size = rec["width"]
    check(
        image.size == (size, rec["height"]),
        "Styled frame dimensions differ from the calibrated camera",
    )
    raw = np.asarray(image.convert("RGB"), dtype=float)
    mask = np.asarray(Image.open(folder / rec["mask"])) > 0
    guide = np.asarray(Image.open(folder / rec["guide"]).convert("RGB"), dtype=float)
    check(mask.any(), "This view has no visible surface")
    change = float(np.mean(np.abs(raw[mask] - guide[mask])))
    colored = mesh_paint.styled_foreground(image)
    iou = np.count_nonzero(mask & colored) / max(1, np.count_nonzero(mask | colored))
    # Check occluder boundaries inside the silhouette separately from the outer contour.
    depth = np.load(folder / rec["depth"], allow_pickle=False)
    inner = ndimage.binary_erosion(mask, iterations=3)
    depth_step = (
        ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3)
    ) > max(0.016, 5 / size)
    structure = inner & depth_step
    edges = (
        np.max(
            np.maximum(
                np.abs(ndimage.sobel(raw, axis=0)), np.abs(ndimage.sobel(raw, axis=1))
            ),
            axis=2,
        )
        > 76
    )
    distances = ndimage.distance_transform_edt(~edges)
    edge_support = (
        float((distances[structure] <= max(2, size * 0.008)).mean())
        if structure.sum() > size * 0.18
        else None
    )
    reasons = []
    if iou < 0.83:
        reasons.append(f"Silhouette IoU {iou:.3f} is below 0.83")
    if change < 2:
        reasons.append(
            "The worker returned the neutral guide without a meaningful edit"
        )
    if edge_support is not None and edge_support < 0.55:
        reasons.append(
            f"Only {edge_support:.0%} of internal depth edges agree with the styled frame"
        )
    return {
        "silhouette_iou": float(iou),
        "internal_edge_support": edge_support,
        "mean_rgb_edit": change,
        "reasons": reasons,
    }


@router.post("/{key}/prepare")
def prepare(
    key: UUID,
    mesh: UploadFile = File(...),
    mesh_version_id: UUID = Form(...),
    asset_id: UUID = Form(...),
    atlas_size: int = Form(1024),
    prompt: str = Form(""),
    concept_id: str = Form(""),
    concept_sha256: str = Form(""),
    triangle_budget: int = Form(0),
    concept: UploadFile | None = File(default=None),
    view_set_id: UUID | None = Form(default=None),
    view_references: str = Form(""),
    camera_references: list[UploadFile] | None = File(default=None),
    reuse_published: bool = Form(False),
):
    with locked(key, create=True) as folder:
        glb = mesh.file.read(LIMIT + 1)
        check(
            0 < len(glb) <= LIMIT and len(prompt) <= 1800,
            "Invalid mesh size or style length",
        )
        artwork = (
            _read_artwork(concept, concept_sha256) if concept is not None else None
        )
        metadata = {}
        camera_bytes = {}
        if view_set_id or view_references or camera_references:
            uploads = camera_references or []
            metadata = json.loads(view_references or "{}")
            check(
                artwork is not None
                and view_set_id
                and isinstance(metadata, dict)
                and set(metadata) == set(mesh_paint.ORDER)
                and len(uploads) == len(metadata)
                and {u.filename for u in uploads} == set(metadata),
                "Provide one complete set of approved camera references",
            )
            reference_ids = set()
            for upload in uploads:
                role = upload.filename
                entry = metadata[role]
                check(
                    isinstance(entry, dict) and isinstance(entry.get("id"), str),
                    "Missing approved view identity",
                )
                reference_ids.add(UUID(entry["id"]))
                camera_bytes[role] = _read_artwork(upload, entry["sha256"])
            check(
                len(reference_ids) == len(metadata),
                "Each camera must have a distinct reference",
            )
        if (folder / "manifest.json").exists():
            old = state(folder)
            check(
                old["source_glb_sha256"] == sha(glb)
                and old["mesh_version_id"] == str(mesh_version_id)
                and old["asset_id"] == str(asset_id)
                and old["atlas_size"] == atlas_size
                and old["prompt"] == prompt
                and old["concept_sha256"] == (concept_sha256 or None),
                "Session already bound to another source or appearance",
            )
            if metadata and old.get("view_references"):
                check(
                    old["view_references"] == metadata
                    and old.get("view_set_id") == str(view_set_id),
                    "This draft is bound to another approved view set",
                )
            attach_views = metadata and not old.get("view_references")
            attach_concept = artwork is not None and not old.get("style_reference")
            if old["status"] in ("review", "preview") and (
                attach_concept or attach_views
            ):
                if attach_views:
                    for role, data in camera_bytes.items():
                        (folder / role / "approved.img").write_bytes(data)
                    old.update(view_set_id=str(view_set_id), view_references=metadata)
                if attach_concept:
                    (folder / "style-reference.img").write_bytes(artwork)
                    old["style_reference"] = True
                invalidate(old)
                return store(folder, old)
            return old
        if triangle_budget:
            from .paint_glb import PaintGlb

            count = sum(len(f) for _, _, f, _ in PaintGlb(glb).parts)
            check(
                count <= triangle_budget,
                f"This version has {count} triangles; prepare a derivative within the asset budget of {triangle_budget} first",
            )
        m = mesh_paint.prepare(
            folder,
            glb,
            str(mesh_version_id),
            atlas_size=atlas_size,
            cache=ROOT / "cameras",
        )
        if artwork is not None:
            (folder / "style-reference.img").write_bytes(artwork)
        for role, data in camera_bytes.items():
            (folder / role / "approved.img").write_bytes(data)
        m.update(
            id=str(key),
            asset_id=str(asset_id),
            prompt=prompt,
            concept_id=concept_id or None,
            concept_sha256=concept_sha256 or None,
            style_reference=artwork is not None,
            view_set_id=str(view_set_id) if view_set_id else None,
            view_references=metadata,
            status="review",
            report=None,
        )
        for rec in m["views"]:
            rec.update(style_status="unpainted", attempts=[], active_attempt=None)
        if m["camera_cache_reused"]:
            inherit_reviewed_frames(
                folder, m, reuse_published=reuse_published and bool(metadata)
            )
        return store(folder, m)


@router.get("/latest")
def latest(asset_id: UUID, mesh_version_id: UUID):
    if not ROOT.exists():
        return None
    items = (read(p) for p in ROOT.glob("*/manifest.json"))
    return max(
        (
            m
            for m in items
            if m["asset_id"] == str(asset_id)
            and m["mesh_version_id"] == str(mesh_version_id)
        ),
        key=lambda m: m["updated_at"],
        default=None,
    )


@router.get("/{key}")
def get(key: UUID):
    with locked(key) as folder:
        return state(folder)


def editable(m):
    check(m["status"] in ("review", "preview"), f"This paint session is {m['status']}")


def camera(m, role):
    check(role in mesh_paint.ORDER, "Unknown paint camera")
    return next(v for v in m["views"] if v["id"] == role)


def points_on_view(folder, v, inset):
    mask = np.asarray(Image.open(folder / v["mask"])) > 0
    if inset:
        mask = ndimage.binary_erosion(mask, iterations=inset)
    y, x = np.where(mask)
    depth = np.load(folder / v["depth"], allow_pickle=False)
    hit = np.load(folder / v["id"] / "triangles.npy", allow_pickle=False)[y, x]
    matrix = np.asarray(v["image_from_work"])
    p = (np.column_stack((x, y, depth[y, x])) - matrix[:, 3]) @ np.linalg.inv(
        matrix[:, :3]
    ).T
    return y, x, p, hit


@router.get("/{key}/material/{role}")
def surface_material(key: UUID, role: str):
    """Supplementary material reference from nearby measured surfaces on this mesh."""
    from fastapi.responses import Response
    from .paint_glb import PaintGlb
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    with locked(key) as folder:
        m = state(folder)
        target = camera(m, role)
        sources = [
            v for v in m["views"] if v["id"] != role and v["style_status"] == "accepted"
        ]
        if role in ("left", "right"):
            sources = [v for v in sources if v["id"] in ("front", "back")]
        if not sources:
            return Response(status_code=204)
        tri, _ = PaintGlb((folder / "prepared.glb").read_bytes()).arrays()
        _, idx = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
        faces = idx.reshape(-1, 3)
        graph = coo_matrix(
            (np.ones(len(tri) * 3), (faces.ravel(), np.roll(faces, 1, axis=1).ravel())),
            shape=(idx.max() + 1, idx.max() + 1),
        )
        groups = connected_components(graph, directed=False)[1][faces[:, 0]]
        samples = []
        for src in sources:
            y, x, p, hit = points_on_view(folder, src, 2)
            path = folder / src["styled"]
            check(
                sha(path.read_bytes()) == src["styled_sha256"],
                "A reviewed surface changed",
            )
            styled = Image.open(path).convert("RGB")
            foreground = ndimage.binary_erosion(
                mesh_paint.styled_foreground(styled, for_sampling=True), iterations=2
            )[y, x]
            y, x, p, hit = y[foreground], x[foreground], p[foreground], hit[foreground]
            if not len(x):
                continue
            rgb = np.asarray(styled)[y, x]
            stride = max(1, len(x) // 30000)
            samples.append((p[::stride], rgb[::stride], groups[hit[::stride]], len(x)))
        y, x, points, hit = points_on_view(folder, target, 0)
        labels = groups[hit]
        hint = np.full((target["height"], target["width"], 3), 218, dtype=np.uint8)
        for group in np.unique(labels):
            use = labels == group
            proposals, weights = [], []
            for xyz, colors, components, area in samples:
                valid = components == group
                if valid.any():
                    distance, near = cKDTree(xyz[valid]).query(
                        points[use], k=min(13, int(valid.sum()))
                    )
                    near = near.reshape(use.sum(), -1)
                    distance = distance.reshape(use.sum(), -1).mean(1)
                    proposals.append(np.median(colors[valid][near], axis=1))
                    weights.append(area / (1 + (distance / 0.07) ** 2))
            if not proposals:
                return Response(status_code=204)
            proposals = np.asarray(proposals)
            # A narrow, occluding edge can have a conflicting material. Prefer a local
            # sample corroborated by the other cameras rather than averaging their paints.
            loss = np.zeros((len(proposals), int(use.sum())))
            for i, proposal in enumerate(proposals):
                for other, weight in zip(proposals, weights):
                    loss[i] += (
                        np.minimum(np.linalg.norm(proposal - other, axis=1), 120)
                        * weight
                    )
            hint[y[use], x[use]] = proposals[
                np.argmin(loss, axis=0), np.arange(use.sum())
            ]
        buffer = io.BytesIO()
        Image.fromarray(hint).save(buffer, format="PNG")
        return Response(
            buffer.getvalue(),
            media_type="image/png",
            headers={"X-Ludium-Source": m["source_glb_sha256"]},
        )


def invalidate(m):
    m.update(status="review", report=None, preview_dir=None)


@router.post("/{key}/action")
def action(key: UUID, item: dict = Body(...)):
    with locked(key) as folder:
        m = state(folder)
        op = item["op"]
        if op == "published":
            check(
                m["status"] in ("publishing", "published")
                and item["sha"] == m["report"]["textured_glb_sha256"],
                "Publication fingerprint changed",
            )
            m.update(
                status="published", published_version_id=str(UUID(item["version_id"]))
            )
        elif op == "unfreeze":
            if m["status"] == "publishing" and m.get("publish_token") == item.get(
                "token"
            ):
                m["status"] = "preview"
        elif op == "freeze":
            recover = (
                m["status"] == "publishing"
                and time.time() - m.get("frozen_at", 0) > 300
            )
            check(
                (m["status"] == "preview" or recover)
                and m["report"]["textured_glb_sha256"] == item["sha"],
                "Preview changed or is being published",
            )
            check(
                sha(
                    (
                        folder / (m.get("preview_dir") or "") / "textured.glb"
                    ).read_bytes()
                )
                == item["sha"],
                "Preview file changed",
            )
            m.update(
                status="publishing",
                publish_token=str(UUID(item["token"])),
                frozen_at=time.time(),
            )
        elif op == "cancel":
            editable(m)
            invalidate(m)
            m["status"] = "cancelled"
        elif op == "project":
            editable(m)
            images = {}
            for v in m["views"]:
                if v["style_status"] == "accepted":
                    path = folder / v["styled"]
                    check(
                        sha(path.read_bytes()) == v["styled_sha256"],
                        "An approved frame changed",
                    )
                    images[v["id"]] = Image.open(path).convert("RGB")
            m["preview_dir"], m["report"] = project_preview(folder, m, images)
            m["status"] = "preview"
        else:
            editable(m)
            v = camera(m, item["view"])
            if op == "begin":
                prompt, seed = item["prompt"], int(item["seed"])
                check(
                    isinstance(prompt, str)
                    and 0 < len(prompt) <= 2400
                    and 0 <= seed <= 2**32 - 1,
                    "Invalid prompt or seed",
                )
                token = str(uuid4())
                if v["attempts"] and v["attempts"][-1]["status"] == "painting":
                    v["attempts"][-1]["status"] = "superseded"
                v["attempts"].append(
                    {
                        "id": token,
                        "prompt": prompt,
                        "seed": seed,
                        "at": time.time(),
                        "status": "painting",
                        "material_hint_sha256": item.get("material_hint_sha256"),
                    }
                )
                v.update(
                    active_attempt=token,
                    style_status="painting",
                    reason=None,
                    styled=None,
                )
            elif op == "failed":
                check(
                    v["active_attempt"] == item["attempt"],
                    "A newer camera attempt is active",
                )
                v["attempts"][-1].update(
                    status="failed", reason=str(item["reason"])[:700]
                )
                v.update(style_status="rejected", reason=v["attempts"][-1]["reason"])
            elif op == "accept":
                check(
                    v["style_status"] in ("candidate", "accepted", "excluded")
                    and v.get("styled")
                    and not v["metrics"]["reasons"],
                    "This frame needs a new, aligned style result before it can be accepted",
                )
                check(
                    v["styled_sha256"] == item.get("frame_sha256"),
                    "The displayed frame changed; review the current image",
                )
                v["style_status"] = "accepted"
                v["attempts"][-1].update(review="accepted", reviewed_at=time.time())
            elif op == "exclude":
                v.update(style_status="excluded", active_attempt=None)
                if v["attempts"]:
                    v["attempts"][-1].update(review="excluded", reviewed_at=time.time())
            else:
                raise ValueError("Unknown paint operation")
            invalidate(m)
        return store(folder, m)


@router.post("/{key}/result")
def result(
    key: UUID,
    view: str = Form(...),
    attempt: UUID = Form(...),
    model: str = Form(...),
    revision: str = Form(...),
    worker_job: str = Form(...),
    vram_mb: int = Form(0),
    image: UploadFile = File(...),
):
    with locked(key) as folder:
        m = state(folder)
        editable(m)
        v = camera(m, view)
        check(
            v["style_status"] == "painting" and v["active_attempt"] == str(attempt),
            "Superseded camera edit",
        )
        data = image.file.read(16 * 1024 * 1024 + 1)
        check(
            len(data) <= 16 * 1024 * 1024 and data.startswith(b"\x89PNG\r\n\x1a\n"),
            "Invalid raw style PNG",
        )
        styled = Image.open(io.BytesIO(data))
        parameters = json.loads(styled.info.get("ludium.mesh_paint", "{}"))
        if parameters:
            check(
                parameters.get("seed") == v["attempts"][-1]["seed"]
                and parameters.get("camera") == view,
                "Raw FLUX result belongs to another camera or seed",
            )
        metrics = review_metrics(folder, v, styled)
        file = f"{view}/{attempt}.png"
        (folder / file).write_bytes(data)
        status = "rejected" if metrics["reasons"] else "candidate"
        a = v["attempts"][-1]
        a.update(
            status=status,
            model=model,
            model_revision=revision,
            worker_job_id=worker_job,
            elapsed_seconds=time.time() - a["at"],
            sampled_peak_gpu_mb=vram_mb,
            generation_parameters=parameters,
            metrics=metrics,
            styled=file,
            styled_sha256=sha(data),
        )
        v.update(
            style_status=status,
            styled=file,
            styled_sha256=sha(data),
            metrics=metrics,
            reason="; ".join(metrics["reasons"]) or None,
            seed=a["seed"],
            style_model_revision=revision,
        )
        invalidate(m)
        return store(folder, m)


@router.get("/{key}/artifact/{kind}")
def artifact(key: UUID, kind: str, view: str = ""):
    with locked(key) as folder:
        m = state(folder)
        if kind in ("guide", "mask", "styled", "depth"):
            rec = camera(m, view)
            check(rec.get(kind), f"No {kind} exists for this camera")
            path = folder / rec[kind]
        else:
            files = {
                "base_color": "base_color.png",
                "coverage": "coverage.png",
                "textured": "textured.glb",
                "coverage_model": "coverage.glb",
                "report": "report.json",
                "prepared": "prepared.glb",
            }
            check(
                kind in files
                and (
                    kind == "prepared"
                    or m["status"] in ("preview", "publishing", "published")
                ),
                "Create a current preview first",
            )
            location = (
                folder if kind == "prepared" else folder / (m.get("preview_dir") or "")
            )
            path = location / files[kind]
        return FileResponse(
            path,
            media_type={
                ".glb": "model/gltf-binary",
                ".png": "image/png",
                ".json": "application/json",
            }.get(path.suffix, "application/octet-stream"),
        )
