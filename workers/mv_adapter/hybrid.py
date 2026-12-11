"""Offline hybrid benchmark. Run with the Direct3D image and the isolated image inputs."""
import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image

from app import camera_scene
from app.generation import _foreground
from app.multiview import VIEWS, reconstruct
from app.object_views import _basis, object_views, render_registered_surface
from app.view_guides import _camera
from freeze_hybrid import SIDES, SOURCES, load
from hybrid_qc import assess, check_details, choose, normalize, overlap


VARIANTS = ("baseline", "clean-crm", *SOURCES)
INPUT = Path("/input")
CLEAN = Path("/clean")
RESULTS = Path("/results")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Hash mismatch: {path}")
    with Image.open(path) as src:
        return src.copy()


def read_frames(row, method):
    case = row["name"]
    fresh = load(CLEAN / case / "result.json")
    if any(row[k] != fresh["recipe"][k] for k in ("seed", "front_sha256", "concept_sha256")):
        raise ValueError("Mismatched CRM and MV-Adapter sources")
    hashes, frames = {}, {}
    for role in VIEWS:
        filename = role + ".png"
        if method == "baseline" or (method in SOURCES and role in SIDES):
            folder = INPUT / case / method
            hashes[role] = row["sources"][method][role]
        else:
            folder = CLEAN / case
            hashes[role] = fresh["images"][role]
        frames[role] = image(folder / filename, hashes[role])
    return frames, hashes


def inspect_geometry(mesh, source_mask):
    target = normalize(source_mask, 192)
    best = (-1, None, None)
    for yaw in range(-60, 61, 15):
        for elev in (-10, 0, 10, 20, 30, 40):
            _, _, visible, *_ = _camera(mesh.vertices, mesh.faces, *_basis(yaw, elev), 288)
            mask = normalize(visible >= 0, 192)
            score = overlap(mask, target)
            if score > best[0]:
                best = (score, (yaw, elev), mask)
    comparison = np.full((192, 192, 3), 239, dtype=np.uint8)
    comparison[target & best[2]] = (51, 82, 91)
    comparison[target & ~best[2]] = (21, 166, 162)
    comparison[best[2] & ~target] = (220, 111, 64)
    return {"concept_outline_iou": best[0], "direction": list(best[1]),
            "components": int(mesh.body_count), "watertight": bool(mesh.is_watertight),
            "triangles": len(mesh.faces), "extent_xyz": mesh.extents.tolist()}, Image.fromarray(comparison)


def shade(mesh, pose, size=384):
    toward, up = _basis(*pose)
    _, _, visible, right, vertical, forward = _camera(mesh.vertices, mesh.faces, toward, up, size)
    mask = visible >= 0
    normals = mesh.face_normals[visible[mask]]
    light = -0.46 * right + 0.72 * vertical + 0.52 * forward
    value = .48 + .39 * np.maximum(0, normals @ light) + .13 * np.maximum(0, normals @ forward)
    pixels = np.full((size, size, 3), 234, dtype=np.uint8)
    pixels[mask] = np.clip(value[:, None] * [179, 197, 205], 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def evaluate(row, method, concept, guide, source_mask, foreground, out, guard=False):
    start = time.monotonic()
    frames, hashes = read_frames(row, method)
    # object_views handles CRM's in-plane rotation internally. Only the raw
    # quality screen needs a separate canonical copy of the bottom camera.
    canonical = dict(frames)
    canonical["bottom"] = frames["bottom"].transpose(Image.Transpose.ROTATE_180)
    audit = assess(canonical, concept, guide, foreground, row["pose"], row["dimensions"])
    scene = {}
    registered, info = object_views(
        frames, concept, foreground, size=512, source_pose=row["pose"], front_artwork=guide,
        structure_kind=row["kind"], scene_out=scene, automatic_front=row["automatic_front"],
        recover_openings=True,
    )
    if method in SOURCES and info["camera_guide_source"] == "front_conditioned_crm":
        info["camera_guide_source"] = "mv_adapter_sides_and_crm_poles"
    if guard:
        details = check_details(canonical, concept, foreground)
        audit["detail_checks"] = details
        audit["review"].extend(details["review"])
        if method in SOURCES and int(scene["kind"][0]) == 2:
            scene["color_guard_revision"] = np.array([2], dtype=np.uint8)
            guarded, _, coverage = render_registered_surface(scene, VIEWS)
            for role in VIEWS:
                if not np.array_equal(np.asarray(guarded[role])[:, :, 3], np.asarray(registered[role])[:, :, 3]):
                    raise RuntimeError(f"Color guard changed silhouette: {row['name']}/{role}")
            info.update(color_guard_revision=2, concept_projection_weight=coverage)
            registered = guarded
    out.mkdir(exist_ok=True, parents=True)
    output_hashes = {}
    for role, frame in registered.items():
        file = out / (role + ".png")
        frame.save(file)
        output_hashes[role] = sha(file)
    mesh, _, geometry = reconstruct(registered, foreground, grid_size=128)
    result, preview = inspect_geometry(mesh, source_mask)
    preview.save(out / "outline.png")
    shade(mesh, (38, 17)).save(out / "shape.png")
    mesh.export(out / "draft.glb")
    record = dict(case=row["name"], variant=method, seed=row["seed"],
                  concept_sha256=row["concept_sha256"], inputs=hashes, outputs=output_hashes,
                  review=audit, camera=info, mesh=result,
                  geometry_hash=geometry["coarse_geometry_sha256"], glb_sha256=sha(out / "draft.glb"),
                  seconds=time.monotonic() - start)
    (out / "record.json").write_text(json.dumps(record, indent=2))
    return record, scene


def study(row, methods, guard=False):
    key = row["name"]
    concept = image(INPUT / key / "concept.png", row["concept_sha256"])
    guide = image(INPUT / key / "guide.png", row["front_sha256"])
    # Each worker only owns this subject. Avoid repeating foreground inference
    # on the exact same concept and technical front for every candidate.
    source = _foreground(concept)
    technical = _foreground(guide)

    def foreground(frame):
        if frame is concept:
            return source.copy()
        if frame is guide:
            return technical.copy()
        return _foreground(frame)

    target = np.asarray(source)[:, :, 3] >= 128
    rows = {}
    output = RESULTS / key
    for method in methods:
        record, scene = evaluate(row, method, concept, guide, target, foreground, output / method, guard)
        rows[method] = record["review"]
        print(key, method, round(record["seconds"], 2), round(record["mesh"]["concept_outline_iou"], 3),
              ",".join(rows[method]["review"]) or "no warning", flush=True)
        if method == "orbit-original":
            # Exercise the same snapshot used to regenerate individual views.
            packed = camera_scene.encode(scene)
            for role in VIEWS:
                replayed = camera_scene.render(packed, role)
                with Image.open(output / method / (role + ".png")) as saved:
                    if not np.array_equal(np.asarray(replayed), np.asarray(saved)):
                        raise RuntimeError(f"Camera replay mismatch {key}/{role}")
            (output / method / "scene.npz").write_bytes(packed)
        del scene
    selected = choose({k: v for k, v in rows.items() if k in SOURCES})
    candidates = {k: v for k, v in rows.items() if k != "baseline"}
    best = choose(candidates)
    result = dict(hybrid=selected, candidate=best, warnings=rows[best]["review"],
                  flagged_for_review=bool(rows[best]["review"]),
                  approved=False, replayed=list(VIEWS) if "orbit-original" in rows else [])
    (output / "selection.json").write_text(json.dumps(result, indent=2))
    return key, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--guard", action="store_true", help="Check appearance and limit conflicting color transfers")
    parser.add_argument("--methods", nargs="+", choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    batch = load(INPUT / "batch.json")
    if args.cases:
        batch = [r for r in batch if r["name"] in args.cases]
        if len(batch) != len(set(args.cases)):
            parser.error("Unknown case")
    if not any(k in SOURCES for k in args.methods):
        parser.error("Select at least one MV-Adapter source")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for key, result in pool.map(partial(study, methods=args.methods, guard=args.guard), batch):
            print("Complete", key, result["candidate"], flush=True)
