"""Verify and stage image-only inputs for the Ludium hybrid test. No database or mesh."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


SIDES = ("front", "back", "left", "right")
ROLES = (*SIDES, "top", "bottom")
SOURCES = ("orbit-original", "orbit-front", "orbit-concept", "orbit-studio", "beta-front")


def load(path):
    return json.loads(path.read_bytes())


def copy_checked(source, dest, digest):
    if hashlib.sha256(source.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Image hash changed: {source}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, dest)


def prepare(baseline, adapter, destination):
    records = []
    for row in load(adapter / "input/batch.json"):
        key, seed = row["name"], row["seed"]
        if not key.isascii() or not key.replace("-", "").isalnum():
            raise ValueError("Invalid asset key")
        src, dst = baseline / key, destination / key
        meta = load(src / "asset.json")
        original = load(src / "object/result.json")
        crm = load(src / "inputs/sources.json")
        recipe = json.loads(next(
            line.split(": ", 1)[1] for line in original["views"][0]["prompt"].splitlines()
            if line.startswith("Object camera projection: ")
        ))
        if crm["seed"] != seed or original["seed"] != seed or meta["concept_sha"] != row["concept_sha256"]:
            raise ValueError(f"Baseline mismatch for {key}")
        copy_checked(src / "concept.png", dst / "concept.png", row["concept_sha256"])
        copy_checked(src / "inputs/front-art.png", dst / "guide.png", row["front_sha256"])
        inputs = {"baseline": {}}
        for role in ROLES:
            name = role + ".png"
            inputs["baseline"][role] = crm["hashes"][name]
            copy_checked(src / "inputs" / name, dst / "baseline" / name, inputs["baseline"][role])
        for method in SOURCES:
            folder = adapter / "results" / (method + "-512-50") / key
            data = load(folder / "result.json")
            r = data["recipe"]
            if (r["seed"] != seed or r["concept_sha256"] != row["concept_sha256"]
                    or r["input_sha256"] != row[r["anchor"] + "_sha256"]):
                raise ValueError(f"Adapter mismatch for {key}/{method}")
            inputs[method] = {}
            for role, angle in zip(SIDES, (0, 180, 270, 90)):
                if r["directions"][role] != [angle, 0]:
                    raise ValueError(f"Not a canonical side: {key}/{method}/{role}")
                name = role + ".png"
                inputs[method][role] = data["images"][role]
                copy_checked(folder / name, dst / method / name, data["images"][role])
        records.append(dict(row, title=meta["name"], dimensions=meta["spec"].get("dimensions") or {},
                            pose=recipe["source_pose"], kind=recipe["structure_kind"],
                            automatic_front=recipe["front_landmark_source"] == "specification",
                            sources=inputs))
    (destination / "batch.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(len(records), "verified sets per source")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "adapter", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.baseline, args.adapter, args.destination)
