"""Freeze the same inputs and seeds as the Ludium CRM experiment, without GLBs."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def prepare(source, dest):
    dest.mkdir(parents=True, exist_ok=True)
    batch = []
    baseline = json.loads((source / "summary.json").read_bytes())["files"]
    for key, record in baseline.items():
        if not key.isascii() or not key.replace("-", "").isalnum():
            raise ValueError(f"Invalid asset key {key}")
        folder = source / key
        meta = json.loads((folder / "inputs/sources.json").read_bytes())
        if record["sets"]["object"]["seed"] != meta["seed"]:
            raise ValueError(f"Different CRM seed for {key}")
        item = dict(name=key, seed=meta["seed"], concept_sha256=record["concept_sha256"],
                    front_sha256=meta["hashes"]["front-art.png"])
        asset = json.loads((folder / "asset.json").read_bytes()) if (folder / "asset.json").exists() else {}
        item["description"] = asset.get("spec", {}).get("description", "").strip()
        for field, role in (("concept.png", "concept"), ("inputs/front-art.png", "front")):
            path = folder / field
            if hashlib.sha256(path.read_bytes()).hexdigest() != item[role + "_sha256"]:
                raise ValueError(f"Source no longer matches the original hash for {path}")
            out = dest / key / field
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)
        batch.append(item)
    (dest / "batch.json").write_text(json.dumps(batch, indent=2))
    print("Prepared", len(batch), "assets")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.dest)
