"""Recompute CRM views for a frozen MV-Adapter batch, retaining RGB through masking."""
import gc
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from rembg import new_session, remove

from app.config import config
from app.crm import generate_views
from app.views import CANONICAL_VIEWS
from conditioning import studio_cutout


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(anchor, session):
    with Image.open(anchor) as im:
        image = ImageOps.exif_transpose(im).convert("RGBA")
    if image.getchannel("A").getextrema()[0] == 255:
        mask = remove(image, session=session, only_mask=True).convert("L")
        image = studio_cutout(image, np.asarray(mask, dtype=np.uint8))
    if not image.getchannel("A").getbbox():
        raise ValueError("No visible subject in the frontal image")
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def main():
    free, total = torch.cuda.mem_get_info()
    limit = 10 * 1024**3
    if free < limit + 768 * 1024**2:
        raise RuntimeError("Not enough free GPU memory for the isolated comparison")
    torch.cuda.set_per_process_memory_fraction(limit / total)
    if not config.CRM_ENABLED or not config.revision_is_pinned:
        raise RuntimeError("Use the pinned CRM image")
    model = config.model_dir_for(config.IMAGE_MODEL_REVISION)
    session = new_session("u2netp", providers=["CPUExecutionProvider"])
    inp = Path("/input")
    for row in json.loads((inp / "batch.json").read_bytes()):
        key = row["name"]
        if not key.isascii() or not key.replace("-", "").isalnum():
            raise ValueError("Invalid asset key")
        anchor = inp / key / "inputs/front-art.png"
        if sha(anchor) != row["front_sha256"] or sha(inp / key / "concept.png") != row["concept_sha256"]:
            raise ValueError(f"{key} input hash mismatch")
        dest = Path("/results") / key
        dest.mkdir(exist_ok=True, parents=True)
        paths = {v: dest / f"{v}.png" for v in CANONICAL_VIEWS}
        output = dest / "result.json"
        recipe = dict(seed=row["seed"], front_sha256=row["front_sha256"],
                      concept_sha256=row["concept_sha256"], revision=config.IMAGE_MODEL_REVISION,
                      model=config.IMAGE_MODEL_ID, preprocessing="original-rgb-filtered-alpha-crm90-v1")
        if output.is_file():
            old = json.loads(output.read_bytes())
            if old["recipe"] != recipe or old["images"] != {v: sha(p) for v, p in paths.items()}:
                raise ValueError(f"{key} saved CRM set differs from requested set")
            continue
        print("Start", key, row["seed"], flush=True)
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        subject = prepare(anchor, session)
        (dest / "condition.png").write_bytes(subject)
        generate_views(model, subject, row["seed"], list(paths.values()), lambda *_: None)
        torch.cuda.synchronize()
        image_hashes = {v: sha(p) for v, p in paths.items()}
        meta = dict(recipe=recipe, images=image_hashes, seconds=time.monotonic() - start,
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(meta, indent=2))
        temporary.replace(output)
        print("Ready", key, round(meta["seconds"], 2), round(meta["peak_reserved_mib"]), "MiB", flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
