"""Prepare the VecShape DiT in the dtypes used by the pinned inference pipeline."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .checkpoints import CACHE_DIR, SNAPSHOTS


DIT_NAME = "dit/model.safetensors"
PREPARED_VARIANT = "ludium-vecshape-linear-fp16-v1"


def vecshape_snapshot():
    return next(snapshot for snapshot in SNAPSHOTS if snapshot.folder == "vecshape")


def prepare(output: Path) -> tuple[int, int]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from vecshape.models import VecSetDiT

    snapshot = vecshape_snapshot()
    source = snapshot.path / DIT_NAME
    if output.resolve() == source.resolve():
        raise ValueError("The prepared artifact must have a separate path from the original weights")
    if snapshot.has_symbolic_links() or not snapshot.files_present():
        raise RuntimeError("The pinned VecShape checkpoint must be present in the model cache")
    with source.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != snapshot.hashes[DIT_NAME]:
        raise RuntimeError("The original VecShape DiT checksum did not match the pinned snapshot")

    with torch.device("meta"):
        model = VecSetDiT(**json.loads((snapshot.path / "dit/config.json").read_text(encoding="utf-8")))
    linear_parameters = {
        f"{name}.{parameter}"
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        for parameter, _ in module.named_parameters(recurse=False)
    }
    tensors = {}
    converted = set()
    with safe_open(source, framework="pt", device="cpu") as weights:
        for name in weights.keys():
            tensor = weights.get_tensor(name)
            # VecShapePipeline.__init__ casts exactly these modules to half precision.
            if name in linear_parameters:
                tensor = tensor.half()
                converted.add(name)
            tensors[name] = tensor
    if converted != linear_parameters:
        raise RuntimeError("The VecShape DiT checkpoint does not match the pinned architecture")

    output.parent.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".partial", dir=output.parent)
    os.close(fd)
    temporary = Path(path)
    try:
        save_file(tensors, temporary, metadata={
            "variant": PREPARED_VARIANT,
            "source_sha256": actual,
            "source_revision": snapshot.revision,
        })
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return source.stat().st_size, output.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE_DIR / "prepared" / "vecshape-dit-fp16.safetensors")
    args = parser.parse_args()
    original, prepared = prepare(args.output)
    print(f"VecShape DiT: {original:,} -> {prepared:,} bytes at {args.output}")


if __name__ == "__main__":
    main()
