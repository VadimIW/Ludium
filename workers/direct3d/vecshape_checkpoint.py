"""Load pinned VecShape checkpoints through Safetensors on the Linux worker."""

import json
import os
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file
import torch

from .quant import swap_int8_linears


def read_config(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _weight_file(path: Path) -> Path:
    configured = os.environ.get("DIRECT3D_VECSHAPE_PREPARED_DIT")
    if not configured:
        return path

    from app.prepare_vecshape import DIT_NAME, PREPARED_VARIANT, vecshape_snapshot

    snapshot = vecshape_snapshot()
    if path != snapshot.path / DIT_NAME:
        return path
    prepared = Path(configured)
    if prepared.is_symlink() or not prepared.is_file():
        raise RuntimeError("Configured prepared VecShape DiT is not a regular file")
    with safe_open(prepared, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if (
            metadata.get("variant") != PREPARED_VARIANT
            or metadata.get("source_sha256") != snapshot.hashes[DIT_NAME]
            or metadata.get("source_revision") != snapshot.revision
        ):
            raise RuntimeError("Prepared VecShape DiT does not match the pinned original")
    return prepared


def read_safetensors(path):
    return load_file(_weight_file(Path(path)), device="cpu")


def load_model(model_type, config, path):
    with torch.device("meta"):
        model = model_type(**config)
    weights = read_safetensors(path)
    swap_int8_linears(model, weights)
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False)
