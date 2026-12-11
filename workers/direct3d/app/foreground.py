"""Run the pinned U2NetP without importing rembg's other segmentation pipelines."""

import os
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps


MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
MODEL_SHA256 = "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


@lru_cache(maxsize=1)
def _session(model_home: Path, threads: str | None):
    import onnxruntime as ort
    import pooch

    model = pooch.retrieve(MODEL_URL, f"sha256:{MODEL_SHA256}", fname="u2netp.onnx", path=model_home)
    options = ort.SessionOptions()
    if threads is not None:
        options.intra_op_num_threads = int(threads)
        options.inter_op_num_threads = int(threads)
    return ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])


def remove_background(image: Image.Image) -> Image.Image:
    import numpy as np

    image = ImageOps.exif_transpose(image.convert("RGB"))
    pixels = np.asarray(image.resize((320, 320), Image.Resampling.LANCZOS))
    max_pixel = pixels.max()
    if max_pixel == 0:
        return Image.new("RGBA", image.size)
    default_home = Path(os.environ.get("XDG_DATA_HOME", Path.home())) / ".u2net"
    model_home = Path(os.environ.get("U2NET_HOME", default_home)).expanduser()
    session = _session(model_home, os.environ.get("OMP_NUM_THREADS"))

    # Match the U2NetP normalization and default alpha composite in rembg 2.0.61.
    values = ((pixels / max_pixel - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    prediction = session.run(None, {session.get_inputs()[0].name: values})[0][0, 0]
    low, high = prediction.min(), prediction.max()
    if low == high:
        return Image.new("RGBA", image.size)
    alpha = ((prediction - low) / (high - low) * 255).astype(np.uint8)
    mask = Image.fromarray(alpha).resize(image.size, Image.Resampling.LANCZOS)
    return Image.composite(image, Image.new("RGBA", image.size), mask)
