# CUDA/PyTorch versions used by the Direct3D-V3 upstream installation guide.
FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-devel@sha256:4e76657a91117d4373f0a4ba514fb55cbac4c846539aae8f36ed6800254c9a46

WORKDIR /app

ARG TORCH_CUDA_ARCH_LIST=8.9
ENV PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONPATH=/app:/opt/vecshape:/opt/direct3d \
    PYTHONPYCACHEPREFIX=/tmp/python-cache \
    MODEL_CACHE_DIR=/models \
    HF_HOME=/models/huggingface \
    HF_HUB_DOWNLOAD_TIMEOUT=180 \
    U2NET_HOME=/models/rembg \
    OUTPUT_DIR=/outputs \
    TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    MAX_JOBS=8 \
    PYTORCH_ALLOC_CONF=expandable_segments:True

ARG VECSHAPE_SOURCE_REVISION=3afe2c5b9dfb72bb77a5b35ee727d23457c8b9a8
ARG DIRECT3D_SOURCE_REVISION=d18f498943257c430258dca739fa99824a43fb5a

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN python -m pip install setuptools wheel packaging psutil ninja \
    && python -m pip install -r requirements.txt

# Fetch only the pinned Python source, licenses, and CUDA extension sources.
# No repository metadata, example assets, model files, or external workflow files enter the image.
RUN python - <<'PY'
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen


repositories = (
    ("Mstafa-awad/VecShape-ComfyUI-nodes", os.environ["VECSHAPE_SOURCE_REVISION"], "/opt/vecshape", "vecshape/"),
    ("DreamTechAI/Direct3D-V3", os.environ["DIRECT3D_SOURCE_REVISION"], "/opt/direct3d", "direct3d/"),
)
headers = {"User-Agent": "Ludium-Direct3D-build"}


def fetch(url):
    with urlopen(Request(url, headers=headers), timeout=60) as response:
        return response.read()


def included(repository, relative_path):
    if relative_path == "LICENSE":
        return True
    if repository.startswith("Mstafa-awad/"):
        return relative_path.startswith("vecshape/")
    return (relative_path.startswith("direct3d/")
            or relative_path.startswith("third_party/voxelization/")
            or relative_path.startswith("third_party/fill_holes/"))


def copy_blob(task):
    repository, revision, destination, entry = task
    relative_path = entry["path"]
    expected = entry["sha"]
    body = fetch(f"https://raw.githubusercontent.com/{repository}/{revision}/{relative_path}")
    git_blob_sha = hashlib.sha1(f"blob {len(body)}\0".encode("ascii") + body).hexdigest()
    if git_blob_sha != expected:
        raise RuntimeError(f"Pinned source verification failed for {repository}/{relative_path}")
    path = Path(destination, relative_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return len(body)


for repository, revision, destination, root in repositories:
    tree = json.loads(fetch(f"https://api.github.com/repos/{repository}/git/trees/{revision}?recursive=1"))
    if tree.get("truncated"):
        raise RuntimeError(f"The pinned source index is truncated: {repository}")
    entries = [item for item in tree["tree"]
               if item.get("type") == "blob" and item.get("mode") == "100644"
               and included(repository, item["path"])
               and (item["path"] == "LICENSE" or item["path"].startswith(root)
                    or item["path"].startswith("third_party/"))]
    if len(entries) < 10:
        raise RuntimeError(f"The expected source files are missing: {repository}")
    with ThreadPoolExecutor(max_workers=12) as executor:
        total_bytes = sum(executor.map(copy_blob, ((repository, revision, destination, entry)
                                                   for entry in entries)))
    print(f"Copied {len(entries)} pinned source files ({total_bytes:,} bytes) from {repository}@{revision}",
          flush=True)
PY

COPY sdpa_attention.py /opt/direct3d/direct3d/sdpa_attention.py
COPY vecshape_checkpoint.py /opt/vecshape/vecshape/models/checkpoint.py

# Use the tested attention-equivalent PyTorch SDPA backend instead of building FlashAttention.
RUN sed -i 's/^import flash_attn$/from .. import sdpa_attention as flash_attn/' \
        /opt/direct3d/direct3d/models/sparse_atten.py \
    && sed -i -e 's/backbone\.rope_embeddings(image)/backbone.rotary_emb(image)/' \
        -e '/^[[:space:]]*dtype=dtype,$/a\            use_safetensors=True,' \
        /opt/direct3d/direct3d/models/image_encoder.py \
    && python -m pip install --no-build-isolation \
        /opt/direct3d/third_party/voxelization \
        /opt/direct3d/third_party/fill_holes

# Check the pinned DINOv3 API and exercise Direct3D's CPU mesh reduction before installing the worker.
RUN python - <<'PY'
import torch
import trimesh
from transformers import DINOv3ViTConfig, DINOv3ViTModel
from direct3d.utils.mesh import export_mesh

config = DINOv3ViTConfig(hidden_size=32, intermediate_size=64, num_attention_heads=4, num_hidden_layers=1)
encoder = DINOv3ViTModel(config).eval()
with torch.no_grad():
    image = torch.zeros(1, 3, 32, 32)
    positions = encoder.rotary_emb(image)
    tokens = encoder.model.layer[0](encoder.embeddings(image), position_embeddings=positions)
    assert torch.isfinite(encoder.norm(tokens)).all()
mesh = trimesh.creation.icosphere(subdivisions=2)
reduced = export_mesh(torch.tensor(mesh.vertices), torch.tensor(mesh.faces), target_faces=80)
assert 0 < len(reduced.faces) < len(mesh.faces)
PY

COPY vecshape-single-use.patch direct3d-single-use.patch /tmp/ludium/
RUN patch --batch --fuzz=0 -d /opt/vecshape -p1 < /tmp/ludium/vecshape-single-use.patch \
    && patch --batch --fuzz=0 -d /opt/direct3d -p1 < /tmp/ludium/direct3d-single-use.patch

COPY app/ ./app/

EXPOSE 8001

HEALTHCHECK --interval=10s --timeout=5s --retries=5 --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
