# Ludium TRELLIS worker
#
# Source code (pinned) is baked into the image; model weights are NOT: they are downloaded
# on first use into the persistent /models volume (see app/generator.py).
#
# TRELLIS' setup.sh detects the platform via torch.cuda.is_available(), which is False during
# `docker build` (no GPU), so every dependency is installed explicitly below instead.
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel

WORKDIR /app

# CUDA extensions are compiled without a GPU present, so the target architectures must be explicit.
# 8.9 = Ada (RTX 40xx, the MVP target). Add more (e.g. "8.6;8.9") for other GPUs.
ARG TORCH_CUDA_ARCH_LIST="8.9"
ENV TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST} \
    DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates \
        libgl1 libglib2.0-0 libgomp1 libxrender1 libsm6 libxext6 && \
    rm -rf /var/lib/apt/lists/*

# --- Official Microsoft TRELLIS source, pinned (fails the build if the commit is missing) ---
ARG TRELLIS_GIT_URL=https://github.com/microsoft/TRELLIS.git
ARG TRELLIS_GIT_COMMIT=442aa1e1afb9014e80681d3bf604e8d728a86ee7
RUN git clone ${TRELLIS_GIT_URL} /opt/trellis_src && \
    cd /opt/trellis_src && \
    git checkout --detach ${TRELLIS_GIT_COMMIT} && \
    git submodule update --init --recursive && \
    test -f trellis/representations/mesh/flexicubes/flexicubes.py

# --- Python dependencies (supervisor + TRELLIS --basic) ---
COPY requirements.txt .
RUN pip install -r requirements.txt && \
    pip install git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8

# --- TRELLIS GPU dependencies (setup.sh: --xformers --spconv --kaolin) ---
RUN pip install xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121 && \
    pip install spconv-cu120==2.3.6 && \
    pip install kaolin==0.18.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html

# --- CUDA extensions built from source (setup.sh: --mipgaussian --nvdiffrast) ---
ARG MIP_SPLATTING_COMMIT=dda02ab5ecf45d6edb8c540d9bb65c7e451345a9
ARG NVDIFFRAST_TAG=v0.3.3
RUN mkdir -p /tmp/extensions && \
    git clone https://github.com/autonomousvision/mip-splatting.git /tmp/extensions/mip-splatting && \
    git -C /tmp/extensions/mip-splatting checkout --detach ${MIP_SPLATTING_COMMIT} && \
    pip install --no-build-isolation /tmp/extensions/mip-splatting/submodules/diff-gaussian-rasterization/ && \
    git clone --branch ${NVDIFFRAST_TAG} --depth 1 https://github.com/NVlabs/nvdiffrast.git /tmp/extensions/nvdiffrast && \
    pip install --no-build-isolation /tmp/extensions/nvdiffrast && \
    rm -rf /tmp/extensions

# - trellis.pipelines eagerly imports the text-to-3D pipeline, which needs transformers (CLIP),
#   even though Ludium only uses the image pipeline
# - pyvista 0.44 imports vtkCapsuleSource, which VTK >= 9.4 removed
RUN pip install transformers==4.46.3 vtk==9.3.1

# Fail the build early if anything TRELLIS imports at generation time is missing
RUN cd /opt/trellis_src && ATTN_BACKEND=xformers SPARSE_ATTN_BACKEND=xformers python -c "\
import xformers, spconv, kaolin, utils3d, nvdiffrast.torch, diff_gaussian_rasterization, rembg; \
from trellis.pipelines import TrellisImageTo3DPipeline; \
from trellis.utils import postprocessing_utils; \
print('TRELLIS imports OK')"

COPY app/ ./app/

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/opt/trellis_src \
    # flash-attn is not installed; use xformers for dense and sparse attention
    ATTN_BACKEND=xformers \
    SPARSE_ATTN_BACKEND=xformers \
    # 'native' avoids spconv's slow per-shape benchmarking on single runs
    SPCONV_ALGO=native \
    TRELLIS_MODEL_ID=microsoft/TRELLIS-image-large \
    TRELLIS_MODEL_REVISION=25e0d31ffbebe4b5a97464dd851910efc3002d96 \
    MODEL_CACHE_DIR=/models \
    HF_HOME=/models/huggingface \
    # DINOv2 (torch.hub), rembg u2net and JIT-built CUDA kernels persist in the models volume
    TORCH_HOME=/models/torch \
    U2NET_HOME=/models/u2net \
    TORCH_EXTENSIONS_DIR=/models/torch_extensions \
    OUTPUT_DIR=/outputs \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXPOSE 8001

HEALTHCHECK --interval=10s --timeout=5s --retries=5 --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8001/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
