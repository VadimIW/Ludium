# Ludium reference image worker (text-to-image for the image-to-3D pipeline)
#
# Model weights are NOT baked into the image: they are downloaded on first use into the
# persistent /models volume (see app/generator.py). The API process never touches CUDA;
# each job runs in a spawned process that exits when it finishes.
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime AS runtime

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install -r requirements.txt

# Fail the build early if the pipeline cannot be imported
RUN python -c "from diffusers import AutoPipelineForText2Image; import transformers, accelerate; print('diffusers imports OK')"

COPY app/ ./app/

ENV PYTHONUNBUFFERED=1 \
    MODEL_CACHE_DIR=/models \
    HF_HOME=/models/huggingface \
    OUTPUT_DIR=/outputs \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXPOSE 8003

HEALTHCHECK --interval=10s --timeout=5s --retries=5 --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8003/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]

# Optional view synthesis worker. Only the image diffusion stage is used.
FROM runtime AS crm
ARG CRM_REVISION=4964e36a593070a3045eb0f300935a771ff5c172
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN git init /opt/crm \
    && git -C /opt/crm fetch --depth 1 https://github.com/thu-ml/CRM.git ${CRM_REVISION} \
    && git -C /opt/crm checkout --detach FETCH_HEAD

RUN pip install --no-deps "xformers==0.0.27.post2" \
    && pip install "open-clip-torch==2.7.0" "omegaconf==2.3.0" "einops==0.8.0" \
        "opencv-python-headless==4.10.0.84" "absl-py==2.1.0" "wandb==0.18.7" \
        "rich==13.9.4" "onnxruntime==1.20.1" "rembg==2.0.61"
RUN PYTHONPATH=/opt/crm python -c "from libs.sample import ImageDreamDiffusion; from imagedream.ldm.interface import LatentDiffusionInterface; import xformers.ops"

ENV IMAGE_WORKER_MODE=crm \
    IMAGE_MODEL_ID=Zhengyi/CRM \
    IMAGE_MODEL_REVISION=36283fd567b9a3120a166dfe2f2e0965d96261b0 \
    CRM_SOURCE=/opt/crm \
    U2NET_HOME=/models/rembg \
    XDG_CACHE_HOME=/models/cache

# FLUX.2 Klein needs a newer PyTorch and Diffusers runtime than CRM.
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-runtime AS flux2_klein

WORKDIR /app

COPY requirements-flux.txt .
RUN pip install --no-cache-dir -r requirements-flux.txt \
    && python -c "from diffusers import Flux2KleinPipeline; from transformers import Qwen3ForCausalLM"

COPY app/ ./app/

ENV PYTHONUNBUFFERED=1 \
    IMAGE_WORKER_MODE=flux2_klein \
    IMAGE_MODEL_ID=black-forest-labs/FLUX.2-klein-4B \
    IMAGE_MODEL_REVISION=e7b7dc27f91deacad38e78976d1f2b499d76a294 \
    IMAGE_MODEL_VARIANT="" \
    MODEL_CACHE_DIR=/models \
    HF_HOME=/models/huggingface \
    OUTPUT_DIR=/outputs \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HUB_DOWNLOAD_TIMEOUT=120

EXPOSE 8003

HEALTHCHECK --interval=10s --timeout=5s --retries=5 --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8003/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]
