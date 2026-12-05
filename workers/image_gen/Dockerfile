# Ludium reference image worker (text-to-image for the image-to-3D pipeline)
#
# Model weights are NOT baked into the image: they are downloaded on first use into the
# persistent /models volume (see app/generator.py). The API process never touches CUDA;
# each job runs in a spawned process that exits when it finishes.
FROM pytorch/pytorch:2.4.0-cuda12.1-cudnn9-runtime

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install -r requirements.txt

# Fail the build early if the pipeline cannot be imported
RUN python -c "from diffusers import AutoPipelineForText2Image; import transformers, accelerate; print('diffusers imports OK')"

COPY app/ ./app/

ENV PYTHONUNBUFFERED=1 \
    IMAGE_MODEL_ID=stabilityai/stable-diffusion-xl-base-1.0 \
    IMAGE_MODEL_REVISION=main \
    IMAGE_MODEL_VARIANT=fp16 \
    MODEL_CACHE_DIR=/models \
    HF_HOME=/models/huggingface \
    OUTPUT_DIR=/outputs \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

EXPOSE 8003

HEALTHCHECK --interval=10s --timeout=5s --retries=5 --start-period=30s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8003/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]
