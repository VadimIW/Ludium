import base64
import binascii
import io
import logging
import os
import random
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from .config import config
from .generator import GenerationCancelled, TrellisGenerator
from .models import (
    GenerateTextTo3DRequest,
    GenerationConfig,
    HealthResponse,
    JobResponse,
    ModelActionResponse,
    StatusResponse,
    UnifiedGenerateRequest,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

generator = TrellisGenerator()

# In-memory job tracking (jobs do not survive a container restart)
jobs: Dict[str, JobResponse] = {}

# Only one heavy generation may own the GPU at a time
generation_semaphore = threading.Semaphore(config.MAX_CONCURRENT_JOBS)

TEXT_TO_3D_UNSUPPORTED = (
    "TRELLIS-image-large is an image-to-3D model: text-to-3D is not supported. "
    "Provide a reference image (image-to-3d or multi-image-to-3d)."
)
ACTIVE_STATUSES = ("queued", "downloading_model", "running")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.MODEL_CACHE_DIR, exist_ok=True)
    logger.info(
        "TRELLIS supervisor ready (model %s @ %s, downloaded=%s, not loaded into VRAM)",
        config.TRELLIS_MODEL_ID,
        config.TRELLIS_MODEL_REVISION,
        generator.is_model_downloaded,
    )
    yield


app = FastAPI(
    title="Ludium TRELLIS Worker",
    description="Lazy-loaded, isolated-process 3D generation supervisor for Microsoft TRELLIS",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    gpu_info = generator.get_gpu_info()
    return HealthResponse(
        status="ok",
        model_loaded=generator.is_model_loaded,
        gpu_available=gpu_info["gpu_available"],
        vram_total_mb=gpu_info["vram_total_mb"],
        vram_used_mb=gpu_info["vram_used_mb"],
    )


@app.get("/status", response_model=StatusResponse)
async def get_status():
    gpu_info = generator.get_gpu_info()
    active_count = sum(1 for j in jobs.values() if j.status in ACTIVE_STATUSES)
    return StatusResponse(
        status="running",
        model_name=config.TRELLIS_MODEL_ID,
        model_revision=config.TRELLIS_MODEL_REVISION,
        model_downloaded=generator.is_model_downloaded,
        model_loaded=generator.is_model_loaded,
        gpu_available=gpu_info["gpu_available"],
        active_jobs=active_count,
        vram_total_mb=gpu_info["vram_total_mb"],
        vram_used_mb=gpu_info["vram_used_mb"],
        free_vram_mb=gpu_info["free_vram_mb"],
    )


@app.post("/model/load", response_model=ModelActionResponse)
def load_model_endpoint():
    """Ensures weights are in the persistent cache. VRAM is only used inside a generation process."""
    try:
        generator.ensure_model_downloaded()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Model download failed: {exc}")
    return ModelActionResponse(
        status="ok",
        message="TRELLIS weights cached; the model is loaded into VRAM per generation job",
        model_loaded=generator.is_model_loaded,
    )


@app.post("/model/unload", response_model=ModelActionResponse)
async def unload_model_endpoint():
    if generator.is_model_loaded:
        raise HTTPException(
            status_code=409,
            detail="A generation is running; cancel it via DELETE /jobs/{id} to free VRAM",
        )
    return ModelActionResponse(
        status="ok",
        message="No TRELLIS process is running; VRAM is not held",
        model_loaded=False,
    )


def _decode_images(images_bytes: List[bytes]) -> List[Image.Image]:
    images = []
    for i, data in enumerate(images_bytes):
        try:
            img = Image.open(io.BytesIO(data))
            img.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail=f"Image #{i + 1} is not a valid image: {exc}")
        # Keep alpha: TRELLIS skips background removal for images that already have it
        images.append(img.convert("RGBA") if img.mode in ("RGBA", "LA", "P") else img.convert("RGB"))
    if not images:
        raise HTTPException(status_code=400, detail="At least one image is required")
    return images


def _create_job(gen_config: GenerationConfig) -> JobResponse:
    if gen_config.output_format.lower() != "glb":
        raise HTTPException(status_code=400, detail="Only output_format='glb' is supported")
    seed = gen_config.seed if gen_config.seed is not None else random.randint(0, 2**31 - 1)
    job = JobResponse(job_id=str(uuid.uuid4()), status="queued", progress=0.0, seed=seed)
    jobs[job.job_id] = job
    return job


def _run_job(job_id: str, images: List[Image.Image], gen_config: GenerationConfig):
    job = jobs[job_id]
    with generation_semaphore:
        if job.status == "cancelled":
            return
        try:
            if not generator.is_model_downloaded:
                job.status = "downloading_model"
                generator.ensure_model_downloaded()
            if job.status == "cancelled":
                return
            job.status = "running"
            job.progress = 0.02

            def on_progress(value: float, stage: str):
                if job.status == "running":
                    job.progress = max(job.progress, min(value, 0.99))
                    logger.info("Job %s: %s (%.0f%%)", job_id, stage, job.progress * 100)

            result_path = generator.run_isolated_generation(
                job_id, images, gen_config, job.seed, on_progress
            )
            job.status = "completed"
            job.progress = 1.0
            job.result_url = result_path
        except GenerationCancelled:
            job.status = "cancelled"
            job.error = "Cancelled by user"
        except Exception as exc:  # noqa: BLE001
            if job.status == "cancelled":
                return
            logger.error("Job %s failed: %s", job_id, exc, exc_info=True)
            job.status = "failed"
            job.error = str(exc)


@app.post("/generate", response_model=JobResponse)
async def generate_unified(request: UnifiedGenerateRequest, background_tasks: BackgroundTasks):
    """Unified JSON endpoint. Requires `image_base64`; text-only requests are rejected."""
    if not request.image_base64:
        raise HTTPException(status_code=422, detail=TEXT_TO_3D_UNSUPPORTED)
    payload = request.image_base64
    if ";base64," in payload:
        payload = payload.split(";base64,", 1)[1]
    try:
        image_data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}")

    images = _decode_images([image_data])
    job = _create_job(request)
    background_tasks.add_task(_run_job, job.job_id, images, request)
    return job


@app.post("/generate/image-to-3d", response_model=JobResponse)
async def generate_image_to_3d(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    seed: Optional[int] = Form(None),
    output_format: str = Form("glb"),
    guidance_scale: float = Form(7.5),
    num_steps: int = Form(12),
):
    gen_config = GenerationConfig(
        seed=seed,
        output_format=output_format,
        guidance_scale=guidance_scale,
        num_steps=num_steps,
    )
    images = _decode_images([await image.read()])
    job = _create_job(gen_config)
    background_tasks.add_task(_run_job, job.job_id, images, gen_config)
    return job


@app.post("/generate/multi-image-to-3d", response_model=JobResponse)
async def generate_multi_image_to_3d(
    background_tasks: BackgroundTasks,
    images: List[UploadFile] = File(...),
    seed: Optional[int] = Form(None),
    output_format: str = Form("glb"),
    guidance_scale: float = Form(7.5),
    num_steps: int = Form(12),
):
    gen_config = GenerationConfig(
        seed=seed,
        output_format=output_format,
        guidance_scale=guidance_scale,
        num_steps=num_steps,
    )
    decoded = _decode_images([await img.read() for img in images])
    job = _create_job(gen_config)
    background_tasks.add_task(_run_job, job.job_id, decoded, gen_config)
    return job


@app.post("/generate/text-to-3d", response_model=JobResponse)
async def generate_text_to_3d(request: GenerateTextTo3DRequest):
    raise HTTPException(status_code=422, detail=TEXT_TO_3D_UNSUPPORTED)


@app.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/jobs/{job_id}/result")
async def get_job_result(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job.status != "completed" or not job.result_url:
        raise HTTPException(status_code=409, detail=f"Result not ready (status: {job.status})")

    if not os.path.exists(job.result_url):
        raise HTTPException(status_code=404, detail="Result file not found")

    return FileResponse(
        path=job.result_url,
        media_type="model/gltf-binary",
        filename=os.path.basename(job.result_url),
    )


@app.delete("/jobs/{job_id}")
def cancel_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    job = jobs[job_id]
    if job.status in ACTIVE_STATUSES:
        job.status = "cancelled"
        job.error = "Cancelled by user"
        killed = generator.cancel(job_id)
        return {"status": "cancelled", "process_terminated": killed}

    return {"status": job.status, "process_terminated": False}
