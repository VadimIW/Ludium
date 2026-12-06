import logging
import os
import random
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Dict, List

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse

from .config import config
from .generator import GenerationCancelled, ImageGenerator
from .models import (
    GenerateImagesRequest,
    HealthResponse,
    JobResponse,
    ModelActionResponse,
    StatusResponse,
)
from .views import CANONICAL_VIEWS, FLUX_VIEW_SIZE, read_camera_guides

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

generator = ImageGenerator()

# In-memory job tracking (jobs do not survive a container restart)
jobs: Dict[str, JobResponse] = {}
# Image files of completed jobs, in seed order
results: Dict[str, List[str]] = {}

# Only one heavy generation may own the GPU at a time
generation_semaphore = threading.Semaphore(config.MAX_CONCURRENT_JOBS)

ACTIVE_STATUSES = ("queued", "downloading_model", "running")
FLUX_STEPS = 4
FLUX_GUIDANCE = 1.0


def _supports_views() -> bool:
    return config.CRM_ENABLED or config.FLUX2_KLEIN_ENABLED


@asynccontextmanager
async def lifespan(_app: FastAPI):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.image_cache_dir, exist_ok=True)
    logger.info(
        "Image supervisor ready (model %s @ %s, downloaded=%s, not loaded into VRAM)",
        config.IMAGE_MODEL_ID,
        generator.resolved_revision or config.IMAGE_MODEL_REVISION,
        generator.is_model_downloaded,
    )
    yield


app = FastAPI(
    title="Ludium Image Worker",
    description="Lazy-loaded, isolated-process reference image generation for image-to-3D",
    lifespan=lifespan,
)


def _model_revision() -> str:
    return generator.resolved_revision or config.IMAGE_MODEL_REVISION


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
    return StatusResponse(
        status="running",
        model_name=config.IMAGE_MODEL_ID,
        model_revision=_model_revision(),
        model_revision_pinned=generator.resolved_revision is not None,
        model_downloaded=generator.is_model_downloaded,
        model_loaded=generator.is_model_loaded,
        gpu_available=gpu_info["gpu_available"],
        active_jobs=sum(1 for j in jobs.values() if j.status in ACTIVE_STATUSES),
        vram_total_mb=gpu_info["vram_total_mb"],
        vram_used_mb=gpu_info["vram_used_mb"],
        free_vram_mb=gpu_info["free_vram_mb"],
        supports_views=_supports_views(),
        supports_guided_views=config.FLUX2_KLEIN_ENABLED,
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
        message="Image model weights cached; the model is loaded into VRAM per generation job",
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
        message="No image process is running; VRAM is not held",
        model_loaded=False,
    )


def _run_job(job_id: str, params: Dict):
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
            # The weights are cached now, so the exact commit is known
            job.model_revision = _model_revision()

            def on_progress(value: float, stage: str):
                if job.status == "running":
                    job.progress = max(job.progress, min(value, 0.99))

            paths = generator.run_isolated_generation(job_id, params, on_progress)
            results[job_id] = paths
            job.result_count = len(paths)
            job.status = "completed"
            job.progress = 1.0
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
async def generate(request: GenerateImagesRequest, background_tasks: BackgroundTasks):
    if config.CRM_ENABLED:
        raise HTTPException(status_code=501, detail="This worker generates six views from an image at /generate/views")
    if request.num_images > config.MAX_IMAGES_PER_JOB:
        raise HTTPException(
            status_code=400,
            detail=f"At most {config.MAX_IMAGES_PER_JOB} images per job",
        )
    default_steps, default_guidance = (FLUX_STEPS, FLUX_GUIDANCE) if config.FLUX2_KLEIN_ENABLED else (30, 6.0)
    seed = request.seed if request.seed is not None else random.randint(0, 2**31 - 1)
    seeds = [(seed + i) % 2**32 for i in range(request.num_images)]
    job = JobResponse(
        job_id=str(uuid.uuid4()),
        status="queued",
        progress=0.0,
        seed=seed,
        seeds=seeds,
        model_name=config.IMAGE_MODEL_ID,
        model_revision=_model_revision(),
    )
    jobs[job.job_id] = job
    params = {
        "prompt": request.prompt,
        "negative_prompt": request.negative_prompt,
        "width": request.width,
        "height": request.height,
        "num_steps": request.num_steps if request.num_steps is not None else default_steps,
        "guidance_scale": request.guidance_scale if request.guidance_scale is not None else default_guidance,
        "seeds": seeds,
    }
    background_tasks.add_task(_run_job, job.job_id, params)
    return job


@app.post("/generate/views", response_model=JobResponse)
async def generate_views(
    request: Request,
    background_tasks: BackgroundTasks,
    seed: int | None = Query(default=None, ge=0, le=2**32 - 1),
    view: str | None = Query(default=None),
):
    if not _supports_views():
        raise HTTPException(status_code=501, detail="Select an image worker that supports six views")
    if view is not None and view not in CANONICAL_VIEWS:
        raise HTTPException(
            status_code=422,
            detail=f"View must be one of: {', '.join(CANONICAL_VIEWS)}",
        )
    guided = request.headers.get("content-type", "").split(";", 1)[0].strip().lower() == "application/zip"
    if guided and not config.FLUX2_KLEIN_ENABLED:
        raise HTTPException(422, "This worker cannot use orthographic camera guides")
    limit_mib = 25 if guided else 20
    limit = limit_mib * 1024 * 1024
    payload = bytearray()
    async for chunk in request.stream():
        if len(payload) + len(chunk) > limit:
            raise HTTPException(400, f"View input must be between 1 byte and {limit_mib} MiB")
        payload += chunk
    if not payload:
        raise HTTPException(400, f"View input must be between 1 byte and {limit_mib} MiB")
    try:
        guides = read_camera_guides(bytes(payload)) if guided else None
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    seed = seed if seed is not None else random.randint(0, 2**31 - 1)
    requested_views = (view,) if view is not None else CANONICAL_VIEWS
    seeds = [seed] * len(requested_views)
    job = JobResponse(
        job_id=str(uuid.uuid4()),
        status="queued",
        progress=0.0,
        seed=seed,
        seeds=seeds,
        model_name=config.IMAGE_MODEL_ID,
        model_revision=_model_revision(),
        views=requested_views,
        generation_parameters={"camera_guides": "orthographic_mesh"} if guided else {},
    )
    jobs[job.job_id] = job
    params = {
        "source_image": None if guided else bytes(payload),
        "camera_guides": guides,
        "seeds": seeds,
        "width": FLUX_VIEW_SIZE,
        "height": FLUX_VIEW_SIZE,
        "num_steps": FLUX_STEPS,
        "guidance_scale": FLUX_GUIDANCE,
        "views": requested_views,
    }
    background_tasks.add_task(_run_job, job.job_id, params)
    return job


@app.get("/jobs/{job_id}", response_model=JobResponse)
async def get_job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/jobs/{job_id}/result/{index}")
async def get_job_result(job_id: str, index: int):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    if job.status != "completed":
        raise HTTPException(status_code=409, detail=f"Result not ready (status: {job.status})")
    paths = results.get(job_id, [])
    if index < 0 or index >= len(paths):
        raise HTTPException(status_code=404, detail=f"Job has {len(paths)} images; no index {index}")
    if not os.path.exists(paths[index]):
        raise HTTPException(status_code=404, detail="Result file not found")
    return FileResponse(path=paths[index], media_type="image/png", filename=os.path.basename(paths[index]))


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
