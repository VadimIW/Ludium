import hashlib
import logging
import os
import random
import threading
import time
import uuid
from contextlib import asynccontextmanager
from io import BytesIO
from PIL import Image
from typing import Dict, List

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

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
from . import white_clay
from .texture_views import (
    MAX_TEXTURE_UPLOAD_BYTES,
    read_texture_view_inputs,
    texture_view_prompt,
    visible_palette_prompt,
)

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
    gpu_info = await run_in_threadpool(generator.get_gpu_info)
    return HealthResponse(
        status="ok",
        model_loaded=generator.is_model_loaded,
        gpu_available=gpu_info["gpu_available"],
        vram_total_mb=gpu_info["vram_total_mb"],
        vram_used_mb=gpu_info["vram_used_mb"],
    )


@app.get("/status", response_model=StatusResponse)
async def get_status():
    gpu_info = await run_in_threadpool(generator.get_gpu_info)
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
        supports_view_edits=config.FLUX2_KLEIN_ENABLED,
        supports_texture_views=config.FLUX2_KLEIN_ENABLED,
        supports_raw_texture_views=config.FLUX2_KLEIN_ENABLED,
        supports_material_guidance=config.FLUX2_KLEIN_ENABLED,
        supports_polar_material_guides=config.FLUX2_KLEIN_ENABLED,
        supports_white_clay=config.FLUX2_KLEIN_ENABLED,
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
    has_active_jobs = any(job.status in ACTIVE_STATUSES for job in jobs.values())
    if has_active_jobs or generator.is_model_loaded:
        raise HTTPException(
            status_code=409,
            detail="A generation is queued or running; wait for it to finish or cancel it via DELETE /jobs/{id}",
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
        if config.FLUX2_KLEIN_ENABLED:
            job.generation_parameters["runtime"] = config.FLUX_RUNTIME
        try:
            if not generator.is_model_downloaded:
                job.status = "downloading_model"

            def on_progress(value: float, stage: str):
                if job.status == "running":
                    job.progress = max(job.progress, min(value, 0.99))

            def on_timing(phase: str, duration_ms: int):
                job.timings_ms[phase] = duration_ms
                if phase in ("white_clay_prompt_cache_hit", "white_clay_prompt_cache_write"):
                    job.generation_parameters["prompt_cache"] = "hit" if phase.endswith("_hit") else "written"
                if phase == "checkpoint_prepare" and job.status != "cancelled" and generator.is_model_downloaded:
                    job.status = "running"
                    job.progress = 0.02
                    job.model_revision = _model_revision()

            paths = generator.run_isolated_generation(job_id, params, on_progress, on_timing)
            if job.status == "cancelled":
                generator._remove_partial_outputs(paths)
                return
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


def _serialize_png(image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _prepare_material_guidance(image, mask, reference, view: str, reference_mode: str):
    """Build CPU guidance once in the supervisor and pass only its PNGs to the child."""
    from .material_guidance import build_guidance

    guidance = build_guidance(image, mask, reference, view, reference_mode)
    return guidance, _serialize_png(guidance.layout), _serialize_png(guidance.reference)


def _prepare_pole_guides(bundle, artwork, requested):
    from PIL import Image, ImageOps
    from .material_guidance import color_polar_guide

    guides = read_camera_guides(bundle)
    with Image.open(BytesIO(artwork)) as original:
        if max(original.size) > 8192:
            raise ValueError("The material reference is too large")
        style = ImageOps.exif_transpose(original).convert("RGBA")
        style.thumbnail((512, 512), Image.Resampling.LANCZOS)
    for role in requested:
        if role in ("top", "bottom"):
            with Image.open(BytesIO(guides[role])) as geometry:
                guides[role] = _serialize_png(color_polar_guide(geometry, style))
    return guides


@app.post("/generate", response_model=JobResponse)
async def generate(request: GenerateImagesRequest, background_tasks: BackgroundTasks):
    request_started = time.perf_counter()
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
        "_request_started_at": request_started,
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


@app.post("/generate/white-clay", response_model=JobResponse)
async def generate_white_clay(background_tasks: BackgroundTasks, image: UploadFile = File(...),
                              seed: int | None = Form(default=None, ge=0, le=2**32 - 1)):
    started = time.perf_counter()
    try:
        if not config.FLUX2_KLEIN_ENABLED:
            raise HTTPException(501, "White clay requires the FLUX.2 Klein worker")
        data = await image.read(20 * 1024 * 1024 + 1)
        if not 0 < len(data) <= 20 * 1024 * 1024:
            raise HTTPException(413, "Reference images must be between 1 byte and 20 MiB")
        try:
            anchor = await run_in_threadpool(white_clay.prepare_anchor, data)
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            raise HTTPException(422, f"Invalid white-clay reference: {error}") from error
    finally:
        await image.close()
    seed = random.getrandbits(32) if seed is None else seed
    job = JobResponse(job_id=str(uuid.uuid4()), status="queued", progress=0.0, seed=seed, seeds=[seed],
                      model_name=config.IMAGE_MODEL_ID, model_revision=_model_revision(),
                      generation_parameters={"surface_reference": "flux_white_clay", "recipe_revision": 1,
                                             "source_sha256": hashlib.sha256(data).hexdigest(),
                                             "num_steps": FLUX_STEPS, "guidance_scale": FLUX_GUIDANCE,
                                             "resolution": white_clay.SIZE})
    params = {"_request_started_at": started, "white_clay_anchor": anchor, "prompt": white_clay.PROMPT,
              "negative_prompt": "", "seeds": [seed], "width": white_clay.SIZE, "height": white_clay.SIZE,
              "num_steps": FLUX_STEPS, "guidance_scale": FLUX_GUIDANCE}
    jobs[job.job_id] = job
    background_tasks.add_task(_run_job, job.job_id, params)
    return job


@app.post("/generate/views", response_model=JobResponse)
async def generate_views(
    request: Request,
    background_tasks: BackgroundTasks,
    seed: int | None = Query(default=None, ge=0, le=2**32 - 1),
    view: str | None = Query(default=None),
):
    request_started = time.perf_counter()
    if not _supports_views():
        raise HTTPException(status_code=501, detail="Select an image worker that supports six views")
    if view is not None and view not in CANONICAL_VIEWS:
        raise HTTPException(
            status_code=422,
            detail=f"View must be one of: {', '.join(CANONICAL_VIEWS)}",
        )
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    with_palette = content_type == "multipart/form-data"
    guided = with_palette or content_type == "application/zip"
    if guided and not config.FLUX2_KLEIN_ENABLED:
        raise HTTPException(422, "This worker cannot use orthographic camera guides")
    requested_views = (view,) if view is not None else CANONICAL_VIEWS
    payload = bytearray()
    try:
        if with_palette:
            async with request.form(max_files=2, max_fields=0) as form:
                if set(form.keys()) != {"guides", "reference"}:
                    raise HTTPException(422, "Send both the camera guides and the material reference file")
                files = []
                for key, limit in (("guides", 25*1024*1024), ("reference", 20*1024*1024)):
                    upload = form[key]
                    if not hasattr(upload, "read"):
                        raise HTTPException(422, f"{key} must be a file")
                    data = await upload.read(limit+1)
                    if not 0 < len(data) <= limit:
                        raise HTTPException(400, f"{key} is empty or too large")
                    files.append(data)
                guides = await run_in_threadpool(_prepare_pole_guides, *files, requested_views)
        else:
            limit_mib = 25 if guided else 20
            limit = limit_mib * 1024 * 1024
            async for chunk in request.stream():
                if len(payload) + len(chunk) > limit:
                    raise HTTPException(400, f"View input must be between 1 byte and {limit_mib} MiB")
                payload += chunk
            if not payload:
                raise HTTPException(400, f"View input must be between 1 byte and {limit_mib} MiB")
            guides = read_camera_guides(bytes(payload)) if guided else None
    except (ValueError, OSError) as exc:
        raise HTTPException(422, str(exc)) from exc
    seed = seed if seed is not None else random.randint(0, 2**31 - 1)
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
        "_request_started_at": request_started,
        "source_image": None if guided else bytes(payload),
        "camera_guides": guides,
        "seeds": seeds,
        "width": FLUX_VIEW_SIZE,
        "height": FLUX_VIEW_SIZE,
        "num_steps": FLUX_STEPS,
        "guidance_scale": FLUX_GUIDANCE,
        "views": requested_views,
    }
    if with_palette:
        params["polar_material_guides"] = True
        job.generation_parameters["polar_material"] = "concept_palette"
    background_tasks.add_task(_run_job, job.job_id, params)
    return job


@app.post("/generate/views/edit", response_model=JobResponse)
async def generate_view_edit(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    view: str = Form(...),
    prompt: str = Form(default=""),
    negative_prompt: str = Form(default=""),
    seed: int | None = Form(default=None, ge=0, le=2**32 - 1),
):
    request_started = time.perf_counter()
    if not config.FLUX2_KLEIN_ENABLED:
        raise HTTPException(status_code=501, detail="Prompted camera edits require the FLUX.2 Klein worker")
    if view not in CANONICAL_VIEWS:
        raise HTTPException(
            status_code=422,
            detail=f"View must be one of: {', '.join(CANONICAL_VIEWS)}",
        )

    prompt = prompt.strip()
    negative_prompt = negative_prompt.strip()
    if not prompt and not negative_prompt:
        raise HTTPException(status_code=422, detail="Enter a positive or negative prompt")
    if len(prompt) > 1000 or len(negative_prompt) > 1000:
        raise HTTPException(status_code=422, detail="Each prompt must be at most 1000 characters")

    try:
        payload = await image.read(20 * 1024 * 1024 + 1)
    finally:
        await image.close()
    if not 1 <= len(payload) <= 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="The reference image must be between 1 byte and 20 MiB")

    seed = seed if seed is not None else random.randint(0, 2**31 - 1)
    views = (view,)
    job = JobResponse(
        job_id=str(uuid.uuid4()),
        status="queued",
        progress=0.0,
        seed=seed,
        seeds=[seed],
        model_name=config.IMAGE_MODEL_ID,
        model_revision=_model_revision(),
        views=views,
        generation_parameters={"view_edit": True},
    )
    jobs[job.job_id] = job
    params = {
        "_request_started_at": request_started,
        "prompt": "",
        "negative_prompt": "",
        "source_image": payload,
        "camera_guides": None,
        "views": views,
        "view_edit": {
            "positive_prompt": prompt,
            "negative_prompt": negative_prompt,
        },
        "seeds": [seed],
        "width": FLUX_VIEW_SIZE,
        "height": FLUX_VIEW_SIZE,
        "num_steps": FLUX_STEPS,
        "guidance_scale": FLUX_GUIDANCE,
    }
    background_tasks.add_task(_run_job, job.job_id, params)
    return job


@app.post("/generate/texture-view", response_model=JobResponse)
async def generate_texture_view(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
    reference: UploadFile = File(...),
    prompt: str = Form(...),
    seed: int | None = Form(default=None, ge=0, le=2**32 - 1),
    view: str | None = Form(default=None),
    reference_mode: str | None = Form(default=None),
    raw_style: bool = Form(default=False),
    mesh_camera: str | None = Form(default=None),
    reference_camera: str | None = Form(default=None),
    material_hint: UploadFile | None = File(default=None),
):
    request_started = time.perf_counter()
    if not config.FLUX2_KLEIN_ENABLED:
        raise HTTPException(status_code=501, detail="Texture views require the FLUX.2 Klein worker")

    if (view is None) != (reference_mode is None):
        raise HTTPException(status_code=422, detail="view and reference_mode must be provided together")
    if raw_style and view is not None:
        raise HTTPException(status_code=422, detail="Raw mesh painting uses the neutral frame and common style reference")
    if mesh_camera is not None and (not raw_style or mesh_camera not in CANONICAL_VIEWS):
        raise HTTPException(status_code=422, detail="Invalid calibrated paint camera")
    if reference_camera is not None and (reference_camera != mesh_camera or material_hint is not None):
        raise HTTPException(status_code=422, detail="A camera reference must match the paint camera and be its sole style image")
    if material_hint is not None and (not raw_style or mesh_camera not in ("left","right","top","bottom")):
        raise HTTPException(status_code=422, detail="Invalid camera for the measured material reference")
    if view is not None and view not in CANONICAL_VIEWS:
        raise HTTPException(
            status_code=422,
            detail=f"View must be one of: {', '.join(CANONICAL_VIEWS)}",
        )
    if reference_mode is not None and reference_mode not in ("view", "material"):
        raise HTTPException(status_code=422, detail="reference_mode must be 'view' or 'material'")

    try:
        prompt = texture_view_prompt(prompt)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    uploads = {"image": image, "mask": mask, "reference": reference}
    if material_hint is not None:
        uploads["material_hint"] = material_hint
    payloads = {}
    try:
        for name, upload in uploads.items():
            payload = await upload.read(MAX_TEXTURE_UPLOAD_BYTES + 1)
            if not 1 <= len(payload) <= MAX_TEXTURE_UPLOAD_BYTES:
                raise HTTPException(status_code=400, detail=f"{name} must be between 1 byte and 20 MiB")
            payloads[name] = payload
    finally:
        for upload in uploads.values():
            await upload.close()

    try:
        texture_image, paint_mask, reference_image = read_texture_view_inputs(
            payloads["image"], payloads["mask"], payloads["reference"],
            preserve_reference_alpha=view is not None,
        )
        if "material_hint" in payloads:
            with Image.open(BytesIO(payloads["material_hint"])) as hint:
                if hint.format != "PNG" or hint.size != texture_image.size:
                    raise ValueError("Material reference must match the calibrated frame")
                prompt += visible_palette_prompt(hint,paint_mask,mesh_camera)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    material_guidance = None
    if view is not None:
        material_guidance = await run_in_threadpool(
            _prepare_material_guidance,
            texture_image,
            paint_mask,
            reference_image,
            view,
            reference_mode,
        )
        guidance, layout_png, guidance_reference_png = material_guidance

    seed = seed if seed is not None else random.randint(0, 2**31 - 1)
    job = JobResponse(
        job_id=str(uuid.uuid4()),
        status="queued",
        progress=0.0,
        seed=seed,
        seeds=[seed],
        model_name=config.IMAGE_MODEL_ID,
        model_revision=_model_revision(),
        generation_parameters=(
            {
                "texture_view": True,
                "strength": 1.0,
                "requested_reference_mode": reference_mode,
                "reference_mode": guidance.mode,
                "silhouette_iou": guidance.silhouette_iou,
                "aspect_agreement": guidance.aspect_agreement,
                "view": view,
            }
            if material_guidance is not None else {"texture_view": True, "strength": 1.0,
                **({"raw_style":True,"mesh_camera":mesh_camera,
                    "surface_reference":"approved_view" if reference_camera else "projected_neighbours" if material_hint else "concept"} if raw_style else {})}
        ),
    )
    jobs[job.job_id] = job
    params = {
        "_request_started_at": request_started,
        "prompt": prompt,
        "source_image": None,
        "camera_guides": None,
        "texture_view": {
            "image": payloads["image"],
            "mask": payloads["mask"],
            "reference": payloads["reference"],
            **({"raw_style":True,"mesh_camera":mesh_camera} if raw_style else {}),
            **({"reference_camera":reference_camera} if reference_camera else {}),
            **({"material_hint":payloads["material_hint"]} if material_hint else {}),
        },
        "seeds": [seed],
        "width": texture_image.width,
        "height": texture_image.height,
        "num_steps": FLUX_STEPS,
        "guidance_scale": FLUX_GUIDANCE,
    }
    if material_guidance is not None:
        params["texture_guidance"] = {
            "layout_png": layout_png,
            "reference_png": guidance_reference_png,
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
