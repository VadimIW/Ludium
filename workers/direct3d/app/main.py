"""Ludium's single-image geometry worker HTTP API."""

import io
import logging
import os
from pathlib import Path
import secrets
from threading import Lock, Semaphore
import time
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from .checkpoints import (
    COARSE_MESH_MODE, DIRECT3D, DIRECT3D_REVISION, DINO2, DINO2_REVISION, DINO3, DINO3_REVISION,
    IMAGE_TO_3D_MODE, STAGE_CHECKPOINT_FOLDERS, VEC_SHAPE, VEC_SHAPE_REVISION, ensure_checkpoints,
    model_ready,
)
from .generation import Cancelled, Supervisor, gpu_status


logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
app = FastAPI(title="Ludium Geometry Worker")
runner = Supervisor()
slot = Semaphore(1)
guide_slot = Semaphore(1)
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "/outputs"))
TIMEOUT = int(os.environ.get("GENERATION_TIMEOUT_SECS", "1200"))
TARGET_FACES = int(os.environ.get("DIRECT3D_TARGET_FACES", "100000"))
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_GUIDE_MESH_BYTES = 32 * 1024 * 1024
ACTIVE = ("queued", "downloading_model", "running")


class Job(BaseModel):
    job_id: str
    status: str = "queued"
    progress: float = 0
    seed: int
    model_name: str = DIRECT3D
    model_revision: str = DIRECT3D_REVISION
    result_url: str | None = None
    error: str | None = None
    generation_parameters: dict
    timings_ms: dict[str, int] = Field(default_factory=dict)


jobs: dict[str, Job] = {}
jobs_lock = Lock()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": runner.loaded, **gpu_status()}


@app.get("/status")
def status(mode: str = IMAGE_TO_3D_MODE):
    if mode not in STAGE_CHECKPOINT_FOLDERS:
        raise HTTPException(422, f"Unknown geometry generation mode: {mode}")
    with jobs_lock:
        active_jobs = sum(job.status in ACTIVE for job in jobs.values())
    return {**health(), "status": "running", "model_name": DIRECT3D, "model_revision": DIRECT3D_REVISION,
            "model_downloaded": model_ready(mode), "active_jobs": active_jobs,
            "coarse_model": VEC_SHAPE, "resolution": 512}


@app.post("/model/load")
def load_models(mode: str = IMAGE_TO_3D_MODE):
    if mode not in STAGE_CHECKPOINT_FOLDERS:
        raise HTTPException(422, f"Unknown geometry generation mode: {mode}")
    if not slot.acquire(blocking=False):
        raise HTTPException(409, "Wait for the geometry job to finish before preparing checkpoints")
    try:
        with jobs_lock:
            if any(job.status in ACTIVE for job in jobs.values()):
                raise HTTPException(409, "Wait for the geometry job to finish before preparing checkpoints")
        ensure_checkpoints(mode)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"Model download failed: {exc}") from exc
    finally:
        slot.release()
    message = "Coarse mesh checkpoints cached" if mode == COARSE_MESH_MODE else "Geometry checkpoints cached"
    return {"status": "ok", "message": message, "model_loaded": runner.loaded}


@app.post("/model/unload")
def unload_models():
    if not slot.acquire(blocking=False):
        raise HTTPException(409, "A geometry job is active; wait for its process to exit before unloading")
    try:
        with jobs_lock:
            active_job = any(job.status in ACTIVE for job in jobs.values())
        if active_job or runner.loaded:
            raise HTTPException(409, "A geometry job is active; wait for its process to exit before unloading")
    finally:
        slot.release()
    return {"status": "ok", "model_loaded": False}


def _run(job: Job, image: Image.Image, request_started: int):
    with slot:
        temporary = OUTPUT_DIR / f"{job.job_id}.partial.glb"
        final = OUTPUT_DIR / f"{job.job_id}.glb"
        runner.reset_timings()

        def begin(status: str) -> bool:
            with jobs_lock:
                if job.status == "cancelled":
                    return False
                job.status = status
                return True

        def cancelled() -> bool:
            with jobs_lock:
                return job.status == "cancelled"

        def progress(value, stage):
            with jobs_lock:
                if job.status == "running":
                    job.progress = max(job.progress, min(value, 0.99))
                    log.info("%s %s %.0f%%", job.job_id, stage, 100 * job.progress)

        def copy_timings():
            timings = runner.timings_snapshot()
            with jobs_lock:
                job.timings_ms.update(timings)

        def timing(phase, duration_ms):
            with jobs_lock:
                job.timings_ms[phase] = max(0, int(duration_ms))

        def checkpoint_timing(phase, duration_ms):
            timing(phase, duration_ms)

        try:
            if not begin("downloading_model"):
                return
            checkpoint_started = time.perf_counter_ns()
            try:
                mode = job.generation_parameters.get("mode", IMAGE_TO_3D_MODE)
                ensure_checkpoints(mode, on_timing=checkpoint_timing)
            finally:
                runner.record_timing("checkpoint_prepare", time.perf_counter_ns() - checkpoint_started)
                copy_timings()
            if not begin("running"):
                return
            progress(0.02, "starting")
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            settings = {**job.generation_parameters, "_request_started_at_ns": request_started}
            count = runner.run(job.job_id, image, temporary, job.seed, settings, TIMEOUT,
                               cancelled, progress, on_timing=timing)
            copy_timings()
            with jobs_lock:
                if job.status != "cancelled":
                    temporary.replace(final)
                    job.generation_parameters["triangles"] = count
                    job.result_url = f"/jobs/{job.job_id}/result"
                    job.progress = 1
                    job.status = "completed"
        except Cancelled:
            with jobs_lock:
                job.status = "cancelled"
        except Exception as exc:
            copy_timings()
            with jobs_lock:
                if job.status != "cancelled":
                    log.exception("Geometry job %s failed", job.job_id)
                    job.error = str(exc)
                    job.status = "failed"
        finally:
            copy_timings()
            temporary.unlink(missing_ok=True)


def _read_image(data: bytes) -> Image.Image:
    if not 1 <= len(data) <= MAX_IMAGE_BYTES:
        raise HTTPException(413, "Reference images must be at most 20 MiB")
    try:
        with Image.open(io.BytesIO(data)) as decoded:
            if max(decoded.size) > 8192:
                raise HTTPException(413, "Reference images must be at most 8192 pixels per side")
            # Keep camera orientation and palette transparency in the input passed to the subprocess.
            oriented = ImageOps.exif_transpose(decoded)
            return oriented.convert("RGBA" if "A" in oriented.getbands() or "transparency" in oriented.info else "RGB")
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(400, "Invalid reference image") from exc


@app.post("/generate/image-to-3d", response_model=Job)
async def generate(background: BackgroundTasks, image: UploadFile = File(...),
                   seed: int | None = Form(None, ge=0, le=2**32 - 1), output_format: str = Form("glb"),
                   num_steps: int = Form(15, ge=1, le=50), guidance_scale: float = Form(4.0, ge=0, le=20),
                   coarse_only: bool = Form(False)):
    request_started = time.perf_counter_ns()
    if output_format.lower() != "glb":
        raise HTTPException(400, "The geometry worker exports GLB")
    image_started = time.perf_counter_ns()
    source = _read_image(await image.read(MAX_IMAGE_BYTES + 1))
    request_image_ms = max(0, (time.perf_counter_ns() - image_started) // 1_000_000)

    parameters = {
        "mode": "coarse_mesh" if coarse_only else "image_to_3d",
        "coarse_model": VEC_SHAPE, "coarse_model_revision": VEC_SHAPE_REVISION,
        "coarse_num_latents": 4096, "coarse_num_steps": 50, "coarse_guidance_scale": 5.0,
        "coarse_encoder": DINO2, "coarse_encoder_revision": DINO2_REVISION,
        "target_faces": 100000 if coarse_only else TARGET_FACES,
    }
    if not coarse_only:
        parameters.update(image_encoder=DINO3, image_encoder_revision=DINO3_REVISION,
                          resolution=512, num_steps=num_steps, guidance_scale=guidance_scale, max_tokens=75000)
    job = Job(job_id=str(uuid4()), seed=seed if seed is not None else secrets.randbits(32),
              model_name=VEC_SHAPE if coarse_only else DIRECT3D,
              model_revision=VEC_SHAPE_REVISION if coarse_only else DIRECT3D_REVISION,
              generation_parameters=parameters,
              timings_ms={"request_image": request_image_ms})
    with jobs_lock:
        jobs[job.job_id] = job
    background.add_task(_run, job, source, request_started)
    return job


@app.post("/render/view-guides")
def view_guides(mesh: UploadFile = File(...), image: UploadFile = File(...)):
    from .generation import _foreground
    from .view_guides import render_guides

    with guide_slot:
        glb = mesh.file.read(MAX_GUIDE_MESH_BYTES + 1)
        if not 1 <= len(glb) <= MAX_GUIDE_MESH_BYTES:
            raise HTTPException(413, "The guide mesh must be a GLB of at most 32 MiB")
        source = _read_image(image.file.read(MAX_IMAGE_BYTES + 1))
        try:
            bundle = render_guides(glb, _foreground(source))
        except (ValueError, IndexError, OSError) as exc:
            raise HTTPException(422, str(exc)) from exc
    return Response(bundle, media_type="application/zip")


@app.get("/jobs/{job_id}", response_model=Job)
def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Geometry job not found")
        return job.model_copy(deep=True)


@app.get("/jobs/{job_id}/result")
def get_result(job_id: str):
    job = get_job(job_id)
    if job.status != "completed":
        raise HTTPException(409, f"Geometry job is {job.status}")
    path = OUTPUT_DIR / f"{job_id}.glb"
    if not path.is_file():
        raise HTTPException(404, "Geometry result not found")
    return FileResponse(path, media_type="model/gltf-binary", filename=path.name)


@app.delete("/jobs/{job_id}")
def cancel(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "Geometry job not found")
        should_cancel = job.status in ACTIVE
        if should_cancel:
            job.status = "cancelled"
        status = job.status
    if should_cancel:
        cancellation_started = time.perf_counter_ns()
        process_terminated = runner.cancel(job_id)
        if process_terminated:
            duration_ms = max(0, (time.perf_counter_ns() - cancellation_started) // 1_000_000)
            with jobs_lock:
                job.timings_ms["process_termination"] = duration_ms
    return {"status": status}
