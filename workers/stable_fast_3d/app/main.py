import uuid
import logging
from typing import Dict, Optional
from fastapi import FastAPI, BackgroundTasks, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from PIL import Image
import io
import os

from .models import HealthResponse, JobResponse
from .generator import SF3DGenerator
from .config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Ludium Stable Fast 3D Worker")
generator = SF3DGenerator()

# In-memory job tracking
jobs: Dict[str, JobResponse] = {}

@app.on_event("startup")
async def startup_event():
    logger.info("Starting Stable Fast 3D Worker")
    gpu_info = generator.get_gpu_info()
    logger.info(f"GPU Info: {gpu_info}")
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

@app.get("/health", response_model=HealthResponse)
async def health_check():
    gpu_info = generator.get_gpu_info()
    return HealthResponse(
        status="ok",
        model_loaded=generator.model is not None,
        gpu_available=gpu_info["gpu_available"],
        vram_total_mb=gpu_info["vram_total_mb"],
        vram_used_mb=gpu_info["vram_used_mb"]
    )

def process_image_to_3d(job_id: str, image_bytes: bytes):
    try:
        jobs[job_id].status = "running"
        jobs[job_id].progress = 0.5
        
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        result_path = generator.generate_from_image(image)
        
        jobs[job_id].status = "completed"
        jobs[job_id].progress = 1.0
        jobs[job_id].result_url = result_path
    except Exception as e:
        logger.error(f"Job {job_id} failed: {e}")
        jobs[job_id].status = "failed"
        jobs[job_id].error = str(e)

@app.post("/generate/image-to-3d", response_model=JobResponse)
async def generate_image_to_3d(
    background_tasks: BackgroundTasks,
    image: UploadFile = File(...)
):
    job_id = str(uuid.uuid4())
    job = JobResponse(job_id=job_id, status="queued", progress=0.0)
    jobs[job_id] = job
    
    image_bytes = await image.read()
    background_tasks.add_task(process_image_to_3d, job_id, image_bytes)
    
    return job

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
        raise HTTPException(status_code=400, detail="Result not ready")
        
    if not os.path.exists(job.result_url):
        raise HTTPException(status_code=404, detail="Result file not found")
        
    return FileResponse(
        path=job.result_url,
        media_type="model/gltf-binary",
        filename=os.path.basename(job.result_url)
    )

@app.delete("/jobs/{job_id}")
async def cancel_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if jobs[job_id].status in ["queued", "running"]:
        jobs[job_id].status = "failed"
        jobs[job_id].error = "Cancelled by user"
        
    return {"status": "cancelled"}
