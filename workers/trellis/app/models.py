from pydantic import BaseModel
from typing import Optional


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    vram_total_mb: int
    vram_used_mb: int


class StatusResponse(BaseModel):
    status: str
    model_name: str
    model_revision: str
    model_downloaded: bool
    model_loaded: bool
    gpu_available: bool
    active_jobs: int
    vram_total_mb: int
    vram_used_mb: int
    free_vram_mb: int


class ModelActionResponse(BaseModel):
    status: str
    message: str
    model_loaded: bool


class GenerationConfig(BaseModel):
    seed: Optional[int] = None
    output_format: str = "glb"
    # Sparse-structure sampler (TRELLIS defaults: 12 steps, cfg 7.5)
    guidance_scale: float = 7.5
    num_steps: int = 12
    # Structured-latent sampler (TRELLIS defaults: 12 steps, cfg 3.0)
    slat_guidance_scale: float = 3.0
    slat_num_steps: int = 12


class GenerateTextTo3DRequest(GenerationConfig):
    prompt: str


class UnifiedGenerateRequest(GenerationConfig):
    prompt: Optional[str] = None
    image_base64: Optional[str] = None
    mode: Optional[str] = "image-to-3d"


class JobResponse(BaseModel):
    job_id: str
    # queued | downloading_model | running | completed | failed | cancelled
    status: str
    progress: float
    result_url: Optional[str] = None
    error: Optional[str] = None
    # Seed actually used, so results are reproducible even when none was requested
    seed: Optional[int] = None
