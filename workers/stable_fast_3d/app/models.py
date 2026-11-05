from pydantic import BaseModel
from typing import Optional

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    vram_total_mb: int
    vram_used_mb: int

class JobResponse(BaseModel):
    job_id: str
    status: str
    progress: float
    result_url: Optional[str] = None
    error: Optional[str] = None
