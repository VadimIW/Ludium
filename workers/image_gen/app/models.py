from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    gpu_available: bool
    vram_total_mb: int
    vram_used_mb: int


class StatusResponse(BaseModel):
    status: str
    model_name: str
    # Exact commit once known (after the first download), otherwise the configured revision
    model_revision: str
    model_revision_pinned: bool
    model_downloaded: bool
    model_loaded: bool
    gpu_available: bool
    active_jobs: int
    vram_total_mb: int
    vram_used_mb: int
    free_vram_mb: int
    supports_views: bool = False
    supports_guided_views: bool = False
    supports_view_edits: bool = False
    supports_texture_views: bool = False
    supports_raw_texture_views: bool = False
    supports_material_guidance: bool = False
    supports_polar_material_guides: bool = False
    supports_white_clay: bool = False


class ModelActionResponse(BaseModel):
    status: str
    message: str
    model_loaded: bool


class GenerateImagesRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", max_length=4000)
    # Several candidates per request; each image uses seed + index
    num_images: int = Field(default=4, ge=1, le=8)
    width: int = Field(default=1024, ge=512, le=1536)
    height: int = Field(default=1024, ge=512, le=1536)
    num_steps: Optional[int] = Field(default=None, ge=1, le=100)
    guidance_scale: Optional[float] = Field(default=None, ge=0.0, le=20.0)
    seed: Optional[int] = Field(default=None, ge=0, le=2**32 - 1)

    @field_validator("width", "height")
    @classmethod
    def _multiple_of_8(cls, v: int) -> int:
        if v % 8 != 0:
            raise ValueError("width and height must be multiples of 8")
        return v

    @field_validator("prompt")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("prompt must not be blank")
        return v


class JobResponse(BaseModel):
    job_id: str
    # queued | downloading_model | running | completed | failed | cancelled
    status: str
    progress: float
    error: Optional[str] = None
    # Base seed of the batch; image i was generated with seeds[i]
    seed: Optional[int] = None
    seeds: List[int] = []
    # Number of images available at /jobs/{id}/result/{index} once completed
    result_count: int = 0
    model_name: Optional[str] = None
    model_revision: Optional[str] = None
    views: List[str] = Field(default_factory=list)
    generation_parameters: dict = Field(default_factory=dict)
    # Measured phases in milliseconds. first_png spans process start to first file, inference sums
    # pipeline calls including offload transfers, and process_exit spans spawn through child reap.
    # These whole-job and cumulative phases overlap and must not be added together.
    timings_ms: dict[str, int] = Field(default_factory=dict)
