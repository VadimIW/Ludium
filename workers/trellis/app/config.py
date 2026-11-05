import os


class Config:
    # Official Microsoft checkpoint, pinned to an exact Hugging Face commit
    TRELLIS_MODEL_ID = os.environ.get("TRELLIS_MODEL_ID", "microsoft/TRELLIS-image-large")
    TRELLIS_MODEL_REVISION = os.environ.get(
        "TRELLIS_MODEL_REVISION", "25e0d31ffbebe4b5a97464dd851910efc3002d96"
    )
    MODEL_CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", "/models")
    HF_HOME = os.environ.get("HF_HOME", "/models/huggingface")
    OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/outputs")
    MAX_CONCURRENT_JOBS = int(os.environ.get("MAX_CONCURRENT_JOBS", "1"))
    # First run includes CUDA extension JIT compilation and model load, so allow generous time
    GENERATION_TIMEOUT_SECS = int(os.environ.get("GENERATION_TIMEOUT_SECS", "1200"))
    # GLB post-processing (see trellis.utils.postprocessing_utils.to_glb)
    GLB_SIMPLIFY = float(os.environ.get("GLB_SIMPLIFY", "0.95"))
    GLB_TEXTURE_SIZE = int(os.environ.get("GLB_TEXTURE_SIZE", "1024"))

    @property
    def model_dir(self) -> str:
        """Local snapshot directory for the pinned model revision."""
        repo = self.TRELLIS_MODEL_ID.replace("/", "--")
        return os.path.join(self.MODEL_CACHE_DIR, "trellis", f"{repo}@{self.TRELLIS_MODEL_REVISION}")


config = Config()
