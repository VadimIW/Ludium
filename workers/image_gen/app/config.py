import os
import re

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class Config:
    # Stable Diffusion XL base 1.0 (CreativeML Open RAIL++-M: commercial use allowed).
    # Any diffusers text-to-image checkpoint works (AutoPipelineForText2Image).
    IMAGE_MODEL_ID = os.environ.get("IMAGE_MODEL_ID", "stabilityai/stable-diffusion-xl-base-1.0")
    # A 40-character commit pins the weights exactly. A branch name ("main") is resolved to its
    # commit on the first download; that commit is cached and reported in /status, so every
    # generated reference records the exact weights it came from.
    IMAGE_MODEL_REVISION = os.environ.get("IMAGE_MODEL_REVISION", "main")
    # Weight variant to download ("fp16" halves the download and VRAM; "" = default weights)
    IMAGE_MODEL_VARIANT = os.environ.get("IMAGE_MODEL_VARIANT", "fp16")
    MODEL_CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", "/models")
    HF_HOME = os.environ.get("HF_HOME", "/models/huggingface")
    OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "/outputs")
    MAX_CONCURRENT_JOBS = int(os.environ.get("MAX_CONCURRENT_JOBS", "1"))
    # Includes model load (from disk into VRAM) and every image of the batch
    GENERATION_TIMEOUT_SECS = int(os.environ.get("GENERATION_TIMEOUT_SECS", "900"))
    MAX_IMAGES_PER_JOB = int(os.environ.get("MAX_IMAGES_PER_JOB", "4"))

    @property
    def revision_is_pinned(self) -> bool:
        return bool(_SHA_RE.match(self.IMAGE_MODEL_REVISION))

    @property
    def _repo_dir_name(self) -> str:
        return self.IMAGE_MODEL_ID.replace("/", "--")

    @property
    def image_cache_dir(self) -> str:
        return os.path.join(self.MODEL_CACHE_DIR, "image")

    @property
    def resolved_pointer_path(self) -> str:
        """Records which commit a branch revision resolved to on the first download."""
        return os.path.join(
            self.image_cache_dir, f"{self._repo_dir_name}@{self.IMAGE_MODEL_REVISION}.resolved"
        )

    def model_dir_for(self, commit: str) -> str:
        return os.path.join(self.image_cache_dir, f"{self._repo_dir_name}@{commit}")


config = Config()
