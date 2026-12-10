import os
import re

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_FLUX_MODEL = "black-forest-labs/FLUX.2-klein-4B"
_FLUX_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"


class Config:
    IMAGE_MODEL_ID = os.environ.get("IMAGE_MODEL_ID", _FLUX_MODEL)
    IMAGE_WORKER_MODE = os.environ.get(
        "IMAGE_WORKER_MODE", "flux2_klein" if IMAGE_MODEL_ID == _FLUX_MODEL else "standard",
    )
    CRM_ENABLED = IMAGE_WORKER_MODE == "crm"
    FLUX2_KLEIN_ENABLED = IMAGE_WORKER_MODE == "flux2_klein"
    FLUX_RUNTIME = os.environ.get("IMAGE_FLUX_RUNTIME", "staged_cuda")
    CRM_SOURCE = os.environ.get("CRM_SOURCE", "/opt/crm")
    # A 40-character commit pins the weights exactly. A branch name ("main") is resolved to its
    # commit on the first download; that commit is cached and reported in /status, so every
    # generated reference records the exact weights it came from.
    IMAGE_MODEL_REVISION = os.environ.get(
        "IMAGE_MODEL_REVISION", _FLUX_REVISION if IMAGE_MODEL_ID == _FLUX_MODEL else "main",
    )
    # Weight variant to download ("fp16" halves the download and VRAM; "" = default weights)
    IMAGE_MODEL_VARIANT = os.environ.get("IMAGE_MODEL_VARIANT", "" if FLUX2_KLEIN_ENABLED else "fp16")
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
