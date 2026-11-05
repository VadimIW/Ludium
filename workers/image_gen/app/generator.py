"""
Reference image generation supervisor.

Same process model as the TRELLIS worker: the API process never imports torch or touches
CUDA. Each job runs in a freshly spawned process that loads the diffusion pipeline, renders
every requested image, saves PNGs and exits, so the CUDA context and all VRAM are released
when the job finishes (or is cancelled / killed).
"""
import logging
import multiprocessing as mp
import os
import queue
import shutil
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional

from .config import config

logger = logging.getLogger(__name__)

_DOWNLOAD_MARKER = ".ludium_download_complete"


class GenerationCancelled(Exception):
    pass


def _isolated_generate_worker(model_dir: str, params: Dict, output_paths: List[str], result_queue):
    """Runs inside a spawned subprocess. Communicates only through `result_queue`."""

    def progress(value: float, stage: str):
        result_queue.put({"type": "progress", "value": value, "stage": stage})

    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available inside the image worker container")

        progress(0.02, "loading_model")
        from diffusers import AutoPipelineForText2Image

        load_kwargs = {"torch_dtype": torch.float16, "use_safetensors": True}
        if params["variant"]:
            load_kwargs["variant"] = params["variant"]
        pipe = AutoPipelineForText2Image.from_pretrained(model_dir, **load_kwargs)
        pipe.to("cuda")
        pipe.set_progress_bar_config(disable=True)
        # Decoding a 1024px latent is the VRAM peak; tiling keeps it well below the UNet's
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()

        count = len(output_paths)
        steps = params["num_steps"]
        for index, path in enumerate(output_paths):
            base = 0.1 + 0.9 * index / count

            def on_step_end(_pipe, step, _timestep, callback_kwargs, base=base):
                progress(base + 0.9 * (step + 1) / (steps * count), f"image_{index + 1}_of_{count}")
                return callback_kwargs

            generator = torch.Generator(device="cuda").manual_seed(params["seeds"][index])
            with torch.inference_mode():
                image = pipe(
                    prompt=params["prompt"],
                    negative_prompt=params["negative_prompt"] or None,
                    width=params["width"],
                    height=params["height"],
                    num_inference_steps=steps,
                    guidance_scale=params["guidance_scale"],
                    generator=generator,
                    callback_on_step_end=on_step_end,
                ).images[0]
            image.save(path, format="PNG")
            if not os.path.isfile(path) or os.path.getsize(path) == 0:
                raise RuntimeError(f"Image {index + 1} was not written")

        result_queue.put({"type": "result", "success": True, "output_paths": output_paths})
    except Exception as exc:  # noqa: BLE001 - every failure must reach the supervisor
        message = str(exc)
        if "out of memory" in message.lower():
            message = f"CUDA_OOM: {message}"
        logger.error("[image worker pid=%s] generation failed: %s", os.getpid(), message, exc_info=True)
        result_queue.put({"type": "result", "success": False, "error": message})


def _query_nvidia_smi() -> Dict:
    """Actual device VRAM usage, independent of which process holds it."""
    empty = {"gpu_available": False, "vram_total_mb": 0, "vram_used_mb": 0, "free_vram_mb": 0}
    if shutil.which("nvidia-smi") is None:
        return empty
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        total, used, free = (int(x.strip()) for x in out.strip().splitlines()[0].split(","))
        return {"gpu_available": True, "vram_total_mb": total, "vram_used_mb": used, "free_vram_mb": free}
    except Exception as exc:  # noqa: BLE001
        logger.warning("nvidia-smi query failed: %s", exc)
        return empty


def _allow_patterns(variant: str) -> List[str]:
    """Configs, tokenizers and one set of weights (a full SDXL repo holds several)."""
    weights = [f"*.{variant}.safetensors"] if variant else ["*.safetensors"]
    return ["*.json", "*.txt", "tokenizer*/*"] + weights


class ImageGenerator:
    def __init__(self, worker_target: Callable = _isolated_generate_worker):
        # `worker_target` must be importable by the spawned process (tests pass a stub)
        self._worker_target = worker_target
        self._ctx = mp.get_context("spawn")
        self._active: Dict[str, mp.Process] = {}
        self._cancelled: set = set()
        self._lock = threading.Lock()
        self._download_lock = threading.Lock()

    # ---------------- Model weights ----------------

    @property
    def resolved_revision(self) -> Optional[str]:
        """Exact commit of the weights, if known without network access."""
        if config.revision_is_pinned:
            return config.IMAGE_MODEL_REVISION
        try:
            with open(config.resolved_pointer_path) as f:
                commit = f.read().strip()
            return commit or None
        except OSError:
            return None

    @property
    def is_model_downloaded(self) -> bool:
        commit = self.resolved_revision
        return commit is not None and os.path.isfile(
            os.path.join(config.model_dir_for(commit), _DOWNLOAD_MARKER)
        )

    def ensure_model_downloaded(self) -> str:
        """Downloads the weights into the persistent volume (no GPU involved)."""
        with self._download_lock:
            if self.is_model_downloaded:
                return config.model_dir_for(self.resolved_revision)
            from huggingface_hub import HfApi, snapshot_download

            commit = self.resolved_revision
            if commit is None:
                commit = HfApi().model_info(
                    config.IMAGE_MODEL_ID, revision=config.IMAGE_MODEL_REVISION
                ).sha
            model_dir = config.model_dir_for(commit)
            logger.info("Downloading %s @ %s into %s", config.IMAGE_MODEL_ID, commit, model_dir)
            os.makedirs(model_dir, exist_ok=True)
            snapshot_download(
                repo_id=config.IMAGE_MODEL_ID,
                revision=commit,
                local_dir=model_dir,
                allow_patterns=_allow_patterns(config.IMAGE_MODEL_VARIANT),
            )
            if not os.path.isfile(os.path.join(model_dir, "model_index.json")):
                raise RuntimeError(f"Downloaded snapshot has no model_index.json: {model_dir}")
            with open(os.path.join(model_dir, _DOWNLOAD_MARKER), "w") as f:
                f.write(commit)
            if not config.revision_is_pinned:
                with open(config.resolved_pointer_path, "w") as f:
                    f.write(commit)
            return model_dir

    # ---------------- Process lifecycle ----------------

    @property
    def is_model_loaded(self) -> bool:
        """The model is only resident in VRAM while a generation process is alive."""
        with self._lock:
            return any(p.is_alive() for p in self._active.values())

    def cancel(self, job_id: str) -> bool:
        """Kills the generation process for `job_id`; returns True if one was running."""
        with self._lock:
            self._cancelled.add(job_id)
            proc = self._active.get(job_id)
        if proc is not None and proc.is_alive():
            proc.terminate()
            proc.join(timeout=10)
            if proc.is_alive():
                proc.kill()
            return True
        return False

    def run_isolated_generation(
        self,
        job_id: str,
        params: Dict,
        on_progress: Callable[[float, str], None],
    ) -> List[str]:
        """Renders `len(params['seeds'])` images; returns their paths in seed order."""
        model_dir = self.ensure_model_downloaded()

        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        output_paths = [
            os.path.join(config.OUTPUT_DIR, f"{job_id}_{i}.png") for i in range(len(params["seeds"]))
        ]
        worker_params = {**params, "variant": config.IMAGE_MODEL_VARIANT}

        result_queue = self._ctx.Queue()
        proc = self._ctx.Process(
            target=self._worker_target,
            args=(model_dir, worker_params, output_paths, result_queue),
            daemon=True,
        )
        with self._lock:
            if job_id in self._cancelled:
                raise GenerationCancelled()
            self._active[job_id] = proc
        proc.start()
        logger.info("Job %s: spawned image process pid=%s", job_id, proc.pid)

        deadline = time.monotonic() + config.GENERATION_TIMEOUT_SECS
        result: Optional[Dict] = None
        try:
            # Drain the queue while the process runs (avoids join() deadlocks on full pipes)
            while result is None:
                try:
                    msg = result_queue.get(timeout=1.0)
                except queue.Empty:
                    msg = None
                if msg is not None:
                    if msg.get("type") == "progress":
                        on_progress(float(msg["value"]), str(msg.get("stage", "")))
                    else:
                        result = msg
                    continue
                if job_id in self._cancelled:
                    raise GenerationCancelled()
                if not proc.is_alive():
                    try:
                        result = result_queue.get(timeout=2.0)
                    except queue.Empty:
                        raise RuntimeError(
                            f"Image process exited with code {proc.exitcode} without a result "
                            "(possible crash or out-of-memory kill)"
                        )
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Image generation exceeded {config.GENERATION_TIMEOUT_SECS}s"
                    )
        finally:
            if proc.is_alive():
                proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
            with self._lock:
                self._active.pop(job_id, None)
            logger.info("Job %s: image process exited (code %s)", job_id, proc.exitcode)

        if not result.get("success"):
            for p in output_paths:
                try:
                    os.remove(p)
                except OSError:
                    pass
            raise RuntimeError(result.get("error", "Unknown image worker error"))
        return list(result["output_paths"])

    def get_gpu_info(self) -> dict:
        return _query_nvidia_smi()
