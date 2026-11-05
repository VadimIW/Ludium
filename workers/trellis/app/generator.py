"""
TRELLIS generation supervisor.

The API process never imports torch or touches CUDA. Each generation runs in a freshly
spawned process that loads TRELLIS, generates, exports a GLB and exits, so the CUDA
context and all VRAM are released when the job finishes (or is cancelled/killed).
"""
import logging
import multiprocessing as mp
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from contextlib import nullcontext
from typing import Callable, Dict, List, Optional

from PIL import Image

from .config import config
from .models import GenerationConfig

logger = logging.getLogger(__name__)

_DOWNLOAD_MARKER = ".ludium_download_complete"


class GenerationCancelled(Exception):
    pass


def _place_on_gpu(pipeline, all_models: Dict, names: List[str]):
    """Keeps only `names` on the GPU; every other model goes back to CPU RAM.

    `pipeline.models` is narrowed to the phase's models because Pipeline.device returns the
    device of the first model that has a `device` attribute, which would otherwise be a
    TRELLIS model parked on the CPU.
    """
    import torch

    for name, model in all_models.items():
        model.to("cuda" if name in names else "cpu")
    pipeline.models = {k: all_models[k] for k in names}
    torch.cuda.empty_cache()


def _isolated_generate_worker(
    image_paths: List[str],
    model_dir: str,
    params: Dict,
    output_path: str,
    result_queue,
):
    """Runs inside a spawned subprocess. Communicates only through `result_queue`.

    Mirrors TrellisImageTo3DPipeline.run / run_multi_image, but moves each model to the GPU
    only for the phase that needs it. Keeping every model resident (pipeline.cuda()) peaks
    at the full 16 GB of an RTX 4080 and runs out of memory in the mesh decoder.
    """

    def progress(value: float, stage: str):
        result_queue.put({"type": "progress", "value": value, "stage": stage})

    try:
        os.environ.setdefault("SPCONV_ALGO", "native")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available inside the TRELLIS worker container")

        progress(0.05, "loading_model")
        from trellis.pipelines import TrellisImageTo3DPipeline
        from trellis.utils import postprocessing_utils

        pipeline = TrellisImageTo3DPipeline.from_pretrained(model_dir)
        # Radiance-field output is never requested; free its weights entirely
        pipeline.models.pop("slat_decoder_rf", None)
        all_models = dict(pipeline.models)

        multi = len(image_paths) > 1
        ss_params = {"steps": params["num_steps"], "cfg_strength": params["guidance_scale"]}
        slat_params = {
            "steps": params["slat_num_steps"],
            "cfg_strength": params["slat_guidance_scale"],
        }

        def multi_image_ctx(sampler_name: str, sampler_params: Dict, defaults: Dict):
            if not multi:
                return nullcontext()
            steps = {**defaults, **sampler_params}.get("steps")
            return pipeline.inject_sampler_multi_image(
                sampler_name, len(image_paths), steps, mode="stochastic"
            )

        with torch.no_grad():
            images = [
                pipeline.preprocess_image(Image.open(p).convert("RGBA")) for p in image_paths
            ]

            progress(0.15, "encoding_image")
            _place_on_gpu(pipeline, all_models, ["image_cond_model"])
            cond = pipeline.get_cond(images)
            if multi:
                cond["neg_cond"] = cond["neg_cond"][:1]
            torch.manual_seed(params["seed"])

            progress(0.2, "sampling_structure")
            _place_on_gpu(pipeline, all_models, ["sparse_structure_flow_model", "sparse_structure_decoder"])
            with multi_image_ctx(
                "sparse_structure_sampler", ss_params, pipeline.sparse_structure_sampler_params
            ):
                coords = pipeline.sample_sparse_structure(cond, 1, ss_params)

            progress(0.35, "sampling_latent")
            _place_on_gpu(pipeline, all_models, ["slat_flow_model"])
            with multi_image_ctx("slat_sampler", slat_params, pipeline.slat_sampler_params):
                slat = pipeline.sample_slat(cond, coords, slat_params)
            del cond, coords

            progress(0.5, "decoding_mesh")
            _place_on_gpu(pipeline, all_models, ["slat_decoder_mesh"])
            meshes = pipeline.models["slat_decoder_mesh"](slat)

            progress(0.6, "decoding_gaussians")
            _place_on_gpu(pipeline, all_models, ["slat_decoder_gs"])
            gaussians = pipeline.models["slat_decoder_gs"](slat)
            del slat

            # Only the decoded outputs stay on the GPU for texture baking
            _place_on_gpu(pipeline, all_models, [])

        progress(0.7, "exporting_glb")
        glb = postprocessing_utils.to_glb(
            gaussians[0],
            meshes[0],
            simplify=params["glb_simplify"],
            texture_size=params["glb_texture_size"],
            verbose=False,
        )
        glb.export(output_path)

        if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
            raise RuntimeError("TRELLIS export produced no GLB file")

        result_queue.put({"type": "result", "success": True, "output_path": output_path})
    except Exception as exc:  # noqa: BLE001 - every failure must reach the supervisor
        message = str(exc)
        # torch raises OutOfMemoryError for allocator OOM but a plain RuntimeError
        # ("CUDA driver error: out of memory") when expandable segments hit the driver limit
        if "out of memory" in message.lower():
            message = f"CUDA_OOM: {message}"
        logger.error("[TRELLIS worker pid=%s] generation failed: %s", os.getpid(), message, exc_info=True)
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


class TrellisGenerator:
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
    def is_model_downloaded(self) -> bool:
        return os.path.isfile(os.path.join(config.model_dir, _DOWNLOAD_MARKER))

    def ensure_model_downloaded(self) -> str:
        """Downloads the pinned checkpoint into the persistent volume (no GPU involved)."""
        with self._download_lock:
            if self.is_model_downloaded:
                return config.model_dir
            from huggingface_hub import snapshot_download

            logger.info(
                "Downloading %s @ %s into %s",
                config.TRELLIS_MODEL_ID,
                config.TRELLIS_MODEL_REVISION,
                config.model_dir,
            )
            os.makedirs(config.model_dir, exist_ok=True)
            snapshot_download(
                repo_id=config.TRELLIS_MODEL_ID,
                revision=config.TRELLIS_MODEL_REVISION,
                local_dir=config.model_dir,
            )
            if not os.path.isfile(os.path.join(config.model_dir, "pipeline.json")):
                raise RuntimeError(
                    f"Downloaded snapshot has no pipeline.json: {config.model_dir}"
                )
            with open(os.path.join(config.model_dir, _DOWNLOAD_MARKER), "w") as f:
                f.write(config.TRELLIS_MODEL_REVISION)
            return config.model_dir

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
        images: List[Image.Image],
        gen_config: GenerationConfig,
        seed: int,
        on_progress: Callable[[float, str], None],
    ) -> str:
        if not images:
            raise ValueError("At least one input image is required")
        if gen_config.output_format.lower() != "glb":
            raise ValueError("Only GLB output is supported")

        model_dir = self.ensure_model_downloaded()

        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        output_path = os.path.join(config.OUTPUT_DIR, f"{job_id}.glb")
        image_paths = []
        for img in images:
            path = os.path.join(config.OUTPUT_DIR, f"input_{job_id}_{uuid.uuid4().hex}.png")
            img.save(path)
            image_paths.append(path)

        params = {
            "seed": seed,
            "num_steps": gen_config.num_steps,
            "guidance_scale": gen_config.guidance_scale,
            "slat_num_steps": gen_config.slat_num_steps,
            "slat_guidance_scale": gen_config.slat_guidance_scale,
            "glb_simplify": config.GLB_SIMPLIFY,
            "glb_texture_size": config.GLB_TEXTURE_SIZE,
        }

        result_queue = self._ctx.Queue()
        proc = self._ctx.Process(
            target=self._worker_target,
            args=(image_paths, model_dir, params, output_path, result_queue),
            daemon=True,
        )
        with self._lock:
            if job_id in self._cancelled:
                raise GenerationCancelled()
            self._active[job_id] = proc
        proc.start()
        logger.info("Job %s: spawned TRELLIS process pid=%s", job_id, proc.pid)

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
                    # One last read in case the result arrived just before exit
                    try:
                        result = result_queue.get(timeout=2.0)
                    except queue.Empty:
                        raise RuntimeError(
                            f"TRELLIS process exited with code {proc.exitcode} without a result "
                            "(possible crash or out-of-memory kill)"
                        )
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"TRELLIS generation exceeded {config.GENERATION_TIMEOUT_SECS}s"
                    )
        finally:
            if proc.is_alive():
                proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)
            with self._lock:
                self._active.pop(job_id, None)
            for p in image_paths:
                try:
                    os.remove(p)
                except OSError:
                    pass
            logger.info("Job %s: TRELLIS process exited (code %s)", job_id, proc.exitcode)

        if not result.get("success"):
            raise RuntimeError(result.get("error", "Unknown TRELLIS worker error"))
        return result["output_path"]

    def get_gpu_info(self) -> dict:
        return _query_nvidia_smi()
