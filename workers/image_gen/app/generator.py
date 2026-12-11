"""
Reference image generation supervisor.

The API process never imports torch or touches CUDA. Each job runs in a freshly spawned
process that loads the diffusion pipeline, renders
every requested image, saves PNGs and exits, so the CUDA context and all VRAM are released
when the job finishes (or is cancelled / killed).
"""
import logging
from io import BytesIO
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time
from typing import Callable, Dict, List, Optional

from .config import config
from .views import (
    CANONICAL_VIEWS, finish_guided_view, flux_view_anchor, flux_view_prompt,
    guide_conditioning, guided_view_prompt, prompted_view_edit_prompt,
)
from .texture_views import read_texture_view_inputs, run_texture_view_pipeline

logger = logging.getLogger(__name__)

_DOWNLOAD_MARKER = ".ludium_download_complete"
PROCESS_EXIT_GRACE_SECS = 0.5
PROCESS_TERMINATE_WAIT_SECS = 0.5
PROCESS_KILL_WAIT_SECS = 0.5


class GenerationCancelled(Exception):
    pass


def _image_prompts(params: Dict, views, count: int) -> list[str]:
    if params.get("camera_guides") is not None:
        return [guided_view_prompt(view) for view in views[:count]]
    if params.get("view_edit") is not None:
        return [prompted_view_edit_prompt(**params["view_edit"])] * count
    if params.get("source_image") is not None:
        return [flux_view_prompt(view) for view in views[:count]]
    return [params["prompt"]] * count


def _validate_safetensors_shards(model_dir: str) -> None:
    # Treat a weight manifest as data. Each shard must be a regular file in its component.
    for component in ("text_encoder", "transformer", "vae"):
        directory = Path(model_dir) / component
        if directory.is_symlink():
            raise ValueError(f"Invalid FLUX model directory: {component}")
        for manifest in directory.glob("*.safetensors.index.json"):
            if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 16 * 1024 * 1024:
                raise ValueError(f"Invalid FLUX weight manifest: {manifest.name}")
            weight_map = json.loads(manifest.read_bytes()).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"Empty FLUX weight manifest: {manifest.name}")
            filenames = weight_map.values()
            if not all(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9._-]+\.safetensors", name) for name in filenames):
                raise ValueError(f"Invalid shard name in {manifest.name}")
            for name in set(filenames):
                shard = directory / name
                if shard.is_symlink() or not shard.is_file():
                    raise ValueError(f"Missing regular FLUX weight shard: {name}")


def _isolated_generate_worker(model_dir: str, params: Dict, output_paths: List[str], result_queue):
    """Runs inside a spawned subprocess. Communicates only through `result_queue`."""

    worker_started = time.perf_counter()
    process_started = params.get("_process_started_at", worker_started)
    request_started = params.get("_request_started_at", process_started)

    def report_timing(phase: str, started: float):
        result_queue.put({
            "type": "timing",
            "phase": phase,
            "duration_ms": max(0, round((time.perf_counter() - started) * 1000)),
        })

    def report_duration(phase: str, duration: float):
        result_queue.put({"type": "timing", "phase": phase, "duration_ms": max(0, round(duration * 1000))})

    def progress(value: float, stage: str):
        result_queue.put({"type": "progress", "value": value, "stage": stage})

    try:
        report_duration("worker_entry", time.perf_counter() - worker_started)
        torch_started = time.perf_counter()
        import torch
        report_timing("torch_import", torch_started)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available inside the image worker container")

        clay_anchor = params.get("white_clay_anchor")
        if clay_anchor is not None:
            # The 4B editor peaks around 9 GiB at 768px. Other processes may share this card.
            free, total = torch.cuda.mem_get_info()
            budget = min(9600 * 1024**2, free - 1024**3)
            if budget <= 0:
                raise RuntimeError("Insufficient free GPU memory for the white-clay reference")
            torch.cuda.set_per_process_memory_fraction(budget / total)
        progress(0.02, "loading_model")
        source_image = params.get("source_image")
        guides = params.get("camera_guides")
        texture_view = params.get("texture_view")
        texture_guidance = params.get("texture_guidance")
        views = params.get("views", CANONICAL_VIEWS)
        if source_image is not None and config.CRM_ENABLED:
            crm_import_started = time.perf_counter()
            from .crm import generate_views
            report_timing("pipeline_import", crm_import_started)
            inference_started = time.perf_counter()
            report_timing("request_to_image_pipeline", request_started)
            generate_views(model_dir, source_image, params["seeds"][0], output_paths, progress, views)
            report_timing("inference", inference_started)
            if output_paths and os.path.isfile(output_paths[0]):
                report_duration("first_png", time.perf_counter() - process_started)
            report_duration("worker_total", time.perf_counter() - worker_started)
            result_queue.put({"type": "result", "success": True, "output_paths": output_paths})
            return

        pipeline_import_started = time.perf_counter()
        if config.FLUX2_KLEIN_ENABLED:
            from diffusers import Flux2KleinPipeline
            generation_pipeline_type = Flux2KleinPipeline
            if texture_view is not None:
                from diffusers import Flux2KleinInpaintPipeline

                generation_pipeline_type = Flux2KleinInpaintPipeline
        else:
            from diffusers import AutoPipelineForText2Image
            generation_pipeline_type = AutoPipelineForText2Image
        report_timing("pipeline_import", pipeline_import_started)

        prompts = _image_prompts(params, views, len(output_paths))
        texture_inputs = (
            read_texture_view_inputs(
                texture_view["image"], texture_view["mask"], texture_view["reference"],
            )
            if texture_view is not None else None
        )
        texture_layout = None
        texture_reference = texture_inputs[2] if texture_inputs is not None else None
        if texture_reference is not None and texture_view.get("mesh_camera"):
            from .texture_views import material_reference
            texture_reference = material_reference(
                texture_reference, texture_view["mesh_camera"], texture_view.get("reference_camera")
            )
            if texture_view.get("material_hint"):
                from PIL import Image
                # The first conditioning image remains the neutral mesh camera. This optional
                # second image describes colours measured on reviewed neighbouring surfaces.
                with Image.open(BytesIO(texture_view["material_hint"])) as hint:
                    texture_reference = hint.convert("RGB")
        if texture_guidance is not None:
            from PIL import Image

            with Image.open(BytesIO(texture_guidance["layout_png"])) as decoded:
                texture_layout = decoded.convert("RGB").copy()
            with Image.open(BytesIO(texture_guidance["reference_png"])) as decoded:
                texture_reference = decoded.copy()
        embeddings, negative = None, None
        staged_cuda = config.FLUX2_KLEIN_ENABLED and config.FLUX_RUNTIME == "staged_cuda"
        if config.FLUX2_KLEIN_ENABLED:
            validation_started = time.perf_counter()
            _validate_safetensors_shards(model_dir)
            report_timing("checkpoint_validation", validation_started)
            if staged_cuda:
                from .flux_cuda import load_staged_flux

                pipe, embeddings, negative = load_staged_flux(
                    generation_pipeline_type,
                    model_dir,
                    prompts,
                    params["guidance_scale"],
                    request_started,
                    report_timing,
                    text_pipeline_type=Flux2KleinPipeline if texture_view is not None else None,
                    cache_fixed_prompt=clay_anchor is not None,
                )
            elif config.FLUX_RUNTIME == "offload":
                weights_load_started = time.perf_counter()
                pipe = generation_pipeline_type.from_pretrained(
                    model_dir, torch_dtype=torch.bfloat16, use_safetensors=True, local_files_only=True,
                )
                report_timing("weights_load", weights_load_started)
            else:
                raise ValueError(f"Unsupported IMAGE_FLUX_RUNTIME: {config.FLUX_RUNTIME}")
        else:
            weights_load_started = time.perf_counter()
            load_kwargs = {"torch_dtype": torch.float16, "use_safetensors": True}
            if params["variant"]:
                load_kwargs["variant"] = params["variant"]
            pipe = AutoPipelineForText2Image.from_pretrained(model_dir, **load_kwargs)
            report_timing("weights_load", weights_load_started)

        device_setup_started = time.perf_counter()
        if config.FLUX2_KLEIN_ENABLED:
            if not staged_cuda:
                pipe.enable_model_cpu_offload()
            conditioning = {"image": flux_view_anchor(source_image)} if source_image is not None else {}
            if clay_anchor is not None:
                from PIL import Image
                with Image.open(BytesIO(clay_anchor)) as decoded:
                    conditioning = {"image": decoded.convert("RGB")}
        else:
            pipe.to("cuda")
            conditioning = {"negative_prompt": params["negative_prompt"] or None}

        pipe.set_progress_bar_config(disable=True)
        # Decoding a 1024px latent is the VRAM peak; tiling keeps it well below the UNet's
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        elif clay_anchor is not None and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        report_timing("device_setup", device_setup_started)

        count = len(output_paths)
        steps = params["num_steps"]
        inference_seconds = 0.0
        output_seconds = 0.0
        for index, path in enumerate(output_paths):
            base = 0.1 + 0.9 * index / count
            prompt = prompts[index]
            guide = None
            if guides is not None:
                from PIL import Image

                with Image.open(BytesIO(guides[views[index]])) as decoded:
                    guide = decoded.copy()
                conditioning = {"image": guide_conditioning(guide)}
            prompt_inputs = {"prompt": prompt}
            if embeddings is not None:
                prompt_inputs = {"prompt_embeds": embeddings[prompt], "negative_prompt_embeds": negative}

            def on_step_end(_pipe, step, _timestep, callback_kwargs, base=base):
                progress(base + 0.9 * (step + 1) / (steps * count), f"image_{index + 1}_of_{count}")
                return callback_kwargs

            generator = torch.Generator(device="cuda").manual_seed(params["seeds"][index])
            if index == 0:
                report_timing("request_to_image_pipeline", request_started)
            inference_started = time.perf_counter()
            with torch.inference_mode():
                if texture_inputs is not None:
                    image = run_texture_view_pipeline(
                        pipe,
                        prompt_inputs=prompt_inputs,
                        image=texture_inputs[0],
                        mask_image=texture_inputs[1],
                        image_reference=texture_reference,
                        generator=generator,
                        num_inference_steps=steps,
                        guidance_scale=params["guidance_scale"],
                        callback_on_step_end=on_step_end,
                        layout=texture_layout,
                        raw_style=texture_view.get("raw_style", False),
                    )
                else:
                    image = pipe(
                        width=params["width"],
                        height=params["height"],
                        num_inference_steps=steps,
                        guidance_scale=params["guidance_scale"],
                        generator=generator,
                        callback_on_step_end=on_step_end,
                        **prompt_inputs,
                        **conditioning,
                    ).images[0]
            # Diffusers model CPU offload transfers weights inside the inference call.
            inference_seconds += time.perf_counter() - inference_started
            report_duration("inference", inference_seconds)

            output_started = time.perf_counter()
            if guide is not None and texture_inputs is None:
                if params.get("polar_material_guides") and views[index] in ("top", "bottom"):
                    from .material_guidance import combine_detail

                    base_color = guide_conditioning(guide)
                    image = Image.composite(combine_detail(image, base_color), base_color, guide.getchannel("A"))
                else:
                    image = finish_guided_view(guide, image)
            if texture_view and texture_view.get("raw_style"):
                from PIL.PngImagePlugin import PngInfo
                metadata = PngInfo()
                metadata.add_itxt("ludium.mesh_paint", json.dumps({
                    "preset_revision": "mesh-base-color-v1", "camera": texture_view.get("mesh_camera"),
                    "seed": params["seeds"][index], "steps": steps, "guidance_scale": params["guidance_scale"],
                    "strength": 1.0, "effective_prompt": prompt,
                    "material_reference": "approved_view" if texture_view.get("reference_camera") else
                        "surface_neighbours" if texture_view.get("material_hint") else "concept",
                }))
                image.save(path, format="PNG", pnginfo=metadata)
            else:
                image.save(path, format="PNG")
            if not os.path.isfile(path) or os.path.getsize(path) == 0:
                raise RuntimeError(f"Image {index + 1} was not written")
            output_seconds += time.perf_counter() - output_started
            report_duration("output_processing", output_seconds)
            if index == 0:
                report_duration("first_png", time.perf_counter() - process_started)

        report_duration("worker_total", time.perf_counter() - worker_started)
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


def _allow_patterns(variant: str, *, flux2_klein: bool = False) -> List[str]:
    """Fetch one Diffusers layout, excluding duplicate single-file weights."""
    if flux2_klein:
        return [
            "model_index.json", "scheduler/*", "text_encoder/*.json", "text_encoder/*.safetensors",
            "tokenizer/*", "transformer/*.json", "transformer/*.safetensors", "vae/*.json", "vae/*.safetensors",
        ]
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
                allow_patterns=["pixel-diffusion.pth"] if config.CRM_ENABLED else _allow_patterns(
                    config.IMAGE_MODEL_VARIANT, flux2_klein=config.FLUX2_KLEIN_ENABLED,
                ),
            )
            required_file = "pixel-diffusion.pth" if config.CRM_ENABLED else "model_index.json"
            if not os.path.isfile(os.path.join(model_dir, required_file)):
                raise RuntimeError(f"Downloaded snapshot has no {required_file}: {model_dir}")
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
            if proc is None or not proc.is_alive():
                return False
            self._stop_process(proc)
            return not proc.is_alive()

    @staticmethod
    def _stop_process(proc: mp.Process, allow_graceful_exit: bool = False) -> bool:
        """Reap a child promptly, escalating when it doesn't finish or honor termination."""
        if proc.pid is None:
            return True
        if allow_graceful_exit and proc.is_alive():
            proc.join(timeout=PROCESS_EXIT_GRACE_SECS)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=PROCESS_TERMINATE_WAIT_SECS)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=PROCESS_KILL_WAIT_SECS)
        if not proc.is_alive():
            proc.join(timeout=0)
            return True
        return False

    @staticmethod
    def _remove_partial_outputs(output_paths: List[str]) -> None:
        for path in output_paths:
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("Could not remove partial image result %s", path, exc_info=True)

    @staticmethod
    def _notify_timing(on_timing: Optional[Callable[[str, int], None]], phase: str, duration: float):
        if on_timing is not None:
            on_timing(phase, max(0, round(duration * 1000)))

    def run_isolated_generation(
        self,
        job_id: str,
        params: Dict,
        on_progress: Callable[[float, str], None],
        on_timing: Optional[Callable[[str, int], None]] = None,
    ) -> List[str]:
        """Renders `len(params['seeds'])` images; returns their paths in seed order."""
        output_paths: List[str] = []
        result_queue = None
        proc = None
        process_started = None
        result: Optional[Dict] = None
        started = False
        try:
            checkpoint_started = time.perf_counter()
            try:
                model_dir = self.ensure_model_downloaded()
            finally:
                self._notify_timing(on_timing, "checkpoint_prepare", time.perf_counter() - checkpoint_started)

            with self._lock:
                if job_id in self._cancelled:
                    raise GenerationCancelled()
                still_running = [process for process in self._active.values() if process.is_alive()]
                if still_running:
                    raise RuntimeError("Another image generation process still owns the worker GPU")
                for stale_job in list(self._active):
                    if not self._active[stale_job].is_alive():
                        self._active.pop(stale_job).join(timeout=0)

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

            spawn_started = time.perf_counter()
            with self._lock:
                if job_id in self._cancelled:
                    raise GenerationCancelled()
                process_started = time.perf_counter()
                worker_params["_process_started_at"] = process_started
                proc.start()
                started = True
                self._active[job_id] = proc
            self._notify_timing(on_timing, "process_spawn", time.perf_counter() - spawn_started)
            logger.info("Job %s: spawned image process pid=%s", job_id, proc.pid)

            deadline = time.monotonic() + config.GENERATION_TIMEOUT_SECS
            while result is None:
                if job_id in self._cancelled:
                    raise GenerationCancelled()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Image generation exceeded {config.GENERATION_TIMEOUT_SECS}s")
                try:
                    msg = result_queue.get(timeout=min(0.25, remaining))
                except queue.Empty:
                    if job_id in self._cancelled:
                        raise GenerationCancelled()
                    if not proc.is_alive():
                        raise RuntimeError(
                            f"Image process exited with code {proc.exitcode} without a result "
                            "(possible crash or out-of-memory kill)"
                        )
                    continue
                message_type = msg.get("type")
                if message_type == "progress":
                    on_progress(float(msg["value"]), str(msg.get("stage", "")))
                elif message_type == "timing":
                    phase = msg.get("phase")
                    duration_ms = msg.get("duration_ms")
                    if isinstance(phase, str) and isinstance(duration_ms, int) and duration_ms >= 0:
                        self._notify_timing(on_timing, phase, duration_ms / 1000)
                else:
                    result = msg

            if not result.get("success"):
                raise RuntimeError(result.get("error", "Unknown image worker error"))
            return list(result["output_paths"])
        finally:
            reaped = True
            if started and proc is not None and process_started is not None:
                process_cleanup_started = time.perf_counter()
                with self._lock:
                    reaped = self._stop_process(
                        proc,
                        allow_graceful_exit=result is not None and result.get("success") is True,
                    )
                    if reaped:
                        self._active.pop(job_id, None)
                    self._cancelled.discard(job_id)
                if reaped:
                    process_cleanup_finished = time.perf_counter()
                    self._notify_timing(on_timing, "process_exit", process_cleanup_finished - process_cleanup_started)
                    self._notify_timing(on_timing, "process_lifetime", process_cleanup_finished - process_started)
                    logger.info("Job %s: image process exited (code %s)", job_id, proc.exitcode)
                else:
                    logger.error("Job %s: image process %s did not exit after terminate/kill", job_id, proc.pid)
                if not reaped and result is not None and result.get("success") is True:
                    raise RuntimeError(f"Image process {proc.pid} did not exit; its GPU memory may still be in use")
            else:
                with self._lock:
                    self._cancelled.discard(job_id)
            if reaped and (result is None or result.get("success") is not True):
                self._remove_partial_outputs(output_paths)
            if result_queue is not None:
                result_queue.close()

    def get_gpu_info(self) -> dict:
        return _query_nvidia_smi()
