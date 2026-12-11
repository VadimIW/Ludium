"""Run the coarse and refinement stages in an isolated CUDA process."""

import gc
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import subprocess
from threading import Lock
import time

from PIL import Image

from .checkpoints import CACHE_DIR, CHECKPOINT, COARSE_MESH_MODE, MULTIVIEW_TO_3D_MODE


class Cancelled(Exception):
    pass


def _report_elapsed(report, phase: str, started: int) -> None:
    report.put(("timing", phase, max(0, (time.perf_counter_ns() - started) // 1_000_000)))


def _foreground(image: Image.Image) -> Image.Image:
    if "A" in image.getbands() and image.getchannel("A").getextrema()[0] < 255:
        foreground = image.convert("RGBA")
    else:
        from .foreground import remove_background

        foreground = remove_background(image)
    if not foreground.getchannel("A").getbbox():
        raise ValueError("The reference image has no visible subject")
    return foreground


def _generate(image, destination, seed, settings, report):
    """The process exits after export so its CUDA allocations are released."""
    request_started = settings.get("_request_started_at_ns", time.perf_counter_ns())
    try:
        coarse_only = settings["mode"] == COARSE_MESH_MODE
        started = time.perf_counter_ns()
        try:
            import torch
        finally:
            _report_elapsed(report, "torch_import", started)

        started = time.perf_counter_ns()
        try:
            import trimesh
        finally:
            _report_elapsed(report, "geometry_imports", started)

        started = time.perf_counter_ns()
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("The geometry worker needs an NVIDIA CUDA GPU")
        finally:
            _report_elapsed(report, "cuda_check", started)
        refinement = settings.get("refinement", "front")
        edited = None
        if settings.get("surface_reference") == "flux_white_clay":
            edited = image["clay"]
            if settings["mode"] == MULTIVIEW_TO_3D_MODE:
                image = {key: value for key, value in image.items() if key != "clay"}
            else:
                image = image["source"]
            free, total = torch.cuda.mem_get_info()
            budget = min(10 * 1024**3, free - 1024**3)
            if budget <= 0:
                raise RuntimeError("Insufficient free GPU memory for Direct3D-V3")
            torch.cuda.set_per_process_memory_fraction(budget / total)
        additional_views = None
        if refinement != "front":
            from .multiview import VIEWS
            if settings["mode"] != MULTIVIEW_TO_3D_MODE or refinement not in ("six", "concept_and_six"):
                raise ValueError("Invalid Direct3D-V3 refinement mode")
            additional_views = {role: _foreground(image[role]) for role in VIEWS}
            if refinement == "concept_and_six":
                image = image["concept"]
        if settings["mode"] == MULTIVIEW_TO_3D_MODE and refinement != "concept_and_six":
            from .multiview import reconstruct
            report.put(("progress", 0.12, "six_view_reconstruction"))
            started = time.perf_counter_ns()
            try:
                mesh, foreground, metadata = reconstruct(image, _foreground)
                report.put(("geometry_metadata", metadata))
            finally:
                _report_elapsed(report, "six_view_reconstruction", started)
        else:
            from vecshape import VecShapePipeline
            report.put(("progress", 0.06, "foreground"))
            started = time.perf_counter_ns()
            try:
                foreground = _foreground(image)
            finally:
                _report_elapsed(report, "reference_prepare", started)

            report.put(("progress", 0.12, "vecshape"))
            started = time.perf_counter_ns()
            try:
                vecshape = VecShapePipeline.from_pretrained(CACHE_DIR / "vecshape")
            finally:
                _report_elapsed(report, "vecshape_load", started)
            started = time.perf_counter_ns()
            try:
                torch.cuda.synchronize()
                vecshape = vecshape.to("cuda")
                torch.cuda.synchronize()
            finally:
                _report_elapsed(report, "vecshape_device_setup", started)
            vecshape.vision = {**vecshape.vision, "model": str(CACHE_DIR / "dinov2"), "revision": None}
            guide_target = settings["target_faces"] if coarse_only else None
            torch.cuda.synchronize()
            _report_elapsed(report, "request_to_vecshape", request_started)

            def on_vecshape_compute(phase):
                _report_elapsed(report, f"request_to_vecshape_{phase}", request_started)

            started = time.perf_counter_ns()
            try:
                coarse = vecshape(foreground, num_latents=4096, num_inference_steps=50, guidance_scale=5.0,
                                  seed=seed, target_faces=guide_target, discard_weights=True,
                                  on_compute_start=on_vecshape_compute)
                torch.cuda.synchronize()
            finally:
                _report_elapsed(report, "vecshape_inference", started)
            started = time.perf_counter_ns()
            try:
                mesh = trimesh.Trimesh(coarse.vertices, coarse.faces, process=False)
                if mesh.is_empty:
                    raise RuntimeError("VecShape produced an empty mesh")
            finally:
                _report_elapsed(report, "coarse_mesh_prepare", started)
            if coarse_only:
                started = time.perf_counter_ns()
                try:
                    mesh.export(destination, file_type="glb")
                finally:
                    _report_elapsed(report, "coarse_glb_export", started)
                report.put(("done", len(mesh.faces)))
                return
            # Release the coarse stage before loading the refiner and its image encoder.
            started = time.perf_counter_ns()
            try:
                del coarse, vecshape
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            finally:
                _report_elapsed(report, "vecshape_memory_release", started)

        if edited is not None:
            from .clay_reference import register_white_clay

            started = time.perf_counter_ns()
            try:
                foreground, registration = register_white_clay(foreground, edited, _foreground(edited).getchannel("A"))
                if additional_views is not None and refinement == "six":
                    additional_views["front"] = foreground
                report.put(("geometry_metadata", {"clay_registration": registration}))
            finally:
                _report_elapsed(report, "clay_registration", started)

        report.put(("progress", 0.60, "direct3d"))
        started = time.perf_counter_ns()
        try:
            from direct3d import Direct3DV3Pipeline
        finally:
            _report_elapsed(report, "direct3d_imports", started)
        model = CACHE_DIR / "direct3d-512"
        started = time.perf_counter_ns()
        try:
            pipeline = Direct3DV3Pipeline.from_single_file(
                model / CHECKPOINT, config_repo=model, resolution=512,
                image_encoder=str(CACHE_DIR / "dinov3"), torch_dtype=torch.float16, local_files_only=True,
            )
        finally:
            _report_elapsed(report, "direct3d_load", started)
        started = time.perf_counter_ns()
        try:
            torch.cuda.synchronize()
            pipeline = pipeline.to("cuda")
            torch.cuda.synchronize()
        finally:
            _report_elapsed(report, "direct3d_cuda_transfer", started)

        def on_step(_stage, completed, total):
            report.put(("progress", 0.65 + 0.29 * completed / max(1, total), "direct3d"))

        torch.cuda.synchronize()
        _report_elapsed(report, "request_to_direct3d", request_started)
        started = time.perf_counter_ns()
        try:
            if additional_views is None:
                refined = pipeline(
                    foreground, mesh, resolution=512, num_inference_steps=settings["num_steps"],
                    guidance_scale=settings["guidance_scale"], max_tokens=settings["max_tokens"],
                    target_faces=settings["target_faces"], background_removed=True, seed=seed, on_sampling_step=on_step,
                    discard_image_encoder=True,
                )
            else:
                from .multiview_refine import refine_views
                refined, details = refine_views(
                    pipeline, mesh, additional_views, seed, settings,
                    concept=foreground if refinement == "concept_and_six" else None,
                    anchor_share=settings["anchor_share"], on_step=on_step,
                )
                report.put(("geometry_metadata", {"multiview_refinement": details}))
            torch.cuda.synchronize()
        finally:
            _report_elapsed(report, "direct3d_inference", started)
        if refined.is_empty:
            raise RuntimeError("Direct3D-V3 produced an empty mesh")
        report.put(("progress", 0.97, "export"))
        started = time.perf_counter_ns()
        try:
            refined.export(destination, file_type="glb")
        finally:
            _report_elapsed(report, "glb_export", started)
        report.put(("done", len(refined.faces)))
    except Exception as exc:
        report.put(("error", str(exc)))


class Supervisor:
    def __init__(self, worker_target=_generate) -> None:
        self.context = mp.get_context("spawn")
        self.worker_target = worker_target
        self.active = {}
        self.lock = Lock()
        self._process_lifecycle_lock = Lock()
        self._timings_ms: dict[str, int] = {}
        self._geometry_metadata: dict = {}

    @property
    def loaded(self) -> bool:
        with self.lock:
            return any(process.is_alive() for process in self.active.values())

    def cancel(self, job_id) -> bool:
        with self.lock:
            process = self.active.get(job_id)
        if process is None:
            return False

        with self._process_lifecycle_lock:
            if not process.is_alive():
                return False
            process.terminate()
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)
            if process.is_alive():
                raise RuntimeError("Geometry process did not exit after cancellation")
        return True

    def reset_timings(self) -> None:
        with self.lock:
            self._timings_ms = {}
            self._geometry_metadata = {}

    def geometry_metadata(self) -> dict:
        with self.lock:
            return self._geometry_metadata.copy()

    def record_timing(self, phase: str, duration_ns: int) -> None:
        with self.lock:
            self._timings_ms[phase] = max(0, duration_ns // 1_000_000)

    def timings_snapshot(self) -> dict[str, int]:
        with self.lock:
            return self._timings_ms.copy()

    def run(self, job_id, image, destination: Path, seed, settings, timeout, is_cancelled, progress,
            on_timing=None):
        report = self.context.Queue()
        process = self.context.Process(
            target=self.worker_target, args=(image, destination, seed, settings, report), daemon=True,
        )
        started = False
        successful_faces = None
        stop_immediately = False
        try:
            with self.lock:
                if is_cancelled():
                    stop_immediately = True
                    raise Cancelled()
                spawn_started = time.perf_counter_ns()
                process.start()
                self._timings_ms["process_spawn"] = max(
                    0, (time.perf_counter_ns() - spawn_started) // 1_000_000,
                )
                started = True
                self.active[job_id] = process
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if is_cancelled():
                    stop_immediately = True
                    raise Cancelled()
                try:
                    kind, *data = report.get(timeout=1)
                except Empty:
                    if is_cancelled():
                        stop_immediately = True
                        raise Cancelled()
                    if not process.is_alive():
                        raise RuntimeError(f"Geometry process exited with code {process.exitcode}")
                    continue
                if kind == "progress":
                    progress(*data)
                elif kind == "geometry_metadata" and len(data) == 1 and isinstance(data[0], dict):
                    with self.lock:
                        self._geometry_metadata.update(data[0])
                elif kind == "timing" and len(data) == 2:
                    with self.lock:
                        self._timings_ms[data[0]] = max(0, int(data[1]))
                    if on_timing is not None:
                        on_timing(data[0], data[1])
                elif kind == "done" and destination.is_file():
                    successful_faces = data[0]
                    break
                elif kind == "error":
                    raise RuntimeError(data[0])
                else:
                    raise RuntimeError("Geometry process returned without a GLB")
            if successful_faces is None:
                stop_immediately = True
                raise TimeoutError(f"Geometry generation exceeded {timeout} seconds")
        finally:
            try:
                if started:
                    with self._process_lifecycle_lock:
                        exit_started = time.perf_counter_ns()
                        process.join(timeout=0 if stop_immediately else 3)
                        if process.is_alive():
                            process.terminate()
                            process.join(timeout=1)
                        if process.is_alive():
                            process.kill()
                            process.join(timeout=1)
                        if process.is_alive():
                            raise RuntimeError("Geometry process did not exit after being stopped")
                        if successful_faces is not None and process.exitcode != 0:
                            successful_faces = None
                            raise RuntimeError(
                                f"Geometry process exited with code {process.exitcode} after reporting a result"
                            )
                    self.record_timing("process_exit", time.perf_counter_ns() - exit_started)
                    with self.lock:
                        self.active.pop(job_id, None)
            finally:
                report.close()
        return successful_faces


def gpu_status() -> dict:
    try:
        row = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits",
        ], text=True, timeout=5).splitlines()[0]
        total, used, free = (int(value) for value in row.split(","))
        return {"gpu_available": True, "vram_total_mb": total, "vram_used_mb": used, "free_vram_mb": free}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {"gpu_available": False, "vram_total_mb": 0, "vram_used_mb": 0, "free_vram_mb": 0}
