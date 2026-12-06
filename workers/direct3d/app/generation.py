"""Run the coarse and refinement stages in an isolated CUDA process."""

import gc
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import subprocess
from threading import Lock
import time

from PIL import Image

from .checkpoints import CACHE_DIR, CHECKPOINT


class Cancelled(Exception):
    pass


def _foreground(image: Image.Image) -> Image.Image:
    if "A" in image.getbands() and image.getchannel("A").getextrema()[0] < 255:
        foreground = image.convert("RGBA")
    else:
        from rembg import new_session, remove

        foreground = remove(image.convert("RGB"), session=new_session("u2netp", providers=["CPUExecutionProvider"]))
    if not foreground.getchannel("A").getbbox():
        raise ValueError("The reference image has no visible subject")
    return foreground


def _generate(image, destination, seed, settings, report):
    """The process exits after export so its CUDA allocations are released."""
    try:
        import torch
        import trimesh
        from direct3d import Direct3DV3Pipeline
        from vecshape import VecShapePipeline

        if not torch.cuda.is_available():
            raise RuntimeError("The geometry worker needs an NVIDIA CUDA GPU")
        report.put(("progress", 0.06, "foreground"))
        foreground = _foreground(image)

        report.put(("progress", 0.12, "vecshape"))
        vecshape = VecShapePipeline.from_pretrained(CACHE_DIR / "vecshape").to("cuda")
        vecshape.vision = {**vecshape.vision, "model": str(CACHE_DIR / "dinov2"), "revision": None}
        guide_target = settings["target_faces"] if settings["mode"] == "coarse_mesh" else None
        coarse = vecshape(foreground, num_latents=4096, num_inference_steps=50, guidance_scale=5.0,
                          seed=seed, target_faces=guide_target)
        mesh = trimesh.Trimesh(coarse.vertices, coarse.faces, process=False)
        if mesh.is_empty:
            raise RuntimeError("VecShape produced an empty mesh")
        if settings["mode"] == "coarse_mesh":
            mesh.export(destination, file_type="glb")
            report.put(("done", len(mesh.faces)))
            return
        # Release the coarse stage before loading the refiner and its image encoder.
        del coarse, vecshape
        gc.collect()
        torch.cuda.empty_cache()

        report.put(("progress", 0.60, "direct3d"))
        model = CACHE_DIR / "direct3d-512"
        pipeline = Direct3DV3Pipeline.from_single_file(
            model / CHECKPOINT, config_repo=model, resolution=512,
            image_encoder=str(CACHE_DIR / "dinov3"), torch_dtype=torch.float16, local_files_only=True,
        ).to("cuda")

        def on_step(_stage, completed, total):
            report.put(("progress", 0.65 + 0.29 * completed / max(1, total), "direct3d"))

        refined = pipeline(
            foreground, mesh, resolution=512, num_inference_steps=settings["num_steps"],
            guidance_scale=settings["guidance_scale"], max_tokens=settings["max_tokens"],
            target_faces=settings["target_faces"], background_removed=True, seed=seed, on_sampling_step=on_step,
        )
        if refined.is_empty:
            raise RuntimeError("Direct3D-V3 produced an empty mesh")
        report.put(("progress", 0.97, "export"))
        refined.export(destination, file_type="glb")
        report.put(("done", len(refined.faces)))
    except Exception as exc:
        report.put(("error", str(exc)))


class Supervisor:
    def __init__(self) -> None:
        self.context = mp.get_context("spawn")
        self.active = {}
        self.lock = Lock()

    @property
    def loaded(self) -> bool:
        with self.lock:
            return any(process.is_alive() for process in self.active.values())

    def cancel(self, job_id) -> bool:
        with self.lock:
            process = self.active.get(job_id)
            if process is not None and process.is_alive():
                process.terminate()
                return True
        return False

    def run(self, job_id, image, destination: Path, seed, settings, timeout, is_cancelled, progress):
        report = self.context.Queue()
        process = self.context.Process(target=_generate, args=(image, destination, seed, settings, report), daemon=True)
        started = False
        try:
            with self.lock:
                if is_cancelled():
                    raise Cancelled()
                process.start()
                started = True
                self.active[job_id] = process
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if is_cancelled():
                    raise Cancelled()
                try:
                    kind, *data = report.get(timeout=1)
                except Empty:
                    if not process.is_alive():
                        raise RuntimeError(f"Geometry process exited with code {process.exitcode}")
                    continue
                if kind == "progress":
                    progress(*data)
                elif kind == "error":
                    raise RuntimeError(data[0])
                elif kind == "done" and destination.is_file():
                    return data[0]
                else:
                    raise RuntimeError("Geometry process returned without a GLB")
            raise TimeoutError(f"Geometry generation exceeded {timeout} seconds")
        finally:
            if started:
                process.join(timeout=3)
                if process.is_alive():
                    process.kill()
                    process.join()
                with self.lock:
                    self.active.pop(job_id, None)
            report.close()


def gpu_status() -> dict:
    try:
        row = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits",
        ], text=True, timeout=5).splitlines()[0]
        total, used, free = (int(value) for value in row.split(","))
        return {"gpu_available": True, "vram_total_mb": total, "vram_used_mb": used, "free_vram_mb": free}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {"gpu_available": False, "vram_total_mb": 0, "vram_used_mb": 0, "free_vram_mb": 0}
