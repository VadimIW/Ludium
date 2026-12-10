import io
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.generation import Cancelled, Supervisor
from tests.fake_workers import slow_worker, successful_worker


def reference_image() -> bytes:
    image = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(image, format="PNG")
    return image.getvalue()


def test_generation_records_parameters_and_serves_glb(tmp_path, monkeypatch):
    def run(job_id, image, destination, seed, settings, timeout, is_cancelled, progress, on_timing=None):
        assert image.size == (32, 32)
        assert not is_cancelled()
        assert seed == 73
        assert settings["resolution"] == 512
        assert settings["num_steps"] == 18
        progress(0.6, "direct3d")
        on_timing("vecshape_inference", 18)
        destination.write_bytes(b"glTF-test-result")
        return 12

    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "ensure_checkpoints", lambda *args, **kwargs: None)
    monkeypatch.setattr(main.runner, "run", run)

    with TestClient(main.app) as client:
        response = client.post("/generate/image-to-3d", data={"seed": 73, "num_steps": 18},
                               files={"image": ("reference.png", reference_image(), "image/png")})
        assert response.status_code == 200
        submitted = response.json()
        assert submitted["status"] == "queued"
        completed = client.get(f"/jobs/{submitted['job_id']}").json()
        assert completed["status"] == "completed"
        assert completed["generation_parameters"]["triangles"] == 12
        assert completed["generation_parameters"]["coarse_model"] == main.VEC_SHAPE
        assert completed["timings_ms"]["request_image"] >= 0
        assert completed["timings_ms"]["checkpoint_prepare"] >= 0
        assert completed["timings_ms"]["vecshape_inference"] == 18
        assert client.get(completed["result_url"]).content == b"glTF-test-result"
        assert not list(tmp_path.glob("*.partial.glb"))


def test_invalid_reference_is_rejected():
    with TestClient(main.app) as client:
        response = client.post("/generate/image-to-3d",
                               files={"image": ("bad.png", b"not an image", "image/png")})
        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid reference image"


def test_cancellation_prevents_publishing_glb(tmp_path, monkeypatch):
    def run(job_id, image, destination, seed, settings, timeout, is_cancelled, progress, on_timing=None):
        destination.write_bytes(b"glTF-cancelled-result")
        assert main.cancel(job_id)["status"] == "cancelled"
        assert is_cancelled()
        return 12

    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "ensure_checkpoints", lambda *args, **kwargs: None)
    monkeypatch.setattr(main.runner, "run", run)

    with TestClient(main.app) as client:
        response = client.post("/generate/image-to-3d",
                               files={"image": ("reference.png", reference_image(), "image/png")})
        job_url = f"/jobs/{response.json()['job_id']}"
        assert client.get(job_url).json()["status"] == "cancelled"
        assert client.get(f"{job_url}/result").status_code == 409
        assert not list(tmp_path.iterdir())


def test_model_unload_refuses_a_queued_geometry_job():
    job = main.Job(job_id="pending-unload", seed=1, generation_parameters={})
    main.jobs[job.job_id] = job
    try:
        with TestClient(main.app) as client:
            response = client.post("/model/unload")
        assert response.status_code == 409
        assert main.jobs[job.job_id].status == "queued"
    finally:
        main.jobs.pop(job.job_id, None)


def test_model_load_preserves_full_default_and_accepts_coarse_stage(monkeypatch):
    loaded_modes = []

    def ensure(mode, on_timing=None):
        loaded_modes.append(mode)

    monkeypatch.setattr(main, "ensure_checkpoints", ensure)

    with TestClient(main.app) as client:
        full = client.post("/model/load")
        coarse = client.post("/model/load?mode=coarse_mesh")

    assert full.status_code == 200
    assert full.json()["message"] == "Geometry checkpoints cached"
    assert coarse.status_code == 200
    assert coarse.json()["message"] == "Coarse mesh checkpoints cached"
    assert loaded_modes == ["image_to_3d", "coarse_mesh"]


def test_model_load_refuses_to_change_checkpoints_during_generation(monkeypatch):
    def unexpected_load(*args, **kwargs):
        raise AssertionError("Running generation must own the model cache")

    monkeypatch.setattr(main, "ensure_checkpoints", unexpected_load)
    with main.slot:
        with TestClient(main.app) as client:
            response = client.post("/model/load")

    assert response.status_code == 409


def test_status_preserves_full_default_and_reports_requested_stage(monkeypatch):
    checked_modes = []

    def model_ready(mode):
        checked_modes.append(mode)
        return mode == "coarse_mesh"

    monkeypatch.setattr(main, "model_ready", model_ready)
    monkeypatch.setattr(main, "gpu_status", lambda: {
        "gpu_available": False, "vram_total_mb": 0, "vram_used_mb": 0, "free_vram_mb": 0,
    })

    with TestClient(main.app) as client:
        full = client.get("/status")
        coarse = client.get("/status?mode=coarse_mesh")
        invalid = client.get("/status?mode=unknown")

    assert full.status_code == 200
    assert full.json()["model_downloaded"] is False
    assert coarse.status_code == 200
    assert coarse.json()["model_downloaded"] is True
    assert invalid.status_code == 422
    assert checked_modes == ["image_to_3d", "coarse_mesh"]


def test_canceling_queued_job_does_not_copy_running_jobs_timings(tmp_path, monkeypatch):
    runner = Supervisor(slow_worker)
    monkeypatch.setattr(main, "runner", runner)
    active = main.Job(
        job_id="active-job", status="running", seed=1, generation_parameters={},
    )
    queued = main.Job(
        job_id="queued-job", status="queued", seed=2, generation_parameters={},
        timings_ms={"request_image": 2},
    )
    with main.jobs_lock:
        main.jobs[active.job_id] = active
        main.jobs[queued.job_id] = queued

    progress_seen = threading.Event()
    errors = []

    def cancelled():
        with main.jobs_lock:
            return active.status == "cancelled"

    def run_active_job():
        try:
            runner.run(
                active.job_id,
                Image.new("RGB", (32, 32), "white"),
                tmp_path / "active.glb",
                active.seed,
                {"mode": "image_to_3d"},
                10,
                cancelled,
                lambda _value, _stage: progress_seen.set(),
            )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_active_job)
    try:
        thread.start()
        assert progress_seen.wait(timeout=10)
        runner.record_timing("torch_import", 17)

        with TestClient(main.app) as client:
            queued_response = client.delete(f"/jobs/{queued.job_id}")
            assert queued_response.status_code == 200
            assert queued_response.json()["status"] == "cancelled"
            assert runner.loaded
            assert queued.timings_ms == {"request_image": 2}

            active_response = client.delete(f"/jobs/{active.job_id}")
            assert active_response.status_code == 200
            assert active_response.json()["status"] == "cancelled"

        assert active.timings_ms["process_termination"] >= 0
        assert "torch_import" not in active.timings_ms
    finally:
        with main.jobs_lock:
            active.status = "cancelled"
        runner.cancel(active.job_id)
        if thread.is_alive():
            thread.join(timeout=7)
        with main.jobs_lock:
            main.jobs.pop(active.job_id, None)
            main.jobs.pop(queued.job_id, None)

    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], Cancelled), errors
    assert not runner.loaded


def test_supervisor_reports_timing_and_keeps_model_loaded_until_worker_exit(tmp_path):
    runner = Supervisor(successful_worker)
    progress_seen = threading.Event()
    result = []
    errors = []

    def run():
        try:
            result.append(runner.run(
                "successful-job",
                Image.new("RGB", (32, 32), "white"),
                tmp_path / "successful.glb",
                7,
                {"mode": "image_to_3d"},
                10,
                lambda: False,
                lambda _value, stage: progress_seen.set() if stage == "direct3d" else None,
            ))
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert progress_seen.wait(timeout=10)
    assert runner.loaded
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert not errors
    assert result == [12]
    assert not runner.loaded
    assert (tmp_path / "successful.glb").read_bytes() == b"glTF-supervised-result"
    timings = runner.timings_snapshot()
    assert timings["torch_import"] == 17
    assert timings["process_spawn"] >= 0
    assert timings["process_exit"] >= 0


def test_supervisor_timeout_stops_the_child_and_releases_model():
    runner = Supervisor(slow_worker)
    at = time.monotonic()

    try:
        runner.run(
            "timed-out-job",
            Image.new("RGB", (32, 32), "white"),
            Path("unused.glb"),
            7,
            {"mode": "image_to_3d"},
            0.1,
            lambda: False,
            lambda *_: None,
        )
    except TimeoutError:
        pass
    else:
        raise AssertionError("Expected the worker process to time out")

    assert time.monotonic() - at < 7
    assert not runner.loaded
    assert "process_exit" in runner.timings_snapshot()


def test_supervisor_cancellation_joins_the_child_and_releases_model(tmp_path):
    runner = Supervisor(slow_worker)
    cancelled = threading.Event()
    progress_seen = threading.Event()
    errors = []

    def run():
        try:
            runner.run(
                "cancelled-job",
                Image.new("RGB", (32, 32), "white"),
                tmp_path / "cancelled.glb",
                7,
                {"mode": "image_to_3d"},
                10,
                cancelled.is_set,
                lambda _value, _stage: progress_seen.set(),
            )
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    assert progress_seen.wait(timeout=10)
    assert runner.loaded
    cancelled.set()
    assert runner.cancel("cancelled-job")
    thread.join(timeout=7)

    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], Cancelled)
    assert not runner.loaded
    assert "process_termination" not in runner.timings_snapshot()
    assert "process_exit" in runner.timings_snapshot()
