import io
import hashlib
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


def multiview_references(size=64):
    colors = {
        "front": (255, 0, 0, 255),
        "back": (0, 255, 0, 255),
        "left": (0, 0, 255),
        "right": (255, 255, 0, 255),
        "top": (255, 0, 255, 255),
        "bottom": (0, 255, 255, 255),
    }
    references = {}
    for view in main.MULTIVIEW_VIEWS:
        mode = "RGB" if view == "left" else "RGBA"
        image = Image.new(mode, (size, size), colors[view])
        stream = io.BytesIO()
        image.save(stream, format="JPEG" if view == "left" else "PNG")
        references[view] = stream.getvalue()
    return references


def multiview_upload(view, payload):
    extension, content_type = ("jpg", "image/jpeg") if view == "left" else ("png", "image/png")
    return view, (f"{view}.{extension}", payload, content_type)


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


def test_multiview_generation_passes_six_views_and_records_parameters(tmp_path, monkeypatch):
    references = multiview_references()
    expected_hashes = {
        view: hashlib.sha256(payload).hexdigest()
        for view, payload in references.items()
    }
    checked_modes = []
    observed_settings = {}
    geometry_metadata = {"multiview_qa_marker": "from-supervisor"}

    def ensure(mode, on_timing=None):
        checked_modes.append(mode)

    def run(job_id, images, destination, seed, settings, timeout, is_cancelled, progress, on_timing=None):
        assert isinstance(images, dict)
        assert tuple(images) == main.MULTIVIEW_VIEWS
        assert all(image.size == (64, 64) for image in images.values())
        assert images["front"].mode == "RGBA"
        assert images["front"].getpixel((0, 0)) == (255, 0, 0, 255)
        assert images["back"].getpixel((0, 0)) == (0, 255, 0, 255)
        assert images["left"].mode == "RGB"
        assert images["right"].getpixel((0, 0)) == (255, 255, 0, 255)
        assert images["top"].getpixel((0, 0)) == (255, 0, 255, 255)
        assert images["bottom"].getpixel((0, 0)) == (0, 255, 255, 255)
        assert not is_cancelled()
        assert seed == 73
        assert settings["num_steps"] == 15
        assert settings["guidance_scale"] == 4.0
        assert settings["reference_sha256"] == expected_hashes
        assert set(settings) - {"_request_started_at_ns"} == {
            "mode", "coarse_model", "coarse_grid", "reference_views", "reference_sha256",
            "target_faces", "image_encoder", "image_encoder_revision", "resolution",
            "num_steps", "guidance_scale", "max_tokens",
        }
        observed_settings.update(settings)
        progress(0.6, "direct3d")
        destination.write_bytes(b"glTF-multiview-result")
        return 12

    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "ensure_checkpoints", ensure)
    monkeypatch.setattr(main.runner, "run", run)
    monkeypatch.setattr(main.runner, "geometry_metadata", lambda: geometry_metadata, raising=False)
    monkeypatch.setattr(main, "gpu_status", lambda: {
        "gpu_available": False, "vram_total_mb": 0, "vram_used_mb": 0, "free_vram_mb": 0,
    })
    monkeypatch.setattr(main, "model_ready", lambda _mode: True)
    files = [multiview_upload(view, references[view]) for view in main.MULTIVIEW_VIEWS]

    with TestClient(main.app) as client:
        response = client.post("/generate/multiview-to-3d", data={"seed": 73}, files=files)
        assert response.status_code == 200
        submitted = response.json()
        completed = client.get(f"/jobs/{submitted['job_id']}").json()
        status = client.get("/status").json()
        result = client.get(completed["result_url"])

    assert completed["status"] == "completed"
    assert completed["model_name"] == main.DIRECT3D
    assert completed["generation_parameters"]["mode"] == main.MULTIVIEW_TO_3D_MODE
    assert completed["generation_parameters"]["coarse_model"] == "six_view_visual_hull"
    assert completed["generation_parameters"]["coarse_grid"] == 128
    assert completed["generation_parameters"]["reference_views"] == list(main.MULTIVIEW_VIEWS)
    assert completed["generation_parameters"]["reference_sha256"] == expected_hashes
    assert completed["generation_parameters"]["triangles"] == 12
    assert completed["generation_parameters"]["multiview_qa_marker"] == "from-supervisor"
    assert checked_modes == [main.MULTIVIEW_TO_3D_MODE]
    assert observed_settings["image_encoder"] == main.DINO3
    assert observed_settings["image_encoder_revision"] == main.DINO3_REVISION
    assert observed_settings["resolution"] == 512
    assert observed_settings["target_faces"] == main.TARGET_FACES
    assert status["supports_multiview_geometry"] is True
    assert result.content == b"glTF-multiview-result"
    assert not list(tmp_path.glob("*.partial.glb"))


def test_experimental_refinement_preserves_the_original_six_cameras(tmp_path, monkeypatch):
    refs = multiview_references()
    extra = reference_image()
    checked, received = [], []
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "ensure_checkpoints", lambda mode, **kwargs: checked.append(mode))

    def run(job_id, images, destination, seed, settings, *args, **kwargs):
        received.append((set(images), settings.copy()))
        destination.write_bytes(b"glTF-multiview")
        return 10

    monkeypatch.setattr(main.runner, "run", run)
    with TestClient(main.app) as client:
        for mode in ("six", "concept_and_six"):
            files = [multiview_upload(view, refs[view]) for view in main.MULTIVIEW_VIEWS]
            if mode == "concept_and_six":
                files.append(("concept", ("concept.png", extra, "image/png")))
            answer = client.post("/generate/multiview-to-3d", data={"refinement": mode}, files=files)
            assert answer.status_code == 200
            keys, params = received[-1]
            assert set(params["reference_sha256"]) == set(main.MULTIVIEW_VIEWS)
            assert params["refinement"] == mode and params["refinement_revision"] == 1
            if mode == "six":
                assert keys == set(main.MULTIVIEW_VIEWS)
                assert params["coarse_grid"] == 128 and params["anchor_share"] == .25
            else:
                assert keys == set(main.MULTIVIEW_VIEWS) | {"concept"}
                assert params["concept_sha256"] == hashlib.sha256(extra).hexdigest()
                assert params["coarse_model"] == main.VEC_SHAPE
                assert "coarse_grid" not in params and params["anchor_share"] == .65
        assert checked == [main.MULTIVIEW_TO_3D_MODE, main.IMAGE_TO_3D_MODE]


def test_experimental_refinement_rejects_silent_fallback_or_ignored_image():
    refs = multiview_references()
    with TestClient(main.app) as client:
        for mode, attach in (("bad", False), ("concept_and_six", False), ("front", True), ("six", True)):
            files = [multiview_upload(view, refs[view]) for view in main.MULTIVIEW_VIEWS]
            if attach:
                files.append(("concept", ("concept.png", reference_image(), "image/png")))
            answer = client.post("/generate/multiview-to-3d", data={"refinement": mode}, files=files)
            assert answer.status_code == 422


def test_multiview_generation_rejects_missing_view():
    references = multiview_references()
    files = [
        multiview_upload(view, references[view])
        for view in main.MULTIVIEW_VIEWS
        if view != "bottom"
    ]

    with TestClient(main.app) as client:
        response = client.post("/generate/multiview-to-3d", files=files)

    assert response.status_code == 422


def test_multiview_generation_rejects_mismatched_sizes():
    references = multiview_references()
    references["bottom"] = multiview_references(size=128)["bottom"]
    files = [multiview_upload(view, references[view]) for view in main.MULTIVIEW_VIEWS]

    with TestClient(main.app) as client:
        response = client.post("/generate/multiview-to-3d", files=files)

    assert response.status_code == 422
    assert "same square dimensions" in response.json()["detail"]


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
