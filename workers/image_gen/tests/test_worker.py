import os
import threading
import time

import pytest

from app import generator as generator_module
from app import main
from app.config import config
from app.crm import CANONICAL_VIEWS, ordered_cameras
from app.generator import GenerationCancelled, ImageGenerator, _allow_patterns
from tests import fake_workers

COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(config, "GENERATION_TIMEOUT_SECS", 30)
    monkeypatch.setattr(config, "IMAGE_MODEL_REVISION", "main")
    # Pretend "main" resolved to COMMIT on an earlier download
    os.makedirs(config.model_dir_for(COMMIT))
    open(os.path.join(config.model_dir_for(COMMIT), generator_module._DOWNLOAD_MARKER), "w").close()
    with open(config.resolved_pointer_path, "w") as f:
        f.write(COMMIT)
    main.jobs.clear()
    main.results.clear()
    yield


def _params(n=2):
    return {
        "prompt": "a wooden barrel",
        "negative_prompt": "",
        "width": 1024,
        "height": 1024,
        "num_steps": 4,
        "guidance_scale": 6.0,
        "seeds": [100 + i for i in range(n)],
    }


# ---------------- Weights ----------------


def test_branch_revision_reports_resolved_commit():
    gen = ImageGenerator(fake_workers.ok_worker)
    assert gen.resolved_revision == COMMIT
    assert gen.is_model_downloaded
    assert gen.ensure_model_downloaded() == config.model_dir_for(COMMIT)


def test_pinned_commit_needs_no_pointer(monkeypatch):
    other = "f" * 40
    monkeypatch.setattr(config, "IMAGE_MODEL_REVISION", other)
    gen = ImageGenerator(fake_workers.ok_worker)
    assert gen.resolved_revision == other
    assert not gen.is_model_downloaded  # that commit is not in the cache


def test_download_fetches_one_weight_variant():
    assert _allow_patterns("fp16")[-1] == "*.fp16.safetensors"
    assert "*.safetensors" in _allow_patterns("")
    assert "*.json" in _allow_patterns("fp16")
    flux_patterns = _allow_patterns("", flux2_klein=True)
    assert "model_index.json" in flux_patterns
    assert "text_encoder/*.safetensors" in flux_patterns
    assert "transformer/*.safetensors" in flux_patterns
    assert "*.safetensors" not in flux_patterns


# ---------------- Process supervision ----------------


def test_success_writes_one_file_per_seed():
    seen = []
    paths = ImageGenerator(fake_workers.ok_worker).run_isolated_generation(
        "job-1", _params(3), lambda v, s: seen.append(s)
    )
    assert [open(p, "rb").read() for p in paths] == [b"\x89PNG100", b"\x89PNG101", b"\x89PNG102"]
    assert seen == ["image_1", "image_2", "image_3"]


def test_worker_error_is_raised_and_partial_files_removed():
    with pytest.raises(RuntimeError, match="CUDA_OOM"):
        ImageGenerator(fake_workers.fail_worker).run_isolated_generation("job-f", _params(), lambda v, s: None)
    assert not [f for f in os.listdir(config.OUTPUT_DIR) if f.startswith("job-f")]


def test_crash_without_result_is_raised():
    with pytest.raises(RuntimeError, match="exited with code 3"):
        ImageGenerator(fake_workers.crash_worker).run_isolated_generation("job-c", _params(), lambda v, s: None)


def test_timeout_kills_process(monkeypatch):
    monkeypatch.setattr(config, "GENERATION_TIMEOUT_SECS", 2)
    gen = ImageGenerator(fake_workers.slow_worker)
    with pytest.raises(TimeoutError):
        gen.run_isolated_generation("job-t", _params(), lambda v, s: None)
    assert not gen.is_model_loaded


def test_cancel_terminates_running_process():
    gen = ImageGenerator(fake_workers.slow_worker)
    errors = []

    def run():
        try:
            gen.run_isolated_generation("job-x", _params(), lambda v, s: None)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=run)
    t.start()
    for _ in range(100):
        if gen.is_model_loaded:
            break
        time.sleep(0.1)
    assert gen.is_model_loaded
    assert gen.cancel("job-x")
    t.join(timeout=20)
    assert not t.is_alive()
    assert isinstance(errors[0], GenerationCancelled)
    assert not gen.is_model_loaded


# ---------------- HTTP API ----------------


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "generator", ImageGenerator(fake_workers.ok_worker))
    with TestClient(main.app) as c:
        yield c


def test_job_completes_with_per_image_seeds(client):
    r = client.post("/generate", json={"prompt": "a wooden barrel", "num_images": 3, "seed": 41})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["seeds"] == [41, 42, 43]

    # TestClient runs background tasks before returning
    status = client.get(f"/jobs/{job['job_id']}").json()
    assert status["status"] == "completed", status
    assert status["result_count"] == 3
    assert status["model_revision"] == COMMIT

    for i, seed in enumerate([41, 42, 43]):
        res = client.get(f"/jobs/{job['job_id']}/result/{i}")
        assert res.status_code == 200
        assert res.headers["content-type"] == "image/png"
        assert res.content == b"\x89PNG" + str(seed).encode()
    assert client.get(f"/jobs/{job['job_id']}/result/3").status_code == 404


def test_random_seed_is_reported(client):
    job = client.post("/generate", json={"prompt": "a lantern", "num_images": 1}).json()
    assert isinstance(job["seed"], int)
    assert job["seeds"] == [job["seed"]]


def test_flux2_klein_sampler_defaults(client, monkeypatch):
    seen = []
    generate = main.generator.run_isolated_generation

    def capture(job_id, params, progress):
        seen.append((params["num_steps"], params["guidance_scale"]))
        return generate(job_id, params, progress)

    monkeypatch.setattr(main.generator, "run_isolated_generation", capture)
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", True)
    assert client.post("/generate", json={"prompt": "mailbox", "num_images": 1}).status_code == 200
    assert client.post("/generate", json={
        "prompt": "mailbox", "num_images": 1, "num_steps": 8, "guidance_scale": 0.0,
    }).status_code == 200
    assert seen == [(4, 1.0), (8, 0.0)]


@pytest.mark.parametrize(
    ("crm_enabled", "flux_enabled", "supports_views", "view_status", "image_status"),
    [
        (False, False, False, 501, 200),
        (True, False, True, 200, 501),
        (False, True, True, 200, 200),
    ],
)
def test_six_view_endpoint_by_worker_mode(
    client, monkeypatch, crm_enabled, flux_enabled, supports_views, view_status, image_status,
):
    monkeypatch.setattr(config, "CRM_ENABLED", crm_enabled)
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", flux_enabled)

    indices = [1, 2, 3, 4, 5, 0, 0]
    assert ordered_cameras(indices, 6) == [5, 2, 0, 3, 4, 1]
    with pytest.raises(ValueError, match="six orthographic"):
        ordered_cameras([1, 1, 3, 4, 5, 0, 0], 6)
    assert client.get("/status").json()["supports_views"] is supports_views
    assert client.post("/generate/views", content=b"reference").status_code == view_status
    assert client.post("/generate", json={"prompt": "mailbox", "num_images": 1}).status_code == image_status


def test_flux_multiview_job_uses_one_reference_and_canonical_views(client, monkeypatch):
    monkeypatch.setattr(config, "CRM_ENABLED", False)
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", True)
    seen = []
    generate = main.generator.run_isolated_generation

    def capture(job_id, params, progress):
        seen.append((job_id, dict(params)))
        return generate(job_id, params, progress)

    monkeypatch.setattr(main.generator, "run_isolated_generation", capture)
    reference = b"one original reference image"
    response = client.post("/generate/views?seed=13", content=reference)
    assert response.status_code == 200, response.text

    job = response.json()
    result = client.get(f"/jobs/{job['job_id']}").json()
    assert result["status"] == "completed"
    assert result["seed"] == 13
    assert result["seeds"] == [13] * 6
    assert result["result_count"] == 6
    assert result["views"] == ["front", "back", "left", "right", "top", "bottom"]

    assert len(seen) == 1
    captured_job_id, params = seen[0]
    assert captured_job_id == job["job_id"]
    assert params["source_image"] == reference
    assert params["seeds"] == [13] * 6
    assert params["width"] == params["height"] == 768
    assert params["num_steps"] == 4
    assert params["guidance_scale"] == 1.0


def test_single_view_job_returns_only_the_requested_camera(client, monkeypatch):
    monkeypatch.setattr(config, "CRM_ENABLED", False)
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", True)
    seen = []
    generate = main.generator.run_isolated_generation

    def capture(job_id, params, progress):
        seen.append(dict(params))
        return generate(job_id, params, progress)

    monkeypatch.setattr(main.generator, "run_isolated_generation", capture)
    response = client.post("/generate/views?view=bottom&seed=29", content=b"one original reference image")
    assert response.status_code == 200, response.text

    job = response.json()
    result = client.get(f"/jobs/{job['job_id']}").json()
    assert result["status"] == "completed"
    assert result["seed"] == 29
    assert result["seeds"] == [29]
    assert result["result_count"] == 1
    assert result["views"] == ["bottom"]
    assert client.get(f"/jobs/{job['job_id']}/result/0").content == b"\x89PNG29"
    assert len(seen) == 1
    assert seen[0]["views"] == ("bottom",)
    assert seen[0]["seeds"] == [29]


def test_single_view_job_uses_a_fresh_seed_by_default(client, monkeypatch):
    monkeypatch.setattr(config, "CRM_ENABLED", False)
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", True)
    response = client.post("/generate/views?view=top", content=b"one original reference image")
    assert response.status_code == 200, response.text
    job = response.json()
    assert job["views"] == ["top"]
    assert isinstance(job["seed"], int)
    assert job["seeds"] == [job["seed"]]


def test_single_view_job_rejects_unknown_camera(client, monkeypatch):
    monkeypatch.setattr(config, "CRM_ENABLED", False)
    monkeypatch.setattr(config, "FLUX2_KLEIN_ENABLED", True)
    response = client.post("/generate/views?view=diagonal", content=b"one original reference image")
    assert response.status_code == 422


def test_top_and_bottom_prompts_specify_a_vertical_camera():
    from app.views import flux_view_prompt

    assert "90-degree overhead angle" in flux_view_prompt("top")
    assert "zero tilt" in flux_view_prompt("top")
    assert "90-degree underside angle" in flux_view_prompt("bottom")
    assert "zero tilt" in flux_view_prompt("bottom")


def test_invalid_requests_are_rejected(client):
    assert client.post("/generate", json={"prompt": "   "}).status_code == 422
    assert client.post("/generate", json={"prompt": "x", "width": 1001}).status_code == 422
    assert client.post("/generate", json={"prompt": "x", "num_images": 0}).status_code == 422
    r = client.post("/generate", json={"prompt": "x", "num_images": 8})
    assert r.status_code == 400  # above MAX_IMAGES_PER_JOB


def test_failed_job_reports_error_and_serves_nothing(client, monkeypatch):
    monkeypatch.setattr(main, "generator", ImageGenerator(fake_workers.fail_worker))
    job = client.post("/generate", json={"prompt": "a barrel"}).json()
    status = client.get(f"/jobs/{job['job_id']}").json()
    assert status["status"] == "failed"
    assert "CUDA_OOM" in status["error"]
    assert client.get(f"/jobs/{job['job_id']}/result/0").status_code == 409


def test_status_and_health(client):
    s = client.get("/status").json()
    assert s["model_name"] == config.IMAGE_MODEL_ID
    assert s["model_revision"] == COMMIT
    assert s["model_revision_pinned"] is True
    assert s["model_downloaded"] is True
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert h["model_loaded"] is False


def test_unknown_job_is_404(client):
    assert client.get("/jobs/nope").status_code == 404
    assert client.delete("/jobs/nope").status_code == 404
