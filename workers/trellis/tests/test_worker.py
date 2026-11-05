import io
import os
import threading
import time

import pytest
from PIL import Image

from app import generator as generator_module
from app import main
from app.config import config
from app.generator import GenerationCancelled, TrellisGenerator
from app.models import GenerationConfig
from tests import fake_workers


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_CACHE_DIR", str(tmp_path / "models"))
    monkeypatch.setattr(config, "OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr(config, "GENERATION_TIMEOUT_SECS", 30)
    # Pretend the pinned checkpoint is already in the cache
    os.makedirs(config.model_dir)
    open(os.path.join(config.model_dir, generator_module._DOWNLOAD_MARKER), "w").close()
    main.jobs.clear()
    yield


def _image():
    return Image.new("RGB", (32, 32), (200, 100, 50))


def _png_bytes():
    buf = io.BytesIO()
    _image().save(buf, format="PNG")
    return buf.getvalue()


def _generate(gen, job_id="job-1", progress=None):
    return gen.run_isolated_generation(
        job_id, [_image()], GenerationConfig(), 1234, progress or (lambda v, s: None)
    )


# ---------------- Process supervision ----------------


def test_success_writes_glb_and_cleans_inputs():
    seen = []
    path = _generate(
        TrellisGenerator(fake_workers.ok_worker), progress=lambda v, s: seen.append((v, s))
    )
    assert open(path, "rb").read() == b"glTF1234"
    assert seen == [(0.5, "sampling")]
    assert not [f for f in os.listdir(config.OUTPUT_DIR) if f.startswith("input_")]


def test_worker_error_is_raised():
    with pytest.raises(RuntimeError, match="CUDA_OOM"):
        _generate(TrellisGenerator(fake_workers.fail_worker))


def test_crash_without_result_is_raised():
    with pytest.raises(RuntimeError, match="exited with code 3"):
        _generate(TrellisGenerator(fake_workers.crash_worker))


def test_timeout_kills_process(monkeypatch):
    monkeypatch.setattr(config, "GENERATION_TIMEOUT_SECS", 2)
    gen = TrellisGenerator(fake_workers.slow_worker)
    with pytest.raises(TimeoutError):
        _generate(gen)
    assert not gen.is_model_loaded


def test_cancel_terminates_running_process():
    gen = TrellisGenerator(fake_workers.slow_worker)
    errors = []

    def run():
        try:
            _generate(gen, "job-cancel")
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=run)
    t.start()
    for _ in range(100):
        if gen.is_model_loaded:
            break
        time.sleep(0.1)
    assert gen.is_model_loaded
    assert gen.cancel("job-cancel")
    t.join(timeout=20)
    assert not t.is_alive()
    assert isinstance(errors[0], GenerationCancelled)
    assert not gen.is_model_loaded


def test_rejects_non_glb_output():
    with pytest.raises(ValueError):
        TrellisGenerator(fake_workers.ok_worker).run_isolated_generation(
            "j", [_image()], GenerationConfig(output_format="obj"), 1, lambda v, s: None
        )


# ---------------- HTTP API ----------------


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(main, "generator", TrellisGenerator(fake_workers.ok_worker))
    with TestClient(main.app) as c:
        yield c


def test_text_to_3d_is_rejected(client):
    r = client.post("/generate/text-to-3d", json={"prompt": "a barrel"})
    assert r.status_code == 422
    assert "image" in r.json()["detail"]
    r = client.post("/generate", json={"prompt": "a barrel"})
    assert r.status_code == 422


def test_image_to_3d_job_completes_with_seed(client):
    r = client.post("/generate/image-to-3d", files={"image": ("ref.png", _png_bytes(), "image/png")})
    assert r.status_code == 200
    job = r.json()
    assert isinstance(job["seed"], int)

    # TestClient runs background tasks before returning
    status = client.get(f"/jobs/{job['job_id']}").json()
    assert status["status"] == "completed", status
    assert status["progress"] == 1.0

    result = client.get(f"/jobs/{job['job_id']}/result")
    assert result.status_code == 200
    assert result.content == b"glTF" + str(job["seed"]).encode()


def test_explicit_seed_is_used(client):
    r = client.post(
        "/generate/image-to-3d",
        files={"image": ("ref.png", _png_bytes(), "image/png")},
        data={"seed": "77"},
    )
    assert r.json()["seed"] == 77


def test_invalid_image_is_rejected(client):
    r = client.post("/generate/image-to-3d", files={"image": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_failed_job_reports_error(client, monkeypatch):
    monkeypatch.setattr(main, "generator", TrellisGenerator(fake_workers.fail_worker))
    job = client.post(
        "/generate/image-to-3d", files={"image": ("ref.png", _png_bytes(), "image/png")}
    ).json()
    status = client.get(f"/jobs/{job['job_id']}").json()
    assert status["status"] == "failed"
    assert "CUDA_OOM" in status["error"]
    assert client.get(f"/jobs/{job['job_id']}/result").status_code == 409


def test_health_does_not_claim_model_loaded(client):
    r = client.get("/health").json()
    assert r["status"] == "ok"
    assert r["model_loaded"] is False
