import io

from fastapi.testclient import TestClient
from PIL import Image

from app import main


def reference_image() -> bytes:
    image = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(image, format="PNG")
    return image.getvalue()


def test_generation_records_parameters_and_serves_glb(tmp_path, monkeypatch):
    def run(job_id, image, destination, seed, settings, timeout, is_cancelled, progress):
        assert image.size == (32, 32)
        assert not is_cancelled()
        assert seed == 73
        assert settings["resolution"] == 512
        assert settings["num_steps"] == 18
        progress(0.6, "direct3d")
        destination.write_bytes(b"glTF-test-result")
        return 12

    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "ensure_checkpoints", lambda: None)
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
        assert client.get(completed["result_url"]).content == b"glTF-test-result"
        assert not list(tmp_path.glob("*.partial.glb"))


def test_invalid_reference_is_rejected():
    with TestClient(main.app) as client:
        response = client.post("/generate/image-to-3d",
                               files={"image": ("bad.png", b"not an image", "image/png")})
        assert response.status_code == 400
        assert response.json()["detail"] == "Invalid reference image"


def test_cancellation_prevents_publishing_glb(tmp_path, monkeypatch):
    def run(job_id, image, destination, seed, settings, timeout, is_cancelled, progress):
        destination.write_bytes(b"glTF-cancelled-result")
        assert main.cancel(job_id)["status"] == "cancelled"
        assert is_cancelled()
        return 12

    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "ensure_checkpoints", lambda: None)
    monkeypatch.setattr(main.runner, "run", run)

    with TestClient(main.app) as client:
        response = client.post("/generate/image-to-3d",
                               files={"image": ("reference.png", reference_image(), "image/png")})
        job_url = f"/jobs/{response.json()['job_id']}"
        assert client.get(job_url).json()["status"] == "cancelled"
        assert client.get(f"{job_url}/result").status_code == 409
        assert not list(tmp_path.iterdir())
