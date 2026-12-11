import hashlib
import io

from fastapi.testclient import TestClient
from PIL import Image

from app import main, white_clay
from app.generator import _image_prompts


def test_clay_runs_the_fixed_material_edit_and_preserves_framing(monkeypatch):
    stream = io.BytesIO()
    Image.new("RGB", (77, 41), (180, 75, 20)).save(stream, format="PNG")
    raw = stream.getvalue()
    records = []
    monkeypatch.setattr(main, "jobs", {})
    monkeypatch.setattr(main.config, "FLUX2_KLEIN_ENABLED", True)
    monkeypatch.setattr(main, "_run_job", lambda job_id, params: records.append(params))
    with TestClient(main.app) as client:
        response = client.post("/generate/white-clay", data={"seed":0}, files={"image":("anchor.png", raw)})
        assert response.status_code == 200, response.text
        assert response.json()["generation_parameters"]["source_sha256"] == hashlib.sha256(raw).hexdigest()
        assert client.post("/generate/white-clay", files={"image":("invalid.png", b"bad")}).status_code == 422
        monkeypatch.setattr(main.config, "FLUX2_KLEIN_ENABLED", False)
        assert client.post("/generate/white-clay", files={"image":("anchor.png", raw)}).status_code == 501
    params, = records
    assert params["seeds"] == [0] and params["num_steps"] == 4 and params["guidance_scale"] == 1.
    assert _image_prompts(params, (), 1) == [white_clay.PROMPT]
    with Image.open(io.BytesIO(params["white_clay_anchor"])) as anchor:
        assert anchor.size == (768, 768) and anchor.getpixel((384, 384)) == (180, 75, 20)
        assert anchor.getpixel((384, 0)) == (225, 225, 225)
