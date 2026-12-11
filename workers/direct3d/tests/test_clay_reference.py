import hashlib
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageOps

from app import main
from app.clay_reference import register_white_clay


def frame(size):
    image = Image.new("RGBA", size)
    w, h = size
    draw = ImageDraw.Draw(image)
    draw.rectangle((w * .2, h * .2, w * .8, h * .8), fill=(40, 90, 150, 255))
    return image


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


@pytest.mark.parametrize("size", [(80, 120), (142, 65), (96, 96)])
def test_registration_undoes_padding_and_preserves_edit_openings(size):
    source = frame(size)
    edited = source.copy()
    w, h = size
    ImageDraw.Draw(edited).rectangle((w*.46, h*.46, w*.54, h*.54), fill=(0, 0, 0, 0))
    square = ImageOps.pad(edited, (768, 768), Image.Resampling.NEAREST)
    result, info = register_white_clay(source, square.convert("RGB"), square.getchannel("A"))
    assert result.size == size and result.getpixel((w//2, h//2))[3] == 0
    assert info["aligned_iou"] >= info["raw_iou"] > .92
    pixels = np.asarray(result)
    assert np.array_equal(pixels[:, :, 0], pixels[:, :, 2])
    assert info["conditioning_rgba_sha256"] == hashlib.sha256(result.tobytes()).hexdigest()


def test_registration_improves_displaced_mask_and_rejects_empty_mask():
    source = frame((256, 256))
    shifted = Image.new("RGBA", source.size)
    shifted.paste(source, (8, -6))
    _, report = register_white_clay(source, shifted, shifted.getchannel("A"))
    assert report["aligned_iou"] > report["raw_iou"] + .08
    with pytest.raises(ValueError, match="empty"):
        register_white_clay(source, shifted, Image.new("L", shifted.size))


def test_request_requires_explicit_clay_and_records_worker_confirmation(tmp_path, monkeypatch):
    original, clay = png(frame((150, 100))), png(frame((96, 96)))
    images = {"image": ("original.png", original), "clay_image": ("clay.png", clay)}
    seen = []
    def run(job_id, payload, destination, seed, settings, timeout, cancelled, progress, **kwargs):
        seen.append((payload["source"].size, payload["clay"].size, settings["surface_reference"]))
        destination.write_bytes(b"glTF-test-result")
        return 12
    monkeypatch.setattr(main, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(main, "ensure_checkpoints", lambda *args, **kwargs: None)
    monkeypatch.setattr(main.runner, "run", run)
    monkeypatch.setattr(main.runner, "geometry_metadata", lambda: {"clay_registration": {"aligned_iou": .95}})
    with TestClient(main.app) as client:
        for fields, files in [({}, images), ({"surface_reference":"flux_white_clay"}, {"image":images["image"]}),
                              ({"surface_reference":"flux_white_clay","coarse_only":"true"}, images)]:
            assert client.post("/generate/image-to-3d", data=fields, files=files).status_code == 422
        job = client.post("/generate/image-to-3d", data={"surface_reference":"flux_white_clay","seed":0}, files=images)
        assert job.status_code == 200 and job.json()["seed"] == 0
        parameters = client.get("/jobs/"+job.json()["job_id"]).json()["generation_parameters"]
        assert parameters["source_sha256"] == hashlib.sha256(original).hexdigest()
        assert parameters["clay_image_sha256"] == hashlib.sha256(clay).hexdigest()
        assert parameters["clay_registration"]["aligned_iou"] == .95
    assert seen == [((150, 100), (96, 96), "flux_white_clay")]


def test_six_originals_and_separate_clay_reach_the_worker(monkeypatch):
    source, clay = png(frame((96, 96))), png(frame((128, 128)))
    captured = []
    monkeypatch.setattr(main, "jobs", {})
    monkeypatch.setattr(main, "_run", lambda job, payload, started: captured.append((job, payload)))
    files = {role:(role+".png", source) for role in main.MULTIVIEW_VIEWS}
    files["clay_image"] = ("clay.png", clay)
    with TestClient(main.app) as client:
        response = client.post("/generate/multiview-to-3d", data={"surface_reference":"flux_white_clay"}, files=files)
    assert response.status_code == 200
    job, images = captured[0]
    assert set(images) == set(main.MULTIVIEW_VIEWS) | {"clay"}
    assert images["clay"].size == (128, 128) and images["front"].size == (96, 96)
    assert job.generation_parameters["reference_sha256"]["front"] == hashlib.sha256(source).hexdigest()
