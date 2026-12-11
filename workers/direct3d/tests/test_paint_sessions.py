import hashlib
import io
import json
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from scipy import ndimage

from app import paint_sessions
from app.main import app
from tests.test_mesh_paint_projection import build_control_glb


def test_cpu_api_can_attach_the_original_concept_to_an_existing_draft(
    tmp_path, monkeypatch
):
    from app.paint_api import app as cpu_api

    monkeypatch.setattr(paint_sessions, "ROOT", tmp_path)
    client = TestClient(cpu_api)
    assert client.get("/health").json()["device"] == "cpu"
    key = str(uuid4())
    mesh = build_control_glb()
    stream = io.BytesIO()
    Image.new("RGB", (32, 32), (148, 88, 125)).save(stream, "PNG")
    art = stream.getvalue()
    data = {
        "asset_id": str(uuid4()),
        "mesh_version_id": str(uuid4()),
        "atlas_size": 128,
        "concept_id": str(uuid4()),
        "concept_sha256": hashlib.sha256(art).hexdigest(),
    }
    url = f"/paint/{key}/prepare"
    files = {"mesh": ("source.glb", mesh)}
    before = client.post(url, files=files, data=data)
    assert before.status_code == 200 and not before.json()["style_reference"]
    wrong = client.post(
        url, files={**files, "concept": ("wrong.png", art + b"other")}, data=data
    )
    assert (
        wrong.status_code == 422
        and not (tmp_path / key / "style-reference.img").exists()
    )
    after = client.post(
        url, files={**files, "concept": ("approved.png", art)}, data=data
    )
    assert after.status_code == 200 and after.json()["style_reference"]
    assert before.json()["views"] == after.json()["views"]
    assert (tmp_path / key / "style-reference.img").read_bytes() == art


def test_order_independent_view_uploads_are_bound_to_camera_and_digest(
    tmp_path, monkeypatch
):
    from app.paint_api import app as cpu_api

    client = TestClient(cpu_api)
    monkeypatch.setattr(paint_sessions, "ROOT", tmp_path)
    key = str(uuid4())
    refs = {}
    for i, role in enumerate(paint_sessions.mesh_paint.ORDER):
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (20 * i, 80, 200)).save(buf, "PNG")
        refs[role] = buf.getvalue()
    metadata = {
        role: {"id": str(uuid4()), "sha256": hashlib.sha256(data).hexdigest()}
        for role, data in refs.items()
    }
    fields = {
        "asset_id": str(uuid4()),
        "mesh_version_id": str(uuid4()),
        "atlas_size": "128",
        "concept_id": str(uuid4()),
        "concept_sha256": metadata["front"]["sha256"],
        "view_set_id": str(uuid4()),
        "view_references": json.dumps(metadata),
    }
    files = [
        ("mesh", ("model.glb", build_control_glb())),
        ("concept", ("original.png", refs["front"])),
    ]
    ordered = [("camera_references", (role, refs[role])) for role in reversed(refs)]
    url = f"/paint/{key}/prepare"
    assert client.post(url, data=fields, files=files + ordered[:-1]).status_code == 422
    wrong = ordered[:-1] + [("camera_references", ("front", refs["back"]))]
    assert client.post(url, data=fields, files=files + wrong).status_code == 422
    good = client.post(url, data=fields, files=files + ordered)
    assert good.status_code == 200, good.text
    assert good.json()["view_references"] == metadata
    assert (tmp_path / key / "back/approved.img").read_bytes() == refs["back"]
    fields["view_set_id"] = str(uuid4())
    assert client.post(url, data=fields, files=files + ordered).status_code == 422


def test_review_resume_uv_derivative_and_cancel_keep_exact_frame(tmp_path, monkeypatch):
    monkeypatch.setattr(paint_sessions, "ROOT", tmp_path)
    client = TestClient(app)
    asset = str(uuid4())
    mesh = build_control_glb()

    def create():
        key = str(uuid4())
        response = client.post(
            f"/paint/{key}/prepare",
            files={"mesh": ("source.glb", mesh)},
            data={
                "asset_id": asset,
                "mesh_version_id": str(uuid4()),
                "atlas_size": "128",
            },
        )
        assert response.status_code == 200, response.text
        return key, response.json()

    key, draft = create()

    def action(op, **extra):
        return client.post(
            f"/paint/{key}/action", json={"op": op, "view": "front", **extra}
        )

    for seed in (15, 16):
        reply = action("begin", prompt="Matte red", seed=seed)
        assert reply.status_code == 200
        token = reply.json()["views"][0]["active_attempt"]
        if seed == 15:
            superseded = token
    front = draft["views"][0]
    with Image.open(tmp_path / key / front["mask"]) as im:
        mask = np.asarray(im) > 0
    frame = np.full((*mask.shape, 3), 225, dtype=np.uint8)
    frame[mask] = [120, 40, 45]
    depth = np.load(tmp_path / key / front["depth"], allow_pickle=False)
    edges = (ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3)) > 0.01
    frame[edges & mask] = [215, 90, 90]
    encoded = io.BytesIO()
    Image.fromarray(frame).save(encoded, format="PNG")

    def finish(attempt):
        return client.post(
            f"/paint/{key}/result",
            files={"image": ("styled.png", encoded.getvalue())},
            data={
                "view": "front",
                "attempt": attempt,
                "model": "fixture",
                "revision": "cpu",
                "worker_job": "test",
            },
        )

    assert finish(superseded).status_code == 422
    done = finish(token)
    assert done.status_code == 200
    v = done.json()["views"][0]
    assert v["style_status"] == "candidate" and len(v["attempts"]) == 2, v["metrics"]
    assert action("accept", frame_sha256="wrong").status_code == 422
    assert action("accept", frame_sha256=v["styled_sha256"]).status_code == 200
    projected = action("project")
    assert projected.status_code == 200, projected.text
    assert projected.json()["report"]["accepted_views"] == ["front"]
    assert action("freeze", sha="wrong", token=str(uuid4())).status_code == 422
    # A distinct version with identical world triangles/cameras can reuse approved paint.
    _, derived = create()
    assert (
        derived["camera_cache_reused"]
        and derived["views"][0]["style_status"] == "accepted"
    )
    assert derived["views"][0]["styled_sha256"] == v["styled_sha256"]
    assert derived["views"][0]["attempts"][-1]["inherited_from_session"] == key
    assert action("cancel").status_code == 200
    assert action("begin", prompt="Invalid after cancel", seed=1).status_code == 422
    assert client.get(f"/paint/{key}/artifact/textured").status_code == 422
