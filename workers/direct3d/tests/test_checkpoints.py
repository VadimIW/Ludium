import hashlib
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

from app import checkpoints


def small_snapshot(
    cache_dir: Path,
    contents: dict[str, bytes],
    monkeypatch,
    *,
    folder: str = "dinov3",
    verify_on_reuse: bool = True,
) -> checkpoints.Snapshot:
    snapshot = checkpoints.Snapshot(
        folder=folder,
        source=checkpoints.DINO3_SOURCE,
        revision=checkpoints.DINO3_SOURCE_REVISION,
        files={name: len(data) for name, data in contents.items()},
        hashes={name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
        verify_on_reuse=verify_on_reuse,
    )
    monkeypatch.setattr(checkpoints, "CACHE_DIR", cache_dir)
    snapshot.path.mkdir(parents=True)
    for name, data in contents.items():
        (snapshot.path / name).write_bytes(data)
    return snapshot


def test_stage_checkpoint_sets_cover_the_generation_pipelines():
    assert checkpoints.STAGE_CHECKPOINT_FOLDERS[checkpoints.COARSE_MESH_MODE] == frozenset({
        "vecshape", "dinov2",
    })
    assert checkpoints.STAGE_CHECKPOINT_FOLDERS[checkpoints.IMAGE_TO_3D_MODE] == {
        snapshot.folder for snapshot in checkpoints.SNAPSHOTS
    }


def test_coarse_stage_skips_direct3d_and_dinov3_snapshots(tmp_path, monkeypatch):
    contents = {"model.safetensors": b"small verified checkpoint"}
    vecshape = small_snapshot(tmp_path, contents, monkeypatch, folder="vecshape", verify_on_reuse=False)
    vecshape.marker.touch()
    dinov2 = small_snapshot(tmp_path, contents, monkeypatch, folder="dinov2", verify_on_reuse=False)
    dinov2.marker.touch()

    class ForbiddenSnapshot:
        def __init__(self, folder: str):
            self.folder = folder

        def _unexpected_access(self):
            pytest.fail(f"The coarse stage inspected the {self.folder} checkpoint")

        has_symbolic_links = _unexpected_access
        ready = _unexpected_access
        files_present = _unexpected_access
        verify = _unexpected_access

    forbidden = (ForbiddenSnapshot("direct3d-512"), ForbiddenSnapshot("dinov3"))
    monkeypatch.setattr(checkpoints, "SNAPSHOTS", (vecshape, dinov2, *forbidden))
    timings = {}

    def unexpected_download(*args, **kwargs):
        pytest.fail("A verified coarse-stage cache should not download model files")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=unexpected_download))

    assert checkpoints.model_ready(checkpoints.COARSE_MESH_MODE)
    checkpoints.ensure_checkpoints(checkpoints.COARSE_MESH_MODE, on_timing=timings.__setitem__)

    assert set(timings) == {"checkpoint_vecshape", "checkpoint_dinov2"}
    assert all(isinstance(duration, int) and duration >= 0 for duration in timings.values())


def test_dinov3_pins_config_weights_and_license_checksums():
    snapshot = next(item for item in checkpoints.SNAPSHOTS if item.folder == "dinov3")

    assert snapshot.files == {
        "config.json": 744,
        "model.safetensors": 3362432800,
        "LICENSE.md": 7503,
    }
    assert snapshot.hashes == {
        "config.json": "35770e98e425c9383534bcbfa7f3b7a3cb1d943f6d26a37d7d19fea0735eab57",
        "model.safetensors": "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d",
        "LICENSE.md": "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e",
    }
    assert snapshot.verify_on_reuse


def test_healthy_dinov3_cache_with_marker_is_verified_without_download(tmp_path, monkeypatch):
    contents = {"config.json": b"pinned config", "model.safetensors": b"pinned weights",
                "LICENSE.md": b"pinned license"}
    snapshot = small_snapshot(tmp_path, contents, monkeypatch)
    snapshot.marker.touch()
    monkeypatch.setattr(checkpoints, "SNAPSHOTS", (snapshot,))

    def unexpected_download(*args, **kwargs):
        pytest.fail("A verified cache should not download model files")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=unexpected_download))

    checkpoints.ensure_checkpoints()

    assert snapshot.ready()
    assert snapshot.marker.is_file()


@pytest.mark.skipif(os.name != "posix", reason="The identity cache requires POSIX change times")
def test_unchanged_dinov3_snapshot_is_hashed_once_per_process(tmp_path, monkeypatch):
    snapshot = small_snapshot(tmp_path, {"model.safetensors": b"pinned weights"}, monkeypatch)
    snapshot.marker.touch()
    monkeypatch.setattr(checkpoints, "SNAPSHOTS", (snapshot,))
    digest = hashlib.file_digest
    reads = []

    def count_read(file, algorithm):
        reads.append(algorithm)
        return digest(file, algorithm)

    monkeypatch.setattr(hashlib, "file_digest", count_read)
    time.sleep(checkpoints._IDENTITY_STABILITY_NS / 1e9)
    checkpoints.ensure_checkpoints()
    checkpoints.ensure_checkpoints()

    assert reads == ["sha256"]


@pytest.mark.parametrize("stable", [False, True])
def test_same_size_dinov3_tampering_is_redownloaded_from_pinned_revision(tmp_path, monkeypatch, stable):
    contents = {"config.json": b"pinned config", "model.safetensors": b"pinned weights",
                "LICENSE.md": b"pinned license"}
    snapshot = small_snapshot(tmp_path, contents, monkeypatch)
    snapshot.marker.touch()
    tampered = b"pinnxd weights"
    assert len(tampered) == len(contents["model.safetensors"])
    monkeypatch.setattr(checkpoints, "SNAPSHOTS", (snapshot,))
    if stable:
        time.sleep(checkpoints._IDENTITY_STABILITY_NS / 1e9)
    checkpoints.ensure_checkpoints()
    weight_path = snapshot.path / "model.safetensors"
    previous_info = weight_path.stat()
    weight_path.write_bytes(tampered)
    os.utime(weight_path, ns=(previous_info.st_atime_ns, previous_info.st_mtime_ns))
    calls = []

    def download(source, **kwargs):
        calls.append((source, kwargs))
        for name, data in contents.items():
            (snapshot.path / name).write_bytes(data)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download))

    checkpoints.ensure_checkpoints()

    assert len(calls) == 1
    source, options = calls[0]
    assert source == checkpoints.DINO3_SOURCE
    assert options["revision"] == checkpoints.DINO3_SOURCE_REVISION
    assert options["allow_patterns"] == list(contents)
    assert options["force_download"] is True
    assert options["token"] is False
    assert snapshot.ready()
    assert all((snapshot.path / name).read_bytes() == data for name, data in contents.items())


def test_dinov3_cache_rejects_symbolic_link(tmp_path, monkeypatch):
    contents = {"config.json": b"pinned config", "model.safetensors": b"pinned weights",
                "LICENSE.md": b"pinned license"}
    snapshot = small_snapshot(tmp_path, contents, monkeypatch)
    external = tmp_path / "outside.safetensors"
    external.write_bytes(contents["model.safetensors"])
    try:
        (snapshot.path / "model.safetensors").unlink()
        (snapshot.path / "model.safetensors").symlink_to(external)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Symbolic links are unavailable: {exc}")
    snapshot.marker.touch()
    monkeypatch.setattr(checkpoints, "SNAPSHOTS", (snapshot,))

    with pytest.raises(RuntimeError, match="Refusing symbolic links"):
        checkpoints.ensure_checkpoints()
