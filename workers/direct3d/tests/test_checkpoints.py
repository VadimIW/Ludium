import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from app import checkpoints


def small_snapshot(cache_dir: Path, contents: dict[str, bytes], monkeypatch) -> checkpoints.Snapshot:
    snapshot = checkpoints.Snapshot(
        folder="dinov3-test",
        source=checkpoints.DINO3_SOURCE,
        revision=checkpoints.DINO3_SOURCE_REVISION,
        files={name: len(data) for name, data in contents.items()},
        hashes={name: hashlib.sha256(data).hexdigest() for name, data in contents.items()},
        verify_on_reuse=True,
    )
    monkeypatch.setattr(checkpoints, "CACHE_DIR", cache_dir)
    snapshot.path.mkdir(parents=True)
    for name, data in contents.items():
        (snapshot.path / name).write_bytes(data)
    return snapshot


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


def test_same_size_dinov3_tampering_is_redownloaded_from_pinned_revision(tmp_path, monkeypatch):
    contents = {"config.json": b"pinned config", "model.safetensors": b"pinned weights",
                "LICENSE.md": b"pinned license"}
    snapshot = small_snapshot(tmp_path, contents, monkeypatch)
    snapshot.marker.touch()
    tampered = b"pinnxd weights"
    assert len(tampered) == len(contents["model.safetensors"])
    (snapshot.path / "model.safetensors").write_bytes(tampered)
    monkeypatch.setattr(checkpoints, "SNAPSHOTS", (snapshot,))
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
