"""Pinned checkpoints used by the local geometry pipeline."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from threading import Lock


CACHE_DIR = Path(os.environ.get("MODEL_CACHE_DIR", "/models"))
VEC_SHAPE = "wushuang98/VecShape"
VEC_SHAPE_REVISION = "91ce3b055dd3564e5db9f519e5a63195ce640050"
DIRECT3D = "wushuang98/Direct3D-V3"
DIRECT3D_REVISION = "eb07ea6f671a7424d365b41ca0119cb981c158b3"
DINO2 = "facebook/dinov2-large"
DINO2_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
DINO3 = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
DINO3_REVISION = "c807c9eeea853df70aec4069e6f56b28ddc82acc"
DINO3_SOURCE = "cocktailpeanut/dinov3-vith16plus-pretrain-lvd1689m"
DINO3_SOURCE_REVISION = "2d7afabdb47f9219bc0de332edd3e78ed00c79b8"
CHECKPOINT = "shape_transformers_512/model.safetensors"


@dataclass(frozen=True)
class Snapshot:
    folder: str
    source: str
    revision: str
    files: dict[str, int]
    hashes: dict[str, str]

    @property
    def path(self) -> Path:
        return CACHE_DIR / self.folder

    @property
    def marker(self) -> Path:
        return self.path / f".verified-{self.revision}"

    def files_present(self) -> bool:
        try:
            return all((self.path / name).stat().st_size == size for name, size in self.files.items())
        except OSError:
            return False

    def ready(self) -> bool:
        return self.marker.is_file() and self.files_present()

    def verify(self) -> None:
        if not self.files_present():
            raise RuntimeError(f"Incomplete model snapshot for {self.source}")
        for name, expected in self.hashes.items():
            with (self.path / name).open("rb") as file:
                actual = hashlib.file_digest(file, "sha256").hexdigest()
            if actual != expected:
                raise RuntimeError(f"Checkpoint checksum mismatch for {self.source}/{name}")
        self.marker.touch()


SNAPSHOTS = (
    Snapshot("vecshape", VEC_SHAPE, VEC_SHAPE_REVISION, {
        "config.json": 40, "model_index.json": 294, "dit/config.json": 113,
        "dit/model.safetensors": 15055389024, "vae_decoder/config.json": 498,
        "vae_decoder/model.safetensors": 2380264316,
    }, {
        "dit/model.safetensors": "771b2267d7612ab94a4ef5add30ba6108c649334312f2f563e5735a000bcc7f6",
        "vae_decoder/model.safetensors": "4d80fd3c9aeaa65641b2de51aaea55e986a85ed584a43d9f03527cb649df17dd",
    }),
    Snapshot("direct3d-512", DIRECT3D, DIRECT3D_REVISION, {
        "config.json": 40, "model_index.json": 275,
        "shape_transformers_512/config.json": 540, CHECKPOINT: 4988487172,
    }, {CHECKPOINT: "31d5817c6b714eb986c2be8c8fec459d4ac3895f0a700d4b7681190ac43059b0"}),
    Snapshot("dinov2", DINO2, DINO2_REVISION, {
        "config.json": 549, "model.safetensors": 1217522888,
    }, {"model.safetensors": "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23"}),
    Snapshot("dinov3", DINO3_SOURCE, DINO3_SOURCE_REVISION, {
        "config.json": 744, "model.safetensors": 3362432800, "LICENSE.md": 7503,
    }, {"model.safetensors": "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d"}),
)

_download_lock = Lock()


def model_ready() -> bool:
    return all(snapshot.ready() for snapshot in SNAPSHOTS)


def ensure_checkpoints() -> None:
    from huggingface_hub import snapshot_download

    with _download_lock:
        for snapshot in SNAPSHOTS:
            if snapshot.ready():
                continue
            if snapshot.files_present():
                try:
                    snapshot.verify()
                    continue
                except RuntimeError:
                    snapshot.marker.unlink(missing_ok=True)
                    force_download = True
            else:
                force_download = snapshot.marker.is_file()
                snapshot.marker.unlink(missing_ok=True)
            snapshot_download(snapshot.source, revision=snapshot.revision, local_dir=snapshot.path,
                              allow_patterns=list(snapshot.files), token=False, force_download=force_download)
            snapshot.verify()
