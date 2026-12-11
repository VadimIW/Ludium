"""Pinned checkpoints used by the local geometry pipeline."""

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat
from threading import Lock
import time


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
COARSE_MESH_MODE = "coarse_mesh"
IMAGE_TO_3D_MODE = "image_to_3d"
MULTIVIEW_TO_3D_MODE = "multiview_to_3d"

# Keep only the file identities verified by this API process.
_verified_files: dict[Path, tuple[str, tuple[int, int, int, int, int]]] = {}
_IDENTITY_STABILITY_NS = 1_000_000_000


def _file_identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True)
class Snapshot:
    folder: str
    source: str
    revision: str
    files: dict[str, int]
    hashes: dict[str, str]
    verify_on_reuse: bool = False

    @property
    def path(self) -> Path:
        return CACHE_DIR / self.folder

    @property
    def marker(self) -> Path:
        return self.path / f".verified-{self.revision}"

    def has_symbolic_links(self) -> bool:
        paths = [self.path, self.marker]
        for name in self.files:
            path = self.path
            paths.append(path)
            for part in Path(name).parts:
                path /= part
                paths.append(path)
        return any(path.is_symlink() for path in paths)

    def files_present(self) -> bool:
        try:
            if not stat.S_ISDIR(self.path.lstat().st_mode):
                return False
            for name, size in self.files.items():
                path = self.path / name
                parent = self.path
                for part in Path(name).parts[:-1]:
                    parent /= part
                    if not stat.S_ISDIR(parent.lstat().st_mode):
                        return False
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_size != size:
                    return False
            return True
        except OSError:
            return False

    def ready(self) -> bool:
        try:
            return stat.S_ISREG(self.marker.lstat().st_mode) and self.files_present()
        except OSError:
            return False

    def verify(self) -> None:
        if not self.files_present():
            raise RuntimeError(f"Incomplete model snapshot for {self.source}")
        for name, expected in self.hashes.items():
            path = self.path / name
            try:
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
                descriptor = os.open(path, flags)
                with os.fdopen(descriptor, "rb") as file:
                    info = os.fstat(file.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_size != self.files[name]:
                        raise RuntimeError(f"Unexpected checkpoint type or size for {self.source}/{name}")
                    identity = _file_identity(info)
                    # Recent files can be changed twice within the filesystem clock tick.
                    cacheable = (
                        self.verify_on_reuse
                        and os.name == "posix"
                        and time.time_ns() - max(info.st_mtime_ns, info.st_ctime_ns) >= _IDENTITY_STABILITY_NS
                    )
                    if not cacheable or _verified_files.get(path) != (expected, identity):
                        actual = hashlib.file_digest(file, "sha256").hexdigest()
                        if actual != expected:
                            raise RuntimeError(f"Checkpoint checksum mismatch for {self.source}/{name}")
                    if _file_identity(os.fstat(file.fileno())) != identity or _file_identity(path.lstat()) != identity:
                        raise RuntimeError(f"Checkpoint changed during verification for {self.source}/{name}")
                    if cacheable:
                        _verified_files[path] = (expected, identity)
            except OSError as exc:
                raise RuntimeError(f"Cannot safely verify checkpoint for {self.source}/{name}") from exc
        try:
            marker_info = self.marker.lstat()
        except FileNotFoundError:
            marker_info = None
        if marker_info is not None and not stat.S_ISREG(marker_info.st_mode):
            self.marker.unlink()
            marker_info = None
        if marker_info is None:
            with self.marker.open("xb"):
                pass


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
    }, {
        "config.json": "35770e98e425c9383534bcbfa7f3b7a3cb1d943f6d26a37d7d19fea0735eab57",
        "model.safetensors": "3e1d4d18b9bfa9f28fad8e9de6a783f1313532d3460efa4cd0b12521d81d1a4d",
        "LICENSE.md": "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e",
    }, verify_on_reuse=True),
)

# VecShape consumes the coarse mesh checkpoints and DINOv2. A full generation
# additionally refines that mesh with Direct3D-V3 and its DINOv3 encoder.
STAGE_CHECKPOINT_FOLDERS = {
    MULTIVIEW_TO_3D_MODE: frozenset(("direct3d-512", "dinov3")),
    COARSE_MESH_MODE: frozenset(("vecshape", "dinov2")),
    IMAGE_TO_3D_MODE: frozenset(("vecshape", "dinov2", "direct3d-512", "dinov3")),
}

_download_lock = Lock()


def _snapshots_for(mode: str) -> tuple[Snapshot, ...]:
    try:
        required_folders = STAGE_CHECKPOINT_FOLDERS[mode]
    except KeyError as exc:
        raise ValueError(f"Unknown geometry generation mode: {mode}") from exc
    snapshots = tuple(snapshot for snapshot in SNAPSHOTS if snapshot.folder in required_folders)
    if not snapshots:
        raise ValueError(f"No geometry checkpoints are configured for mode: {mode}")
    return snapshots


def model_ready(mode: str = IMAGE_TO_3D_MODE) -> bool:
    return all(snapshot.ready() for snapshot in _snapshots_for(mode))


def ensure_checkpoints(
    mode: str = IMAGE_TO_3D_MODE,
    on_timing: Callable[[str, int], None] | None = None,
) -> None:
    snapshots = _snapshots_for(mode)
    with _download_lock:
        for snapshot in snapshots:
            started = time.perf_counter_ns()
            try:
                if snapshot.has_symbolic_links():
                    raise RuntimeError(f"Refusing symbolic links in the {snapshot.source} model cache")
                if snapshot.ready() and not snapshot.verify_on_reuse:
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
                from huggingface_hub import snapshot_download

                snapshot_download(snapshot.source, revision=snapshot.revision, local_dir=snapshot.path,
                                  allow_patterns=list(snapshot.files), token=False, force_download=force_download)
                snapshot.verify()
            finally:
                if on_timing is not None:
                    phase = "checkpoint_" + snapshot.folder.replace("-", "_")
                    duration_ms = max(0, (time.perf_counter_ns() - started) // 1_000_000)
                    on_timing(phase, duration_ms)
