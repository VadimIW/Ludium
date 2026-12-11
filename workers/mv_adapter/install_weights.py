"""Install the checked files on a local Docker volume for memory-mapped inference."""
from pathlib import Path
import shutil

from download import LOCK, valid


def install(source, destination):
    for key, group in LOCK.items():
        for name, spec in group["files"].items():
            path = destination / key / name
            if valid(path, spec):
                continue
            if path.exists():
                raise ValueError(f"Existing model differs from lock: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(path.suffix + ".install")
            shutil.copyfile(source / key / name, part)
            if not valid(part, spec):
                raise ValueError(f"Invalid file: {part}")
            part.replace(path)
            print("Installed", key, name, flush=True)


if __name__ == "__main__":
    install(Path("/staging"), Path("/weights"))
