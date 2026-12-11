"""Disk cache for the single, versioned white-clay instruction. Contains no asset images."""
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from dataclasses import dataclass
from importlib.metadata import version


log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FixedPromptCache:
    directory: Path
    key: str
    shape: tuple[int, int, int]

    @classmethod
    def for_model(cls, model_dir, prompt, device_capability):
        model = Path(model_dir)
        if not re.fullmatch(r"[a-f0-9]{40}", model.name.rsplit("@", 1)[-1]):
            return None
        try:
            config = json.loads((model / "transformer/config.json").read_bytes())
            shape = (1, 512, int(config["joint_attention_dim"]))
            files = sorted(p for component in ("text_encoder", "tokenizer") for p in (model / component).glob("*") if p.is_file())
            stamp = []
            for path in files:
                details = path.stat()
                stamp.append((str(path.relative_to(model)), details.st_size, details.st_mtime_ns))
            key = hashlib.sha256(json.dumps([
                "white_clay_v1", model.name, prompt, shape, "bfloat16", device_capability,
                [version(package) for package in ("diffusers", "transformers", "torch")], stamp,
            ]).encode()).hexdigest()
            return cls(model.parent / "white-clay-prompts", key, shape)
        except (OSError, ValueError, KeyError) as error:
            log.info("Prompt cache unavailable: %s", error)
            return None

    @property
    def path(self):
        return self.directory / (self.key + ".safetensors")

    @staticmethod
    def _digest(tensor):
        import torch
        return hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()

    def read(self):
        import torch
        from safetensors import SafetensorError, safe_open
        try:
            # The only payload is one BF16 tensor. Reject an unexpected header or tensor size.
            if self.path.stat().st_size > 2 * self.shape[1] * self.shape[2] + 16384:
                return None
            with safe_open(str(self.path), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
                if meta.get("key") != self.key or f.keys() != ["prompt"]:
                    return None
                if tuple(f.get_slice("prompt").get_shape()) != self.shape:
                    return None
                tensor = f.get_tensor("prompt")
                if tensor.dtype != torch.bfloat16 or self._digest(tensor) != meta.get("sha256"):
                    return None
                return tensor
        except FileNotFoundError:
            return None
        except (OSError, SafetensorError, ValueError) as error:
            log.info("Recomputing unreadable prompt cache: %s", error)
            return None

    def write(self, tensor):
        import torch
        from safetensors import SafetensorError
        from safetensors.torch import save_file
        if tuple(tensor.shape) != self.shape or tensor.dtype != torch.bfloat16:
            return False
        tensor = tensor.detach().cpu().contiguous()
        temporary = None
        try:
            self.directory.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as staged:
                temporary = Path(staged.name)
            save_file({"prompt": tensor}, str(temporary), metadata={"key": self.key, "sha256": self._digest(tensor)})
            os.replace(temporary, self.path)
            return True
        except (OSError, SafetensorError) as error:
            log.info("Using uncached prompt: %s", error)
            return False
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError as error:
                    log.info("Could not remove temporary prompt cache: %s", error)
