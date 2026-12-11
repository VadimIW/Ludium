import importlib.util
from pathlib import Path
import tempfile
import unittest

from app.fixed_prompt import FixedPromptCache


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                     "Tests use the ML runtime's CPU tensors")
class FixedPromptTests(unittest.TestCase):
    def test_roundtrip_rejects_corruption_and_wrong_shapes(self):
        import torch
        with tempfile.TemporaryDirectory() as folder:
            cache = FixedPromptCache(Path(folder), "first", (1, 4, 8))
            tensor = torch.arange(32, dtype=torch.bfloat16).reshape(1, 4, 8)
            self.assertIsNone(cache.read())
            self.assertFalse(cache.write(tensor.float()))
            self.assertTrue(cache.write(tensor))
            self.assertTrue(torch.equal(tensor, cache.read()))
            with cache.path.open("r+b") as output:
                output.seek(-1, 2)
                last = output.read(1)[0]
                output.seek(-1, 2)
                output.write(bytes([last ^ 1]))
            self.assertIsNone(cache.read())
            self.assertTrue(cache.write(tensor))
            self.assertIsNone(FixedPromptCache(Path(folder), "first", (1, 4, 9)).read())
            self.assertIsNone(FixedPromptCache(Path(folder), "second", (1, 4, 8)).read())

    def test_unavailable_directory_keeps_generation_usable(self):
        import torch
        with tempfile.TemporaryDirectory() as folder:
            blocked = Path(folder) / "file"
            blocked.touch()
            cache = FixedPromptCache(blocked, "key", (1, 4, 8))
            self.assertFalse(cache.write(torch.zeros((1, 4, 8), dtype=torch.bfloat16)))
            self.assertIsNone(cache.read())
