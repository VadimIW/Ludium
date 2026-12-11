import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from download import valid
from prepare import prepare
from run import LAYOUTS, adapter_name, camera_controls
from conditioning import studio_cutout


class Cameras(unittest.TestCase):
    def test_signed_directions_for_ludium(self):
        controls = camera_controls("axes", 8, "cpu").numpy() * 2 - 1
        expected = {"front": (0, -1, 0), "back": (0, 1, 0), "right": (1, 0, 0),
                    "left": (-1, 0, 0), "top": (0, 0, 1), "bottom": (0, 0, -1)}
        for role, frame in zip(LAYOUTS["axes"], controls, strict=True):
            position = np.array(expected[role])[:, None, None]
            np.testing.assert_allclose(frame[:3] + position, 0, atol=1e-6)
            np.testing.assert_allclose(frame[3:] - position, 0, atol=1e-6)

    def test_authors_orbit_and_beta_have_no_poles(self):
        self.assertEqual(list(LAYOUTS["orbit"].values()), [(v, 0) for v in (0, 45, 90, 180, 270, 315)])
        self.assertEqual(list(LAYOUTS["beta"]), ["front", "right", "back", "left"])
        self.assertNotEqual(adapter_name("orbit"), adapter_name("beta"))
        row = camera_controls("orbit", 8, "cpu").numpy()[:, 3:, 0, 0] * 2 - 1
        direction = np.deg2rad([0, 45, 90, 180, 270, 315])
        np.testing.assert_allclose(row[:, 0], np.sin(direction), atol=1e-6)
        np.testing.assert_allclose(row[:, 1], -np.cos(direction), atol=1e-6)
        np.testing.assert_allclose(row[:, 2], 0, atol=1e-6)


class Sources(unittest.TestCase):
    def test_mask_recovery_preserves_original_rgb_and_excludes_tinted_shadow(self):
        source = np.full((64, 64, 3), 225, dtype=np.uint8)
        source[10:30, 20:44] = (30, 60, 110)
        source[30:44, 26:34] = (245, 100, 33)
        source[44:52, 18:46] = (144, 121, 119)
        alpha = np.zeros((64, 64), dtype=np.uint8)
        alpha[10:30, 20:44] = 255
        output = np.asarray(studio_cutout(Image.fromarray(source), alpha))
        np.testing.assert_array_equal(output[:, :, :3], source)
        self.assertTrue(np.all(output[30:44, 26:34, 3] == 255))
        self.assertFalse(output[44:52, 18:46, 3].any())

    def test_lock_distinguishes_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "sample"
            p.write_bytes(b"abc")
            spec = {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
            self.assertTrue(valid(p, spec))
            p.write_bytes(b"ABC")
            self.assertFalse(valid(p, spec))

    def test_refuse_source_or_seed_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            (p / "k/inputs").mkdir(parents=True)
            (p / "k/concept.png").write_bytes(b"concept")
            (p / "k/inputs/front-art.png").write_bytes(b"guide")
            original = {"concept_sha256": hashlib.sha256(b"concept").hexdigest(),
                        "sets": {"object": {"seed": 3}}}
            sources = {"seed": 3, "hashes": {"front-art.png": hashlib.sha256(b"guide").hexdigest()}}
            (p / "summary.json").write_text(json.dumps({"files": {"k": original}}))
            (p / "k/inputs/sources.json").write_text(json.dumps(sources))
            prepare(p, p / "frozen")
            self.assertEqual((p / "frozen/k/inputs/front-art.png").read_bytes(), b"guide")
            (p / "k/concept.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                prepare(p, p / "frozen")
            sources["seed"] = 4
            (p / "k/inputs/sources.json").write_text(json.dumps(sources))
            with self.assertRaisesRegex(ValueError, "seed"):
                prepare(p, p / "frozen")


if __name__ == "__main__":
    unittest.main()
