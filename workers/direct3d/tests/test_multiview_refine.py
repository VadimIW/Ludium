"""Verify the mapping of Ludium's six physical cameras into Direct3D-V3 patches."""
import importlib.util
import unittest

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from app.geometry_alignment import fit_orientation
from app.multiview import VIEWS
from app.multiview_refine import _ViewDenoiser, axes_for, facing_weights, turn_indices, voxel_order


class CubicGrid(unittest.TestCase):
    def test_physical_camera_orientation(self):
        x, y, z = (2, 4, 6)
        expected = {"front": [2, 4, 6], "back": [5, 4, 1],
                    "left": [6, 4, 5], "right": [1, 4, 2],
                    "top": [2, 1, 4], "bottom": [5, 1, 3]}
        for role, result in expected.items():
            np.testing.assert_array_equal(turn_indices([[x, y, z]], axes_for(role), 8), [result])
        np.testing.assert_array_equal(axes_for("front", 1), axes_for("right"))
        np.testing.assert_array_equal(axes_for("left", 1), axes_for("front"))
        np.testing.assert_array_equal(axes_for("top", 1)[0], [0, 0, -1])
        np.testing.assert_array_equal(axes_for("bottom", 1)[0], [0, 0, 1])

    def test_patch_and_voxel_permutations_equal_turning_the_entire_field(self):
        patch, count = 8, 3
        cells = np.indices((count,) * 3).reshape(3, -1).T
        local = np.indices((patch,) * 3).reshape(3, -1).T
        points = cells[:, None] * patch + local
        for name in VIEWS:
            axis = axes_for(name)
            moved = turn_indices(points, axis, patch * count)
            np.testing.assert_array_equal(turn_indices(moved, axis.T, patch * count), points)
            order, reverse = voxel_order(name, patch)
            np.testing.assert_array_equal(order[reverse], np.arange(patch**3))
            rebuilt = turn_indices(cells, axis, count)[:, None] * patch + local[reverse]
            np.testing.assert_array_equal(rebuilt, moved)

    def test_surface_weights_favor_the_exposed_face(self):
        mesh = trimesh.creation.box(extents=(1, 1, 1)).subdivide().subdivide().subdivide()
        cells = np.array([[4, 4, 7], [4, 4, 0], [0, 4, 4], [7, 4, 4], [4, 7, 4], [4, 0, 4]])
        weights = facing_weights(mesh, cells, 8, VIEWS, .25)
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)
        self.assertTrue(np.all(weights >= 0))
        np.testing.assert_array_equal(weights.argmax(axis=1), np.arange(len(VIEWS)))
        self.assertTrue(np.all(weights[:, 0] >= .25 - 1e-6))
        with self.assertRaises(ValueError):
            facing_weights(mesh, cells, 8, ("front", "front"), .25)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Worker test requires PyTorch")
    def test_perturbing_right_image_affects_right_surface_with_one_shared_unconditional_call(self):
        import torch

        class Fake:
            out_channels = 1

            def __call__(self, x, coords, layout, timestep, context):
                return x + context.item()

        mesh = trimesh.creation.box().subdivide().subdivide().subdivide()
        cells = torch.tensor([[0, 0, 4, 4], [0, 7, 4, 4], [0, 4, 4, 0]], dtype=torch.int32)
        inputs = {k: torch.tensor([1.0]) for k in VIEWS}
        wrapper = _ViewDenoiser(Fake(), inputs, cells, mesh, 64, 8, .25)
        field = torch.randn((len(cells), 512))
        uncond = wrapper(field, cells, [], None, torch.zeros(1))
        torch.testing.assert_close(uncond, field)
        first = wrapper(field, cells, [], None, inputs["front"])
        torch.testing.assert_close(first, field + 1)
        inputs["right"].add_(1)
        second = wrapper(field, cells, [], None, inputs["front"])
        torch.testing.assert_close(first[[0, 2]], second[[0, 2]])
        self.assertGreater((second[1] - first[1]).mean().item(), .6)
        self.assertEqual(wrapper.calls, dict.fromkeys(VIEWS, 2))
        self.assertEqual(wrapper.unconditional_calls, 1)

        anchor = torch.tensor([3.])
        # Turning the reference frame 90° makes the front image cover world +X.
        reliability = {k: .5 for k in VIEWS}
        reliability["front"] = .9
        anchored = _ViewDenoiser(Fake(), inputs, cells, mesh, 64, 8, .65,
                                 concept=anchor, quarter_turns=1, agreement=reliability)
        expected = anchored(field, cells, [], None, anchor)
        self.assertAlmostEqual(sum(anchored.mean_weight.values()), 1., places=6)
        self.assertGreaterEqual(anchored.mean_weight["concept"], .65)
        torch.testing.assert_close(expected[1], field[1] + .65 * 3 + .35)
        self.assertEqual(anchored.calls["concept"], 1)

    def test_rotation_can_align_a_box_but_warned_masks_must_not_tip_it(self):
        sizes = {"front": (90, 72), "back": (90, 72), "left": (26, 72),
                 "right": (26, 72), "top": (90, 26), "bottom": (90, 26)}
        frames = {}
        for role, (w, h) in sizes.items():
            frame = Image.new("RGBA", (128, 128))
            ImageDraw.Draw(frame).rectangle((64-w//2, 64-h//2, 63+w//2, 63+h//2),
                                            fill=(80, 120, 140, 255))
            frames[role] = frame
        mesh = trimesh.creation.box(extents=(26, 72, 90))
        before = mesh.vertices.copy()
        rot, check = fit_orientation(mesh, frames)
        self.assertTrue(check["accepted"])
        self.assertGreater(check["applied_mean"], .95)
        np.testing.assert_allclose(rot.T @ rot, np.eye(3), atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(rot), 1.0, places=5)
        np.testing.assert_allclose(np.ptp(before @ rot.T, axis=0), [90, 72, 26], atol=.2)
        preserved, warning = fit_orientation(mesh, frames, view_warnings=("tilted_profiles",))
        self.assertFalse(warning["accepted"])
        np.testing.assert_array_equal(preserved, np.eye(3))
        np.testing.assert_array_equal(before, mesh.vertices)


if __name__ == "__main__":
    unittest.main()
