import numpy as np
from PIL import Image, ImageDraw
from unittest import TestCase

from app.multiview import VIEWS, reconstruct


def reference_box():
    # Orthographic dimensions X:Y:Z = 72:98:42, centered on the same origin.
    extents = {"front":(72,98),"back":(72,98),"left":(42,98),
               "right":(42,98),"top":(72,42),"bottom":(72,42)}
    images = {}
    for role, (w,h) in extents.items():
        frame = Image.new("RGBA",(128,128))
        ImageDraw.Draw(frame).rectangle((64-w//2,64-h//2,63+w//2,63+h//2),fill=(160,85,40,255))
        images[role] = frame
    return images


def no_segmentation(_):
    raise AssertionError("An explicit alpha channel should be used directly")


def test_off_axis_input_changes_reconstructed_solid_with_front_held_fixed():
    reference = reference_box()
    full, _, a = reconstruct(reference, no_segmentation, grid_size=64)
    edited = dict(reference)
    edited["right"] = reference["right"].copy()
    ImageDraw.Draw(edited["right"]).rectangle((57,47,85,81),fill=(0,0,0,0))
    changed, _, b = reconstruct(edited, no_segmentation, grid_size=64)
    assert edited["front"].tobytes() == reference["front"].tobytes()
    assert a["coarse_geometry_sha256"] != b["coarse_geometry_sha256"]
    assert abs(changed.volume) < 0.9*abs(full.volume)
    assert full.is_watertight and changed.is_watertight
    assert set(a["view_calibration"]) == set(VIEWS)
    assert min(v["coarse_mask_iou"] for v in a["view_calibration"].values()) > 0.92
    assert np.allclose(full.extents/full.extents.max(), [72/98,1,42/98],atol=0.035)


def test_missing_camera_is_not_a_single_view_fallback():
    frames=reference_box()
    del frames["back"]
    with TestCase().assertRaisesRegex(ValueError,"six|front, back"):
        reconstruct(frames,no_segmentation)
