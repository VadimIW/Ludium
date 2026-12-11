import numpy as np
from PIL import Image, ImageDraw
import trimesh

from app.object_views import (
    _basis,
    _confirm_openings,
    _recover_openings,
    _restore_observed_front,
    object_views,
)
from app.view_guides import CAMERAS, _camera
from tests.test_multiview_geometry import reference_box


def _render(mesh, direction, up, left_color, size=144):
    _, _, face, *_ = _camera(mesh.vertices, mesh.faces, direction, up, size)
    colors = np.empty((len(mesh.faces), 3), dtype=np.uint8)
    colors[:] = (111, 128, 160)
    colors[mesh.face_normals[:, 0] < -0.9] = left_color
    colors[mesh.face_normals[:, 2] > 0.9] = (31, 97, 145)
    colors[mesh.face_normals[:, 1] > 0.9] = (200, 124, 80)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    valid = face >= 0
    rgba[valid, :3] = colors[face[valid]]
    rgba[valid, 3] = 255
    return Image.fromarray(rgba)


def test_observed_left_face_reaches_orthographic_side_from_three_quarter_concept():
    box = trimesh.creation.box(extents=(0.7, 0.86, 0.49))
    inputs = {k: _render(box, *pose, (110, 120, 125)) for k, pose in CAMERAS.items()}
    inputs["bottom"] = inputs["bottom"].transpose(Image.Transpose.ROTATE_180)
    concept = _render(box, *_basis(-42, 14), (215, 136, 35))
    result, meta = object_views(
        inputs, concept, lambda image: image.convert("RGBA"), size=144, source_pose="front_left"
    )
    assert set(result) == set(CAMERAS)
    assert -60 <= meta["concept_pose_degrees"][0] <= -24
    assert meta["concept_pose_mask_iou"] > 0.88
    assert meta["concept_projection_weight"]["left"] > 0.6
    left = np.asarray(result["left"])[72, 72, :3].astype(float)
    assert np.linalg.norm(left - [215, 136, 35]) < 35
    assert meta["concept_projection_weight"]["right"] < 0.07
    masks = {k: np.asarray(im.getchannel("A")) > 0 for k, im in result.items()}
    assert np.array_equal(masks["front"], np.fliplr(masks["back"]))
    assert np.array_equal(masks["left"], np.fliplr(masks["right"]))
    assert np.array_equal(masks["top"], np.fliplr(masks["bottom"]))


def test_opaque_face_is_recovered_only_where_the_front_artwork_supports_it():
    views = reference_box()
    artwork = views["front"].copy()
    for role in ("front", "back"):
        ImageDraw.Draw(views[role]).rectangle((45, 39, 82, 74), fill=(0, 0, 0, 0))
    opening = views["front"].copy()
    convert = lambda img: img.convert("RGBA")
    assert _restore_observed_front(dict(views), opening, convert) == {}
    fixed = _restore_observed_front(views, artwork, convert)
    assert fixed["front"] == fixed["back"] == 38 * 36
    assert views["front"].getpixel((64, 56)) == (160, 85, 40, 255)


def test_opening_recovery_requires_two_images_and_an_unobstructed_opposite_view():
    frames = reference_box()
    front = frames["front"].copy()
    ImageDraw.Draw(front).rectangle((39, 27, 62, 49), fill=(0, 0, 0, 0))
    empty = np.asarray(front.getchannel("A")) >= 128
    solid = np.asarray(frames["front"].getchannel("A")) >= 128
    assert _confirm_openings(frames["front"], solid, front, front) is None
    assert _confirm_openings(front, empty, frames["front"], frames["front"]) is None
    opening = _confirm_openings(front, empty, front, front)
    assert opening is not None
    for role, bounds in (("front",(39,27,62,49)),("back",(65,27,88,49))):
        image=Image.new("RGB",(128,128),(125,125,125))
        image.paste(frames[role],mask=frames[role].getchannel("A"))
        ImageDraw.Draw(image).rectangle(bounds,fill=(98,99,101))
        frames[role]=image
    blocked=frames.copy()
    blocked["back"]=frames["back"].copy()
    ImageDraw.Draw(blocked["back"]).rectangle((65,27,88,49),fill=(34,125,169))
    convert=lambda image: image.convert("RGBA")
    assert not _recover_openings(blocked, opening, convert)
    assert blocked["front"].mode=="RGB"
    assert _recover_openings(frames, opening, convert)=={"front":552,"back":552}
    assert frames["front"].getpixel((50,39))[3]==0
    assert frames["back"].getpixel((77,39))[3]==0
    assert frames["back"].getpixel((50,39))[3]==255
