from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.views import (
    CANONICAL_VIEWS, FLUX_VIEW_SIZE, GUIDE_BACKGROUND, finish_guided_view,
    guide_conditioning, read_camera_guides,
)


def camera_guide(view: str) -> bytes:
    image = Image.new("RGBA", (FLUX_VIEW_SIZE, FLUX_VIEW_SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((294, 250, 474, 514), radius=28, fill=(210, 210, 210, 255))
    if view == "top":
        draw.rectangle((332, 220, 432, 250), fill=(185, 90, 45, 255))
    if view == "bottom":
        draw.ellipse((355, 500, 407, 552), fill=(45, 85, 100, 255))
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def camera_bundle(names=CANONICAL_VIEWS) -> bytes:
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for name in names:
            archive.writestr(f"{name}.png", camera_guide(name))
    return data.getvalue()


def test_camera_guide_bundle_validates_labels_shape_and_orientation():
    guides = read_camera_guides(camera_bundle())
    assert tuple(guides) == CANONICAL_VIEWS
    decoded = {}
    for view, data in guides.items():
        with Image.open(BytesIO(data)) as guide:
            decoded[view] = np.asarray(guide.getchannel("A")) > 0
            assert guide.mode == "RGBA"
            assert guide.size == (FLUX_VIEW_SIZE, FLUX_VIEW_SIZE)
    assert np.count_nonzero(decoded["top"] ^ decoded["bottom"]) > 3000
    top_center = decoded["top"][235, 382]
    bottom_center = decoded["bottom"][526, 381]
    assert top_center and not decoded["bottom"][235, 382]
    assert bottom_center and not decoded["top"][526, 381]


def test_camera_guide_bundle_rejects_missing_extra_and_malformed_images():
    with pytest.raises(ValueError, match="exactly six"):
        read_camera_guides(camera_bundle(CANONICAL_VIEWS[:-1]))
    with pytest.raises(ValueError, match="exactly six"):
        read_camera_guides(camera_bundle((*CANONICAL_VIEWS[:-1], "unexpected")))
    with pytest.raises(ValueError, match="Invalid camera guide"):
        read_camera_guides(b"not a zip")


def test_guided_flux_removes_details_outside_the_mesh_silhouette():
    guide = Image.new("RGBA", (FLUX_VIEW_SIZE, FLUX_VIEW_SIZE), (0, 0, 0, 0))
    mask = Image.new("L", guide.size, 0)
    shape = ImageDraw.Draw(mask)
    shape.rounded_rectangle((282, 244, 486, 522), radius=30, fill=255)
    shape.rectangle((337, 214, 431, 246), fill=255)
    guide.putalpha(mask)

    styled = Image.new("RGB", guide.size, GUIDE_BACKGROUND)
    draw = ImageDraw.Draw(styled)
    draw.rounded_rectangle((282, 244, 486, 522), radius=30, fill=(25, 82, 98))
    draw.rectangle((337, 214, 431, 246), fill=(198, 102, 52))
    draw.ellipse((365, 180, 400, 215), fill=(200, 34, 30))

    result = np.asarray(finish_guided_view(guide, styled))
    guide_mask = np.asarray(mask) > 0
    assert result.shape == (FLUX_VIEW_SIZE, FLUX_VIEW_SIZE, 3)
    assert np.array_equal(result[~guide_mask], np.broadcast_to(GUIDE_BACKGROUND, result[~guide_mask].shape))
    assert tuple(result[197, 382]) == GUIDE_BACKGROUND
    assert not np.array_equal(result[300, 382], np.asarray(GUIDE_BACKGROUND))


def test_guide_conditioning_composites_transparency_on_neutral_background():
    guide = Image.open(BytesIO(camera_guide("bottom"))).convert("RGBA")
    conditioning = np.asarray(guide_conditioning(guide))
    assert conditioning.shape == (FLUX_VIEW_SIZE, FLUX_VIEW_SIZE, 3)
    assert tuple(conditioning[0, 0]) == GUIDE_BACKGROUND
    assert tuple(conditioning[526, 381]) != GUIDE_BACKGROUND
