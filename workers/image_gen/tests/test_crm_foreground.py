import io
import sys

import numpy as np
from PIL import Image

from app.crm import _anchor_image, _restore_connected_colored_pixels


BACKGROUND = (236, 236, 236)
PURPLE = (120, 45, 170)


def wand_sample(nonuniform=False):
    height, width = 128, 128
    image = np.empty((height, width, 3), dtype=np.uint8)
    if nonuniform:
        for x in range(width):
            shade = 180 + x // 2
            image[:, x] = (shade, shade, shade)
    else:
        image[:] = BACKGROUND

    alpha = np.zeros((height, width), dtype=np.uint8)
    # U2NetP's reliable mask retains the central star while dropping the handle.
    alpha[20:40, 48:80] = 255
    image[20:40, 48:80] = (236, 154, 38)
    # A thin, strongly colored handle touches the reliable part of the silhouette.
    image[38:112, 59:69] = PURPLE
    return image, alpha


def test_recovers_thin_colored_stem_connected_to_foreground():
    image, reliable_alpha = wand_sample()

    recovered, added, uniform = _restore_connected_colored_pixels(image, reliable_alpha)

    assert uniform
    assert added >= 72 * 10
    assert np.all(recovered[38:112, 59:69] == 255)
    assert np.array_equal(recovered[20:40, 48:80], reliable_alpha[20:40, 48:80])


def test_keeps_detached_colored_spot_out_of_foreground():
    image, reliable_alpha = wand_sample()
    image[78:82, 92:96] = (245, 35, 38)

    recovered, _, uniform = _restore_connected_colored_pixels(image, reliable_alpha)

    assert uniform
    assert np.all(recovered[38:112, 59:69] == 255)
    assert np.all(recovered[78:82, 92:96] == 0)


def test_does_not_change_segmentation_for_nonuniform_background():
    image, reliable_alpha = wand_sample(nonuniform=True)

    recovered, added, uniform = _restore_connected_colored_pixels(image, reliable_alpha)

    assert not uniform
    assert added == 0
    assert np.array_equal(recovered, reliable_alpha)


def test_already_segmented_subject_does_not_gain_extra_pixels():
    image, _ = wand_sample()
    reliable_alpha = np.zeros(image.shape[:2], dtype=np.uint8)
    reliable_alpha[20:40, 48:80] = 255
    reliable_alpha[38:112, 59:69] = 255

    recovered, added, uniform = _restore_connected_colored_pixels(image, reliable_alpha)

    assert uniform
    assert added == 0
    assert np.array_equal(recovered, reliable_alpha)


def test_anchor_preserves_supplied_alpha_without_loading_rembg(monkeypatch):
    monkeypatch.setitem(sys.modules, "rembg", None)
    image = Image.new("RGBA", (64, 64), (230, 25, 45, 0))
    for y in range(8, 57):
        for x in range(27, 38):
            image.putpixel((x, y), (*PURPLE, 255))
    data = io.BytesIO()
    image.save(data, format="PNG")

    anchor = _anchor_image(data.getvalue(), 96)
    pixels = np.asarray(anchor)

    assert pixels.shape == (96, 96, 3)
    assert np.any((pixels[:, :, 0] > 80) & (pixels[:, :, 2] > 125))
    # Magenta RGB in fully transparent source pixels does not leak into the canvas.
    assert not np.any((pixels[:, :, 0] > 180) & (pixels[:, :, 2] < 100))
