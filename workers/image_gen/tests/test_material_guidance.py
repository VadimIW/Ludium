import numpy as np
from PIL import Image, ImageDraw

from app.material_guidance import build_guidance, combine_detail


def fixture(size, box, fill, background=(215, 215, 215, 0)):
    image = Image.new("RGBA", size, background)
    ImageDraw.Draw(image).rounded_rectangle(box, radius=8, fill=fill)
    return image


def test_registered_view_keeps_accent_inside_the_matching_silhouette():
    source = fixture((128, 128), (30, 12, 97, 114), (24, 58, 110, 255))
    ImageDraw.Draw(source).rectangle((51, 35, 75, 43), fill=(200, 57, 48, 255))
    guide = fixture((128, 128), (22, 7, 96, 116), (130, 130, 130, 255))
    result = build_guidance(guide, guide.getchannel("A"), source, "front", "view")
    assert result.mode == "registered_view" and result.silhouette_iou > .85
    color = np.asarray(result.layout)
    accent = (color[:, :, 0] > 150) & (color[:, :, 2] < 100)
    y, x = np.where(accent)
    assert 52 < x.mean() < 67 and 31 < y.mean() < 42
    assert np.all(color[0, 0] == 199)


def test_oblique_pole_and_unmatched_camera_use_only_dominant_material():
    source = fixture((128, 128), (39, 5, 88, 122), (17, 44, 104, 255))
    ImageDraw.Draw(source).ellipse((54, 48, 75, 69), fill=(210, 45, 37, 255))
    wide = fixture((128, 128), (12, 38, 115, 89), (160, 160, 160, 255))
    for guide, role, requested in ((wide, "bottom", "view"), (source, "back", "material")):
        g = build_guidance(guide, guide.getchannel("A"), source, role, requested)
        assert g.mode == "material_sample"
        color = np.asarray(g.layout)[np.asarray(guide.getchannel("A")) > 128]
        assert np.all(color[:, 2] > color[:, 0] + 35)
        assert np.ptp(color, axis=0).max() == 0


def test_flux_adds_local_detail_without_reintroducing_a_foreign_marking():
    base = Image.new("RGB", (96, 96), (23, 55, 107))
    wrong = Image.new("RGB", base.size, (25, 55, 105))
    draw = ImageDraw.Draw(wrong)
    draw.rectangle((30, 25, 66, 45), fill=(220, 30, 35))
    for x in range(0, 24, 3):
        draw.line((x, 30, x, 60), fill=(38, 73, 125))
    output = np.asarray(combine_detail(wrong, base))
    assert np.all(output[:, :, 0] < output[:, :, 2])
    assert np.ptp(output[30:60, :20, 2]) > 4
    assert np.max(abs(output[35, 45].astype(float) - (23, 55, 107))) < 3
