"""FLUX conditioning used for the optional Direct3D-V3 relief pass."""
import io

from PIL import Image, ImageOps

SIZE = 768
PROMPT = (
    "Change only the material of the object in this exact image. Make an unpainted sculptor study entirely of "
    "matte white clay, lit by one broad soft light from the upper left and gentle sky fill. White neutral studio "
    "background, no ground shadow. Keep exactly the same camera, silhouette, position, size, perspective, openings, "
    "negative spaces, part count and all structural details. Remove pigment, lettering, illustrations, metallic "
    "reflections and color boundaries. Show real seams, bevels and recesses through soft gray shading. Preserve every "
    "visible opening. Single object, single original view, no new details or ornaments."
)


def prepare_anchor(data: bytes) -> bytes:
    with Image.open(io.BytesIO(data)) as original:
        if max(original.size) > 8192:
            raise ValueError("Reference images must be at most 8192 pixels per side")
        oriented = ImageOps.exif_transpose(original)
        if "A" in oriented.getbands() or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            if not rgba.getchannel("A").getbbox():
                raise ValueError("The reference image has no visible subject")
            rgb = Image.new("RGB", rgba.size, (225, 225, 225))
            rgb.paste(rgba, mask=rgba.getchannel("A"))
        else:
            rgb = oriented.convert("RGB")
        anchor = ImageOps.pad(rgb, (SIZE, SIZE), Image.Resampling.LANCZOS, color=(225, 225, 225))
    encoded = io.BytesIO()
    anchor.save(encoded, format="PNG", compress_level=1)
    return encoded.getvalue()
