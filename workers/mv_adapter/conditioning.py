"""Optional studio-image conditioning for the separate specification-assisted trial."""
import io

import numpy as np
from PIL import Image, ImageOps

from app.crm import _restore_connected_colored_pixels


def studio_cutout(original, alpha):
    """Keep the original RGB when adding detail back to a foreground mask."""
    rgb = np.asarray(original.convert("RGB"), dtype=np.uint8)
    restored, _, _ = _restore_connected_colored_pixels(rgb, alpha)
    # A faintly coloured cast shadow can touch the bottom of the object.
    # Only expand segmentation into distinctly coloured connected features.
    chroma = np.ptp(rgb, axis=2)
    strong = (chroma >= 36) & (chroma >= rgb.max(axis=2) * 0.32)
    mask = np.where(strong, restored, alpha).astype(np.uint8)
    subject = original.convert("RGBA")
    subject.putalpha(Image.fromarray(mask))
    return subject


def studio_anchor(data, size):
    with Image.open(io.BytesIO(data)) as original:
        if max(original.size) > 8192:
            raise ValueError("The reference image is too large")
        image = ImageOps.exif_transpose(original).convert("RGBA")
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    if image.getchannel("A").getextrema()[0] == 255:
        from rembg import new_session, remove
        session = new_session("u2netp", providers=["CPUExecutionProvider"])
        mask = remove(image, session=session, only_mask=True).convert("L")
        image = studio_cutout(image, np.asarray(mask, dtype=np.uint8))
    box = image.getchannel("A").point(lambda x: 255 if x >= 64 else 0).getbbox()
    if not box:
        raise ValueError("Empty subject")
    image = image.crop(box)
    # A square object grows by up to sqrt(2) at a 45 degree turn.
    limit = round(size * 0.70)
    image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (127, 127, 127))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2), image.getchannel("A"))
    return canvas
