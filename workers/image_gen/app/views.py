"""Shared camera labels and reference edits for FLUX.2 Klein."""

from io import BytesIO
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageFilter, ImageOps


CANONICAL_VIEWS = ("front", "back", "left", "right", "top", "bottom")
FLUX_VIEW_SIZE = 768
GUIDE_BACKGROUND = (232, 232, 232)

_CAMERA_DIRECTIONS = {
    "front": "Camera centered directly in front of the object's main face, at mid-height. The rear and sides are hidden.",
    "back": "Camera centered directly behind the object, at mid-height, after orbiting to the opposite side. Show its rear face. Front-facing details are hidden.",
    "left": "Camera at mid-height on the left side as seen from the reference's front. Show a true profile with the object's front pointing toward image right.",
    "right": "Camera at mid-height on the right side as seen from the reference's front. Show a true profile with the object's front pointing toward image left.",
    "top": "Camera directly above the object at a 90-degree overhead angle, looking vertically down along the object's vertical axis. Show only the upper-facing surfaces and the complete top-down outline. Do not show the front face or a horizon. Keep the camera level with zero tilt. The object's front points toward the bottom edge of the image.",
    "bottom": "Camera directly below the object at a 90-degree underside angle, looking vertically up along the object's vertical axis. Show the underside of the base facing the camera and its complete bottom-up outline. Do not show the front face or a horizon. Keep the camera level with zero tilt. The object's front points toward the bottom edge of the image.",
}


def flux_view_prompt(view: str) -> str:
    if view not in CANONICAL_VIEWS:
        raise ValueError(f"Unknown camera view: {view}")
    return (
        f"Change the viewpoint of this exact object to a straight-on orthographic {view} view. "
        f"{_CAMERA_DIRECTIONS[view]} "
        "Keep the same object geometry, proportions, materials, colors and attached details. "
        "One complete object, centered and fully visible against a uniform light gray background. "
        "Use soft even lighting. The object is isolated with clear edges, as in a technical product turntable."
    )


def flux_view_anchor(data: bytes) -> Image.Image:
    with Image.open(BytesIO(data)) as original:
        if max(original.size) > 8192:
            raise ValueError("The source image is too large")
        image = ImageOps.exif_transpose(original).convert("RGBA")
    image.thumbnail((FLUX_VIEW_SIZE, FLUX_VIEW_SIZE), Image.Resampling.LANCZOS)
    background = Image.new("RGB", (FLUX_VIEW_SIZE, FLUX_VIEW_SIZE), (225, 225, 225))
    center = ((FLUX_VIEW_SIZE - image.width) // 2, (FLUX_VIEW_SIZE - image.height) // 2)
    background.paste(image, center, image.getchannel("A"))
    return background


def read_camera_guides(data: bytes) -> dict[str, bytes]:
    expected = {f"{name}.png" for name in CANONICAL_VIEWS}
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) != len(expected) or {item.filename for item in entries} != expected:
                raise ValueError("A camera bundle must contain exactly six labelled PNGs")
            if any(not 1 <= item.file_size <= 4 * 1024 * 1024 for item in entries):
                raise ValueError("A camera guide exceeds the 4 MiB limit")
            guides = {view: archive.read(f"{view}.png") for view in CANONICAL_VIEWS}
    except (BadZipFile, OSError, RuntimeError) as error:
        raise ValueError("Invalid camera guide archive") from error
    for guide in guides.values():
        with Image.open(BytesIO(guide)) as image:
            if (image.format != "PNG" or image.size != (FLUX_VIEW_SIZE, FLUX_VIEW_SIZE)
                    or image.mode != "RGBA" or image.getchannel("A").getbbox() is None):
                raise ValueError("Each camera guide must be a nonempty 768 px RGBA PNG")
    return guides


def guided_view_prompt(view: str) -> str:
    return (
        f"Refine the material finish and soft studio lighting of this exact orthographic {view} render. "
        "Keep the camera, edges, exact silhouette, scale and placement fixed. "
        "Retain the existing part count and surfaces. One object on a solid light gray background."
    )


def prompted_view_edit_prompt(positive_prompt: str, negative_prompt: str) -> str:
    parts = []
    if positive_prompt:
        parts.append(f"Requested changes to the reference image:\n{positive_prompt}")
    if negative_prompt:
        parts.append(f"Remove these features if present and leave them out of the result:\n{negative_prompt}")
    parts.append(
        "Use the requested camera angle and framing. If the request gives no camera or framing "
        "instructions, match the reference. Preserve the object's identity and details unaffected by the edits."
    )
    return "\n\n".join(parts)


def guide_conditioning(guide: Image.Image) -> Image.Image:
    background = Image.new("RGB", guide.size, GUIDE_BACKGROUND)
    return Image.composite(guide.convert("RGB"), background, guide.getchannel("A"))


def finish_guided_view(guide: Image.Image, styled: Image.Image) -> Image.Image:
    """Use a material tint from FLUX while retaining the geometry pass and its silhouette."""
    styled = styled.convert("RGB")
    pixels = np.asarray(styled, dtype=np.float32)
    alpha = guide.getchannel("A")
    expected = np.asarray(alpha) >= 128
    border = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]))
    background = np.median(border, axis=0)
    actual = np.max(np.abs(pixels - background), axis=2) > 24
    overlap = np.count_nonzero(actual & expected) / np.count_nonzero(actual | expected)
    if overlap < 0.64:
        return guide_conditioning(guide)

    # Transfer only broad color shifts. Edges and fine relief still come from the rendered mesh.
    tint = np.asarray(styled.filter(ImageFilter.GaussianBlur(radius=12)), dtype=np.float32)
    original = np.asarray(guide.convert("RGB"), dtype=np.float32)
    luminance = np.array((0.2126, 0.7152, 0.0722))
    tint -= (tint @ luminance)[:, :, None]
    original_chroma = original - (original @ luminance)[:, :, None]
    result = Image.fromarray((original + 0.45 * (tint - original_chroma)).clip(0, 255).astype(np.uint8))
    return Image.composite(result, Image.new("RGB", guide.size, GUIDE_BACKGROUND), alpha)
