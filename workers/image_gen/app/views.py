"""Shared camera labels and reference edits for FLUX.2 Klein."""

from io import BytesIO

from PIL import Image, ImageOps


CANONICAL_VIEWS = ("front", "back", "left", "right", "top", "bottom")
FLUX_VIEW_SIZE = 768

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
