"""Input validation and masked inpainting helpers for FLUX.2 Klein texture views."""

from io import BytesIO

from PIL import Image


MAX_TEXTURE_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_REFERENCE_SIDE = 8192
TEXTURE_VIEW_SIZES = (512, 768)


def _decode_image(payload: bytes, label: str, max_side: int = MAX_REFERENCE_SIDE) -> Image.Image:
    try:
        with Image.open(BytesIO(payload)) as decoded:
            width, height = decoded.size
            if width < 1 or height < 1 or max(width, height) > max_side:
                raise ValueError(f"{label} image dimensions are not supported")
            decoded.load()
            return decoded.copy()
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{label} must be a valid image") from exc


def read_texture_view_inputs(image_data: bytes, mask_data: bytes, reference_data: bytes):
    """Decode and validate the uploaded conditioning image, paint mask, and art reference."""
    payloads = (
        ("Image", image_data),
        ("Mask", mask_data),
        ("Reference", reference_data),
    )
    for label, payload in payloads:
        if not 1 <= len(payload) <= MAX_TEXTURE_UPLOAD_BYTES:
            raise ValueError(f"{label} must be between 1 byte and 20 MiB")

    image = _decode_image(image_data, "Image", max_side=max(TEXTURE_VIEW_SIZES))
    mask = _decode_image(mask_data, "Mask", max_side=max(TEXTURE_VIEW_SIZES))
    reference = _decode_image(reference_data, "Reference")

    if image.width != image.height or image.width not in TEXTURE_VIEW_SIZES:
        raise ValueError("Image must be a square 512 px or 768 px image")
    if mask.size != image.size:
        raise ValueError("Mask must have the same dimensions as the image")

    has_alpha = "A" in image.getbands() or "transparency" in image.info
    conditioning_image = image.convert("RGBA" if has_alpha else "RGB")
    paint_mask = mask.convert("L")
    if paint_mask.getextrema()[1] < 128:
        raise ValueError("Mask must contain at least one white paint pixel")

    reference.thumbnail((image.width, image.height), Image.Resampling.LANCZOS)
    if "A" in reference.getbands() or "transparency" in reference.info:
        rgba = reference.convert("RGBA")
        background = Image.new("RGB", rgba.size, (225, 225, 225))
        background.paste(rgba, mask=rgba.getchannel("A"))
        reference = background
    reference = reference.convert("RGB")
    # FLUX packs 16x16 pixel blocks. Keep thin or tiny references valid without stretching them.
    padded = tuple(((side + 15) // 16) * 16 for side in reference.size)
    if reference.size != padded:
        canvas = Image.new("RGB", padded, (225, 225, 225))
        canvas.paste(reference, ((padded[0] - reference.width) // 2, (padded[1] - reference.height) // 2))
        reference = canvas
    return conditioning_image, paint_mask, reference


def texture_view_prompt(prompt: str) -> str:
    """Normalize the user's material prompt and anchor it to the masked surface task."""
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Enter a texture prompt")
    if len(prompt) > 3000:
        raise ValueError("Prompt must be at most 3000 characters")
    return (
        "Apply the requested material only to the white masked surface regions:\n"
        f"{prompt}\n\n"
        "Keep the object's geometry, camera, scale and framing unchanged. "
        "Match the unmasked parts of the conditioning image."
    )


def run_texture_view_pipeline(
    pipe,
    *,
    prompt_inputs: dict,
    image: Image.Image,
    mask_image: Image.Image,
    image_reference: Image.Image,
    generator,
    num_inference_steps: int = 4,
    guidance_scale: float = 1.0,
    callback_on_step_end=None,
) -> Image.Image:
    """Run masked FLUX inpainting, then restore every pixel outside the paint mask."""
    call_args = {
        **prompt_inputs,
        "image": image,
        "mask_image": mask_image,
        "image_reference": image_reference,
        "width": image.width,
        "height": image.height,
        "strength": 1.0,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "generator": generator,
    }
    if callback_on_step_end is not None:
        call_args["callback_on_step_end"] = callback_on_step_end

    pipeline_image = image if image.mode == "RGB" else image.convert("RGB")
    call_args["image"] = pipeline_image
    generated = pipe(**call_args).images[0]
    if "A" in image.getbands():
        return Image.composite(
            generated.convert("RGBA"), image.convert("RGBA"), mask_image.convert("L"),
        )
    return Image.composite(generated.convert("RGB"), pipeline_image, mask_image.convert("L"))
