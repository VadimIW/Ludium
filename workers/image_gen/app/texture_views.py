"""Input validation and masked inpainting helpers for FLUX.2 Klein texture views."""

from io import BytesIO
import colorsys

from PIL import Image
import numpy as np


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


def read_texture_view_inputs(
    image_data: bytes,
    mask_data: bytes,
    reference_data: bytes,
    *,
    preserve_reference_alpha: bool = False,
):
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
    reference_has_alpha = "A" in reference.getbands() or "transparency" in reference.info
    if reference_has_alpha:
        rgba = reference.convert("RGBA")
        if preserve_reference_alpha:
            reference = rgba
        else:
            background = Image.new("RGB", rgba.size, (225, 225, 225))
            background.paste(rgba, mask=rgba.getchannel("A"))
            reference = background
    reference = reference.convert("RGBA" if preserve_reference_alpha and reference_has_alpha else "RGB")
    # FLUX packs 16x16 pixel blocks. Keep thin or tiny references valid without stretching them.
    padded = tuple(((side + 15) // 16) * 16 for side in reference.size)
    if reference.size != padded:
        canvas = Image.new(
            reference.mode,
            padded,
            (225, 225, 225, 0) if reference.mode == "RGBA" else (225, 225, 225),
        )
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


def material_reference(concept: Image.Image, camera: str, reference_camera: str | None = None) -> Image.Image:
    """Keep side-specific details when the reference depicts this exact camera."""
    if reference_camera is not None and reference_camera != camera:
        raise ValueError("Reference belongs to another paint camera")
    if camera == "front" or reference_camera == camera:
        return concept
    from .material_guidance import _subject

    subject, _ = _subject(concept)
    if not subject.any():
        return concept
    rgb = np.asarray(concept.convert("RGB"))
    ys = np.flatnonzero(subject.any(1))
    # Elevations keep material order along the height. The poles sample the exposed end.
    lo, hi = ys[0], ys[-1] + 1
    if camera == "top":
        hi = lo + max(2, round(0.23 * (hi - lo)))
    elif camera == "bottom":
        lo = hi - max(2, round(0.23 * (hi - lo)))
    limits = np.linspace(lo, hi, 9).astype(int)
    board = np.zeros((256, 192, 3), np.uint8)
    for i, (start, end) in enumerate(zip(limits, limits[1:])):
        pixels = rgb[start : max(start + 1, end)][subject[start : max(start + 1, end)]]
        if not len(pixels):
            pixels = rgb[subject]
        median = np.median(pixels, axis=0)
        dist = np.linalg.norm(pixels - median, axis=1)
        # A small accent in a band cannot turn into a second object or a repeated decal.
        close = pixels[dist <= np.quantile(dist, 0.54)]
        for j in range(6):
            board[i * 32 : (i + 1) * 32, j * 32 : (j + 1) * 32] = np.percentile(
                close, 35 + 6 * j, axis=0
            )
    return Image.fromarray(board)


def _pigment(rgb):
    h, s, v = colorsys.rgb_to_hsv(*(rgb / 255))
    if v < 0.17:
        name = "charcoal"
    elif s < 0.10:
        name = "neutral grey" if v < 0.78 else "light grey"
    elif 0.53 <= h < 0.74 and s < 0.43:
        name = "slate blue-grey"
    elif 0.44 <= h < 0.57:
        name = "teal"
    elif 0.025 <= h < 0.125 and v < 0.83:
        name = "brown"
    else:
        names = (
            "red",
            "amber",
            "yellow",
            "green",
            "green",
            "turquoise",
            "blue",
            "blue",
            "purple",
            "purple",
            "rose",
            "red",
        )
        name = names[min(11, int(h * 12))]
    return f"{name} " + ("#%02x%02x%02x" % tuple(np.rint(rgb).astype(int)))


def visible_palette_prompt(hint, mask, camera):
    """Describe only the pigments visible to this camera, in decreasing order of area."""
    data = np.asarray(hint.convert("RGB"))[np.asarray(mask.convert("L")) >= 128]
    if not len(data):
        raise ValueError("Material hint has no visible surface")
    quantized = Image.fromarray(data[:: max(1, len(data) // 32000)][None]).quantize(colors=6)
    colors = np.array(quantized.getpalette()).reshape(-1, 3)
    entries = []
    for count, index in sorted(quantized.getcolors(), reverse=True):
        if count < 0.035 * quantized.width:
            continue
        entries.append(f"{_pigment(colors[index])} ({count/quantized.width:.0%})")
    bands = ""
    if camera in ("left", "right"):
        subject = np.asarray(mask.convert("L")) >= 128
        rgb = np.asarray(hint.convert("RGB"), dtype=float)
        ys = np.flatnonzero(subject.any(1))
        groups = []
        boundaries = np.linspace(ys[0], ys[-1] + 1, 21, dtype=int)
        for i, (lo, hi) in enumerate(zip(boundaries, boundaries[1:])):
            sample = rgb[lo:hi][subject[lo:hi]]
            if not len(sample):
                continue
            pigment = np.median(sample, axis=0)
            if groups and np.linalg.norm(pigment - groups[-1][2]) < 36:
                groups[-1][1] = i + 1
            else:
                groups.append([i, i + 1, pigment])
        notes = [f"{lo*5}%-{hi*5}% use {_pigment(c)}" for lo, hi, c in groups if hi - lo >= 2]
        bands = (
            " From the object's top edge down to its base the material bands are: "
            + ", ".join(notes)
            + "."
        )
    return (
        " This camera's visible material areas, in order of prominence, are "
        + ", ".join(entries)
        + "."
        + bands
        + " Match those pigments and their exact locations on the second image. Carry the main surface material all the way to its edges."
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
    layout: Image.Image | None = None,
    raw_style: bool = False,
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

    original_rgb = image if image.mode == "RGB" else image.convert("RGB")
    pipeline_image = original_rgb
    if layout is not None:
        pipeline_image = Image.composite(layout.convert("RGB"), pipeline_image, mask_image.convert("L"))
    call_args["image"] = pipeline_image
    generated = pipe(**call_args).images[0]
    if raw_style:
        # QA must see the actual edit, including silhouette drift outside the mask.
        return generated.convert("RGB")
    if layout is not None:
        from .material_guidance import combine_detail

        generated = combine_detail(generated, layout)
    if "A" in image.getbands():
        return Image.composite(
            generated.convert("RGBA"), image.convert("RGBA"), mask_image.convert("L"),
        )
    return Image.composite(generated.convert("RGB"), original_rgb, mask_image.convert("L"))
