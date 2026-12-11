"""CRM stage-one adapter. One reference guides all six orthographic images."""

import io
from pathlib import Path
import sys
import zipfile
from collections import deque

from .config import config
from .views import CANONICAL_VIEWS

# Camera indices in the upstream imagedream/camera_utils.py.
CRM_CAMERAS = ("front", "left", "bottom", "back", "right", "top")


def ordered_cameras(camera_indices, reference_position):
    cameras = list(camera_indices)
    if not 0 <= reference_position < len(cameras):
        raise ValueError("Invalid CRM conditioning frame")
    del cameras[reference_position]
    if sorted(cameras) != list(range(len(CRM_CAMERAS))):
        raise ValueError("CRM checkpoint must generate each of the six orthographic views")
    return [cameras.index(CRM_CAMERAS.index(view)) for view in CANONICAL_VIEWS]


def _dilate_8(mask):
    import numpy as np

    height, width = mask.shape
    padded = np.pad(mask, 1, mode="constant")
    expanded = np.zeros_like(mask)
    for y_offset in range(3):
        for x_offset in range(3):
            expanded |= padded[y_offset:y_offset + height, x_offset:x_offset + width]
    return expanded


def _restore_connected_colored_pixels(rgb, alpha):
    """Recover saturated detail connected to U2NetP on a flat studio background."""
    import numpy as np

    rgb = np.asarray(rgb, dtype=np.uint8)
    alpha = np.asarray(alpha, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or alpha.shape != rgb.shape[:2]:
        raise ValueError("RGB and alpha foreground inputs must have matching image dimensions")

    rgb16 = rgb.astype(np.int16)
    border = np.concatenate((rgb16[0], rgb16[-1], rgb16[:, 0], rgb16[:, -1]), axis=0)
    background = np.median(border, axis=0)
    border_spread = np.max(np.abs(border - background), axis=1)
    if float(np.percentile(border_spread, 95)) > 16:
        return alpha.copy(), 0, False

    channel_max = rgb16.max(axis=2)
    channel_min = rgb16.min(axis=2)
    color_distance = np.max(np.abs(rgb16 - background), axis=2)
    saturated = channel_max - channel_min >= 18
    distinctive = (color_distance >= 18) & saturated
    if not distinctive.any():
        return alpha.copy(), 0, True

    trusted = alpha >= 128
    searchable = _dilate_8(distinctive)
    foreground_neighbors = _dilate_8(trusted)
    seeds = np.flatnonzero(searchable & foreground_neighbors)
    if seeds.size == 0:
        return alpha.copy(), 0, True

    height, width = alpha.shape
    flat_searchable = searchable.reshape(-1)
    flat_distinctive = distinctive.reshape(-1)
    flat_touchable = foreground_neighbors.reshape(-1)
    visited = np.zeros(height * width, dtype=bool)
    recovered = np.zeros(height * width, dtype=bool)
    for seed in seeds:
        seed = int(seed)
        if visited[seed]:
            continue
        pending = deque([seed])
        visited[seed] = True
        component = []
        contact_pixels = 0
        while pending:
            current = pending.popleft()
            if flat_distinctive[current]:
                component.append(current)
            if flat_touchable[current]:
                contact_pixels += 1
            y, x = divmod(current, width)
            for next_y in range(max(0, y - 1), min(height, y + 2)):
                for next_x in range(max(0, x - 1), min(width, x + 2)):
                    neighbor = next_y * width + next_x
                    if flat_searchable[neighbor] and not visited[neighbor]:
                        visited[neighbor] = True
                        pending.append(neighbor)
        if contact_pixels >= 2 and len(component) >= 3:
            recovered[component] = True

    recovered = recovered.reshape((height, width))
    added = int(np.count_nonzero(recovered & ~trusted))
    if not added:
        return alpha.copy(), 0, True
    result = alpha.copy()
    result[recovered] = 255
    return result, added, True


def _anchor_image(data, size):
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as original:
        if max(original.size) > 8192:
            raise ValueError("The reference image is too large")
        image = ImageOps.exif_transpose(original).convert("RGBA")
    image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    if image.getchannel("A").getextrema()[0] == 255:
        import numpy as np
        from rembg import new_session, remove
        session = new_session("u2netp", providers=["CPUExecutionProvider"])
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        image = remove(image, session=session).convert("RGBA")
        recovered_alpha, _, _ = _restore_connected_colored_pixels(
            rgb,
            np.asarray(image.getchannel("A"), dtype=np.uint8),
        )
        image.putalpha(Image.fromarray(recovered_alpha))
    bounds = image.getchannel("A").getbbox()
    if not bounds:
        raise ValueError("The source image has no visible subject")
    image = image.crop(bounds)
    image.thumbnail((round(size * 0.9), round(size * 0.9)), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (127, 127, 127))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2), image.getchannel("A"))
    return canvas


def generate_views(model_dir, source_image, seed, output_paths, progress, views=CANONICAL_VIEWS):
    import torch
    from omegaconf import OmegaConf
    from PIL import Image

    crm_dir = Path(config.CRM_SOURCE)
    sys.path.insert(0, str(crm_dir))
    from imagedream.ldm.util import get_obj_from_str, instantiate_from_config, set_seed

    device, dtype = "cuda", torch.float16
    stage = OmegaConf.load(crm_dir / "configs/nf7_v3_SNR_rd_size_stroke.yaml").config
    order = ordered_cameras(stage.sampler.params.camera_views, stage.sampler.params.ref_position)
    if not views or len(set(views)) != len(views) or any(view not in CANONICAL_VIEWS for view in views):
        raise ValueError("Requested camera views must be selected from the six orthographic views")
    if len(views) != len(output_paths):
        raise ValueError("Each requested camera view must have one output path")
    image = _anchor_image(source_image, 256)
    set_seed(seed)
    checkpoint = Path(model_dir) / "pixel-diffusion.pth"
    weights = torch.load(
        checkpoint, map_location="cpu", weights_only=True, mmap=zipfile.is_zipfile(checkpoint),
    )
    model_config = OmegaConf.load(crm_dir / stage.models.config).model
    has_clip = all(
        name in weights for name in (
            "clip_model.model.visual.conv1.weight",
            "clip_model.model.token_embedding.weight",
        )
    )
    if has_clip:
        # The pinned checkpoint includes both CLIP towers. Skip OpenCLIP's duplicate download.
        model_config.params.clip_config.params.version = None
    model = instantiate_from_config(model_config)
    loaded = model.load_state_dict(weights, strict=False)
    if has_clip:
        parameters = dict(model.clip_model.named_parameters(prefix="clip_model"))
        if any(name in parameters for name in loaded.missing_keys):
            raise RuntimeError("The CRM checkpoint has incomplete CLIP weights")
    del weights
    model = model.to(device=device, dtype=dtype).eval()
    model.device = device
    sampler = get_obj_from_str(stage.sampler.target)(model, device=device, dtype=dtype, **stage.sampler.params)
    sampler.seed = seed
    progress(0.3, "generating_orthographic_views")
    with torch.inference_mode():
        frames = sampler.i2i(
            model, sampler.size, "3D assets", sampler.uc, sampler.sampler,
            ip=image, step=30, scale=5.5, batch_size=sampler.batch_size, dtype=dtype,
            device=device, camera=sampler.camera, num_frames=sampler.num_frames,
            pixel_control=True, transform=sampler.image_transform, offset_noise=sampler.offset_noise,
        )
    frames.pop(sampler.ref_position)
    if len(frames) != len(CANONICAL_VIEWS):
        raise RuntimeError("CRM did not produce six images")
    view_indices = dict(zip(CANONICAL_VIEWS, order, strict=True))
    for path, view in zip(output_paths, views, strict=True):
        index = view_indices[view]
        Image.fromarray(frames[index]).save(path, format="PNG")
    progress(0.99, "saving_views")
