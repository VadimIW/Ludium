"""Register an edited matte image to the original camera without changing its silhouette."""
import hashlib
from itertools import product

import numpy as np
from PIL import Image, ImageOps


def _transform(image, parameters, nearest=False):
    scale, dx, dy = parameters
    width, height = image.size
    cx, cy = (width - 1) / 2, (height - 1) / 2
    affine = (1 / scale, 0, cx - (cx + dx * width) / scale,
              0, 1 / scale, cy - (cy + dy * height) / scale)
    return image.transform(image.size, Image.Transform.AFFINE, affine,
                           resample=Image.Resampling.NEAREST if nearest else Image.Resampling.BICUBIC)


def _overlap(first, second):
    union = np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second) / union) if union else 0.0


def register_white_clay(source, edited_rgb, edited_alpha):
    """Undo the FLUX square letterbox, then optimize a bounded isotropic scale and translation."""
    width, height = source.size
    if edited_rgb.width != edited_rgb.height or edited_rgb.size != edited_alpha.size:
        raise ValueError("Expected a square FLUX edit and a matching foreground mask")
    # ImageOps.pad uses a round-to-nearest centered letterbox (also for portrait uploads).
    side = edited_rgb.width
    factor = side / max(width, height)
    w, h = max(1, round(width * factor)), max(1, round(height * factor))
    left, top = round((side - w) / 2), round((side - h) / 2)
    crop = (left, top, left + w, top + h)
    # The refiner's image encoder resamples to 1536. Bound temporary arrays on large uploads.
    factor = min(1.0, 1536 / max(width, height))
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    gray = ImageOps.grayscale(edited_rgb.crop(crop)).resize(size, Image.Resampling.LANCZOS)
    alpha = edited_alpha.crop(crop).resize(size, Image.Resampling.LANCZOS)
    original = source.getchannel("A")
    if original.size != size:
        original = original.resize(size, Image.Resampling.LANCZOS)
    goal = np.asarray(original.resize((256, 256), Image.Resampling.BILINEAR)) > 127
    sample = alpha.resize((256, 256), Image.Resampling.BILINEAR)
    if not goal.any() or not (np.asarray(sample) > 127).any():
        raise ValueError("Could not register the white clay: one foreground mask is empty")
    def score(parameters):
        return _overlap(goal, np.asarray(_transform(sample, parameters, nearest=True)) > 127)

    identity = (1., 0., 0.)
    best = identity
    initial = best_score = score(identity)
    for step in (.03, .015, .0075, .003):
        previous = best
        if best_score == 1.0:
            break
        for ds, dx, dy in product((-step, 0., step), repeat=3):
            candidate = (previous[0] + ds, previous[1] + dx, previous[2] + dy)
            if candidate == previous or not (.87 < candidate[0] < 1.13
                    and abs(candidate[1]) < .08 and abs(candidate[2]) < .08):
                continue
            value = score(candidate)
            if value > best_score:
                best, best_score = candidate, value
    target_mask = np.asarray(original) > 127
    original_iou = _overlap(np.asarray(alpha) > 127, target_mask)
    if best_score - initial >= .003:
        adjusted = _transform(alpha, best)
        adjusted_iou = _overlap(np.asarray(adjusted) > 127, target_mask)
        if adjusted_iou > original_iou:
            gray, alpha = _transform(gray, best), adjusted
        else:
            best, adjusted_iou = identity, original_iou
    else:
        best, adjusted_iou = identity, original_iou
    reference = gray.convert("RGB")
    reference.putalpha(alpha)
    return reference, {"recipe_revision": 1, "raw_iou": original_iou, "aligned_iou": adjusted_iou,
                       "scale": best[0], "shift_xy": [best[1] * size[0], best[2] * size[1]],
                       "size": list(size), "conditioning_rgba_sha256": hashlib.sha256(reference.tobytes()).hexdigest()}
