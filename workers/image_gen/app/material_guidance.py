"""Use a registered camera view for material layout, or a feature-free surface sample."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


@dataclass
class MaterialGuidance:
    layout: Image.Image
    reference: Image.Image
    mode: str
    silhouette_iou: float
    aspect_agreement: float


def _filled_mask(binary):
    """Fill enclosed highlights using a connected flood from outside the frame."""
    padded = np.pad(binary.astype(np.uint8) * 255, 1)
    image = Image.fromarray(padded).filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    ImageDraw.floodfill(image, (0, 0), 128)
    return np.asarray(image)[1:-1, 1:-1] != 128


def _subject(image):
    if "A" in image.getbands():
        alpha = np.asarray(image.getchannel("A"))
        if np.any(alpha < 32) and np.any(alpha > 128):
            return alpha >= 128, True
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    edge = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
    bg = np.median(edge, axis=0)
    difference = np.max(abs(rgb - bg), axis=2)
    background_noise = np.percentile(np.max(abs(edge - bg), axis=1), 85)
    threshold = np.clip(background_noise + 18, 30, 75)
    mask = difference > threshold
    # A softly shadowed studio floor usually has the chromaticity of the background.
    if np.ptp(bg) < 22 and min(bg) > 155 and np.mean(np.ptp(rgb, axis=2) > 40) > .05:
        mask &= (np.ptp(rgb, axis=2) > 21) | (difference > 74)
    mask = _filled_mask(mask)
    area = np.mean(mask)
    return mask, bool(.025 < area < .94 and background_noise < 48)


def _box(mask):
    ys, xs = np.where(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)


def _alignment(source, target):
    src, dst = _box(source), _box(target)
    if src is None or dst is None:
        return 0., 0.
    sx, sy, ex, ey = src
    tx, ty, ux, uy = dst
    sw, sh, tw, th = ex-sx, ey-sy, ux-tx, uy-ty
    ratio = (sw/sh)/(tw/th)
    scale = min(tw/sw, th/sh)
    w, h = max(1, round(sw*scale)), max(1, round(sh*scale))
    fitted = np.zeros_like(target)
    x, y = tx + (tw-w)//2, ty + (th-h)//2
    resized = Image.fromarray(source[sy:ey, sx:ex]).resize((w, h), Image.Resampling.NEAREST)
    fitted[y:y+h, x:x+w] = np.asarray(resized)
    return float((fitted & target).sum() / (fitted | target).sum()), min(ratio, 1/ratio)


def _diffuse(rgb, mask):
    """Reduce baked studio highlights on predominantly colorful objects."""
    raw = rgb.astype(np.float32)
    hsv = np.asarray(Image.fromarray(rgb).convert("HSV"), dtype=np.float32)
    chromatic = (hsv[:, :, 1] > 64) & (hsv[:, :, 2] > 22) & mask
    if chromatic.sum() < .48 * mask.sum():
        return rgb
    # Replace isolated achromatic glints only when they are a small minority of the subject.
    sat_limit = min(130., np.percentile(hsv[:, :, 1][chromatic], 35) * .63)
    glint = mask & (hsv[:, :, 1] < sat_limit) & (hsv[:, :, 2] > 145)
    if 0 < glint.sum() < .13 * mask.sum():
        valid = mask & ~glint
        missing = glint.copy()
        for _ in range(24):
            total = np.zeros_like(raw)
            count = np.zeros(mask.shape, dtype=np.uint8)
            for dest, src in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:-1, :], np.s_[1:, :]),
                              (np.s_[:, 1:], np.s_[:, :-1]), (np.s_[:, :-1], np.s_[:, 1:])):
                total[dest] += raw[src] * valid[src][..., None]
                count[dest] += valid[src]
            grow = missing & (count > 0)
            if not grow.any():
                break
            raw[grow] = total[grow] / count[grow, None]
            valid[grow], missing[grow] = True, False
    # Compress exposure variation within broad hue families, keeping relief and printed detail.
    hsv = np.asarray(Image.fromarray(raw.clip(0, 255).astype(np.uint8)).convert("HSV"), dtype=np.float32)
    groups = ((hsv[:, :, 0] + 8) // 16).astype(np.int16) % 16
    for group in np.unique(groups[chromatic]):
        member = mask & (hsv[:, :, 1] > 58) & (hsv[:, :, 2] > 22) & (groups == group)
        if member.sum() < .015 * mask.sum():
            continue
        values = hsv[:, :, 2][member]
        mid = np.percentile(values, 58)
        gain = (.53 + .47 * mid / np.maximum(values, 1)).clip(.65, 1.65)
        raw[member] *= gain[:, None]
    # Glossy reference photos often split one pigment into a dark sky reflection
    # and a pale floor reflection. Retain accent hues and neutral printed markings.
    hue = hsv[:, :, 0]
    histogram = np.bincount((hue[chromatic] // 8).astype(int), minlength=32)
    peak = np.argmax(histogram + np.roll(histogram, 1) + np.roll(histogram, -1)) * 8 + 4
    delta = abs((hue - peak + 128) % 256 - 128)
    main = mask & (delta < 18) & (hsv[:, :, 1] > 70) & (hsv[:, :, 2] > 22)
    if main.sum() > .53 * mask.sum():
        pigment = np.percentile(raw[main], 57, axis=0)
        affinity = np.clip((25 - delta) / 10, 0, 1) * np.clip((hsv[:, :, 1]-35)/45, 0, 1)
        affinity *= np.clip((hsv[:, :, 2]-13)/18, 0, 1) * mask
        raw += .74 * affinity[:, :, None] * (pigment - raw)
    return raw.clip(0, 255).astype(np.uint8)


def _sample(rgb, subject):
    """Choose a contiguous patch typical of the main surface, away from silhouette and logos."""
    if not subject.any():
        subject = np.ones(rgb.shape[:2], dtype=bool)
    x, y, ex, ey = _box(subject)
    # The median is insensitive to an accent occupying a small part of an object's surface.
    middle = np.median(rgb[subject], axis=0)
    difference = np.linalg.norm(rgb.astype(np.float32) - middle, axis=2)
    score = np.where(subject, 170 - np.minimum(difference, 160), -800.)
    width = max(1, min(64, max(4, min(ex-x, ey-y)//5), ex-x, ey-y))
    integral = np.pad(score, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    windows = integral[width:, width:] - integral[:-width, width:] - integral[width:, :-width] + integral[:-width, :-width]
    sy, sx = np.unravel_index(windows.argmax(), windows.shape)
    patch = rgb[sy:sy+width, sx:sx+width].copy()
    patch[~subject[sy:sy+width, sx:sx+width]] = middle
    return patch


def _registered_color(rgb, source, target):
    """Map each silhouette scanline and sample inside the reference foreground at its rim."""
    sx, sy, ex, ey = _box(source)
    tx, ty, ux, uy = _box(target)
    occupied = np.flatnonzero(source.any(axis=1))
    result = np.zeros((*target.shape, 3), dtype=np.uint8)
    for y in range(ty, uy):
        xs = np.flatnonzero(target[y])
        if not len(xs):
            continue
        row = sy + (y-ty + .5) * (ey-sy)/(uy-ty) - .5
        ry = occupied[np.abs(occupied - row).argmin()]
        src_x = np.flatnonzero(source[ry])
        # Ignore the antialiased background matte in the outer few reference pixels.
        inset = min(3, (len(src_x)-1)//5)
        left, right = src_x[inset], src_x[-inset-1]
        # Preserve the shape and placement of central markings. Confine the outline
        # correction to the outer fifth of the scanline, where matte would otherwise bleed in.
        pos = sx + (xs-tx+.5) * (ex-sx)/(ux-tx) - .5
        edge = max(1., .20 * (xs[-1]-xs[0]))
        wl = np.maximum(0, 1-(xs-xs[0])/edge)**2
        wr = np.maximum(0, 1-(xs[-1]-xs)/edge)**2
        pos = (pos + wl*(left-pos[0]) + wr*(right-pos[-1])).clip(left, right)
        for channel in range(3):
            result[y, xs, channel] = np.interp(pos, src_x, rgb[ry, src_x, channel])
    return result


def build_guidance(image, mask, reference, view, requested_mode):
    subject, clean_background = _subject(reference)
    rgb = np.asarray(reference.convert("RGB"))
    if not subject.any():
        subject = np.ones(rgb.shape[:2], dtype=bool)
    if "A" in image.getbands():
        target = np.asarray(image.getchannel("A")) >= 128
    else:
        target, _ = _subject(image)
    target = target | (np.asarray(mask.convert("L")) >= 128)
    iou, aspect = _alignment(subject, target)
    # The poles are particularly prone to mislabeled three-quarter concepts.
    pole = view in ("top", "bottom")
    matched = (requested_mode == "view" and clean_background and iou >= (.87 if pole else .78)
               and aspect >= (.91 if pole else .80))
    diffuse = _diffuse(rgb, subject)
    if matched:
        colors = _registered_color(diffuse, subject, target)
        mode = "registered_view"
    else:
        patch = _sample(diffuse, subject)
        # The worker generates fine variation; do not transfer a picture of the entire object.
        base = np.median(patch.reshape(-1, 3), axis=0).astype(np.uint8)
        colors = np.empty((*target.shape, 3), dtype=np.uint8)
        colors[:] = base
        mode = "material_sample"
    colors[~target] = (199, 199, 199)
    layout = Image.fromarray(colors)
    condition = layout if matched else Image.fromarray(patch).resize((160, 160), Image.Resampling.BICUBIC)
    return MaterialGuidance(layout, condition, mode, iou, aspect)


def combine_detail(generated, layout):
    """Keep paint registered to the mesh and take local surface variation from FLUX."""
    base = np.asarray(layout, dtype=np.float32)
    gen = np.asarray(generated.convert("RGB"), dtype=np.float32)
    low = np.asarray(generated.convert("RGB").filter(ImageFilter.GaussianBlur(radius=3)), dtype=np.float32)
    luma = np.array([.2126, .7152, .0722], dtype=np.float32)
    fine = ((gen - low) @ luma) / (20 + low @ luma)
    near = np.exp(-np.linalg.norm(gen - base, axis=2)**2 / (2 * 42**2))
    color = base * (1 + fine.clip(-.18, .18)[:, :, None]) + .18 * near[:, :, None] * (low-base)
    return Image.fromarray(color.clip(0, 255).astype(np.uint8))


def color_polar_guide(guide, artwork):
    """Keep the exact pole camera and recover a material palette from the concept.

    The depth-only mesh guide can estimate a shape for an unseen cap but it cannot
    observe its paint. Use the main surface sample there, retaining minor trim only
    where the guide and the artwork both give evidence of the same distinct pigment.
    """
    src = artwork.convert("RGBA" if "A" in artwork.getbands() else "RGB")
    src.thumbnail((512, 512), Image.Resampling.LANCZOS)
    fg, _ = _subject(src)
    if not fg.any():
        fg = np.ones((src.height, src.width), dtype=bool)
    diffuse = _diffuse(np.asarray(src.convert("RGB")), fg)
    main = np.median(_sample(diffuse, fg).reshape(-1, 3), axis=0)
    original_hsv = np.asarray(src.convert("HSV"), dtype=np.float32)
    colored = fg & (original_hsv[:, :, 1] > 65) & (original_hsv[:, :, 2] > 32)
    if colored.sum() > .4 * fg.sum():
        histogram = np.bincount((original_hsv[:, :, 0][colored]//8).astype(int), minlength=32)
        hue = np.argmax(histogram + np.roll(histogram, 1) + np.roll(histogram, -1)) * 8 + 4
        family = colored & (abs((original_hsv[:, :, 0]-hue+128) % 256-128) < 17)
        if family.sum() > .4*fg.sum():
            rich = family & (original_hsv[:, :, 1] >= np.percentile(original_hsv[:, :, 1][family], 53))
            main = np.percentile(np.asarray(src.convert("RGB"))[rich], 60, axis=0)
    alpha = guide.getchannel("A")
    on = np.asarray(alpha) >= 128
    rgb = guide.convert("RGB")
    # Normalize convolution at the silhouette: background must never enter its color.
    blur = ImageFilter.GaussianBlur(radius=max(2, guide.width/140))
    luma = np.asarray(rgb.convert("L"), dtype=np.float32)
    num = np.asarray(Image.fromarray((luma*on).astype(np.uint8)).filter(blur), dtype=np.float32)
    den = np.asarray(Image.fromarray(on.astype(np.uint8)*255).filter(blur), dtype=np.float32) / 255.
    light = num / np.maximum(den, .01)
    lo, mid, hi = np.percentile(light[on], (10, 52, 94))
    relief = ((light-mid) / max(30., hi-lo)).clip(-1, 1)
    palette = np.broadcast_to(main, (*on.shape, 3)).copy()
    hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32)
    art_hsv = np.asarray(Image.fromarray(diffuse).convert("HSV"), dtype=np.float32)
    base_hsv = np.asarray(Image.new("RGB", (1, 1), tuple(main.astype(int))).convert("HSV"))[0, 0]
    accents = fg & (art_hsv[:, :, 1] > 65) & (art_hsv[:, :, 2] > 55)
    accents &= abs((art_hsv[:, :, 0]-float(base_hsv[0])+128) % 256-128) > 30
    if accents.sum() > max(16, .008 * fg.sum()):
        hist = np.bincount((art_hsv[:, :, 0][accents]//8).astype(int), minlength=32)
        hue = np.argmax(hist + np.roll(hist, 1) + np.roll(hist, -1)) * 8 + 4
        group = accents & (abs((art_hsv[:, :, 0]-hue+128) % 256-128) < 14)
        trim = on & (abs((hsv[:, :, 0]-hue+128) % 256-128) < 17) & (hsv[:, :, 1] > 42)
        if group.any() and .008*on.sum() < trim.sum() < .18*on.sum():
            # A broad coherent strip is useful evidence. Individual colored facets are not.
            weight = np.asarray(Image.fromarray(trim.astype(np.uint8)*255).filter(
                ImageFilter.GaussianBlur(radius=max(2, guide.width/140))), dtype=np.float32)/255
            weight = np.clip((weight-.35)/.48, 0, 1)[:, :, None]
            palette += weight * (np.median(diffuse[group], axis=0)-palette)
    colors = palette * (1 + .26*relief[:, :, None]) + 13*np.maximum(0, relief[:, :, None])**2
    image = Image.fromarray(colors.clip(0, 255).astype(np.uint8)).convert("RGBA")
    image.putalpha(alpha)
    return image
