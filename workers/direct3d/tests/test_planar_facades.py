"""CPU regressions for the narrowly scoped planar-facade geometry helpers."""

import numpy as np
from PIL import Image, ImageDraw
from unittest import TestCase

from app.planar_facades import (
    UnsupportedStructure,
    _level_horizontal_edges,
    inspect_facades,
)


def open_arch_concept(size=256):
    """An actual open arch silhouette, with a bright roof and dark wall color."""
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    # Outer arch: vertical legs and a rounded crown.
    draw.rectangle((38, 98, 218, 228), fill=(188, 54, 46, 255))
    draw.pieslice((38, 18, 218, 198), start=180, end=360, fill=(188, 54, 46, 255))
    # Preserve a real through-opening; do not close it with a base rectangle.
    draw.rectangle((93, 102, 163, 228), fill=(0, 0, 0, 0))
    draw.pieslice((93, 56, 163, 126), start=180, end=360, fill=(0, 0, 0, 0))
    # Contrasting crown provides a roof-like region but cannot make the feet
    # into the two receding footprint edges required by a gabled building.
    draw.pieslice((34, 14, 222, 202), start=180, end=360, fill=(70, 116, 188, 255))
    draw.rectangle((38, 98, 218, 109), fill=(70, 116, 188, 255))
    # Cut the opening a second time after painting the crown.
    draw.rectangle((93, 102, 163, 228), fill=(0, 0, 0, 0))
    draw.pieslice((93, 56, 163, 126), start=180, end=360, fill=(0, 0, 0, 0))
    return image


def sheared_parallel_stripes(height=240, width=320, shear=0.11):
    """Draw independent horizontal bands with a known projective-like tilt."""
    luminance = np.full((height, width), 18.0)
    x = np.arange(width)
    x_norm = x / (width - 1) - 0.5
    y = np.arange(height)[:, None]
    baselines = np.array([30, 50, 70, 90, 110, 130, 150, 170, 190])
    for baseline in baselines:
        # A horizontal source edge appears with slope proportional to its
        # distance from the bottom row; _level_horizontal_edges should undo it.
        slope = -shear * (baseline - (height - 1)) / (width - 1)
        centers = baseline + slope * (x_norm * (width - 1))
        profile = 18 + 224 * np.exp(-0.5 * ((y - centers[None, :]) / 1.6) ** 2)
        luminance = np.maximum(luminance, profile)

    pixels = np.repeat(luminance[:, :, None], 3, axis=2).astype(np.uint8)

    # Vertical fixtures are deliberately a different hue from all horizontal
    # bands. The tested mapping must change y sampling only and keep their x.
    pixels[42:194, 62:67] = (255, 24, 24)
    pixels[42:194, 244:249] = (255, 24, 24)
    return Image.fromarray(pixels), baselines


def measure_white_edge_rows(image, expected_paths, *, radius):
    rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    # Ignore red vertical bars and use the explicit white band color.
    white = (rgb[:, :, 0] > 190) & (rgb[:, :, 1] > 190) & (rgb[:, :, 2] > 190)
    x_values = np.arange(24, image.width - 24)
    slopes = []
    for expected_path in expected_paths:
        rows = []
        for x, expected_y in zip(x_values, expected_path):
            lo = max(0, int(np.floor(expected_y)) - radius)
            hi = min(image.height, int(np.ceil(expected_y)) + radius + 1)
            candidates = np.flatnonzero(white[lo:hi, x]) + lo
            if candidates.size:
                rows.append((x, float(candidates.mean())))
        assert len(rows) > 0.8 * len(x_values)
        coordinates = np.asarray(rows)
        slopes.append(float(np.polyfit(coordinates[:, 0], coordinates[:, 1], 1)[0]))
    return np.asarray(slopes)


def test_open_arch_is_rejected_instead_of_inferred_as_a_gabled_facade():
    concept = open_arch_concept()
    alpha_before = np.asarray(concept)[:, :, 3].copy()
    assert alpha_before[170, 128] == 0  # its pass-through stays open
    assert alpha_before[225, 58] == 255 and alpha_before[225, 196] == 255

    with TestCase().assertRaisesRegex(UnsupportedStructure, "two receding straight edges"):
        inspect_facades(concept, visible_side="left")

    # The input mask is not modified or silently filled by the rejected path.
    assert np.array_equal(np.asarray(concept)[:, :, 3], alpha_before)
    assert np.asarray(concept)[170, 128, 3] == 0


def test_multiple_tilted_horizontal_edges_level_without_moving_verticals():
    source, baselines = sheared_parallel_stripes(shear=0.11)
    corrected_pixels, estimate = _level_horizontal_edges(np.asarray(source))
    corrected = Image.fromarray(np.clip(corrected_pixels, 0, 255).astype(np.uint8))

    assert -0.13 < estimate < -0.09
    x_values = np.arange(24, source.width - 24)
    x_centered = x_values - (source.width - 1) / 2
    raw_paths = np.asarray(
        [
            baseline - 0.11 * (baseline - (source.height - 1)) * x_centered / (source.width - 1)
            for baseline in baselines
        ]
    )
    leveled_paths = np.repeat(baselines[:, None], len(x_values), axis=1)
    source_slopes = measure_white_edge_rows(source, raw_paths, radius=3)
    corrected_slopes = measure_white_edge_rows(corrected, leveled_paths, radius=3)
    assert np.median(np.abs(source_slopes)) > 0.04
    assert np.max(np.abs(corrected_slopes)) < 0.012
    assert np.median(np.abs(corrected_slopes)) < 0.15 * np.median(np.abs(source_slopes))

    def red_column_extent(image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
        red = (rgb[:, :, 0] > rgb[:, :, 1] + 80) & (rgb[:, :, 0] > rgb[:, :, 2] + 80)
        columns = np.flatnonzero(red.sum(axis=0) > 80)
        return int(columns.min()), int(columns.max())

    assert red_column_extent(source) == (62, 248)
    assert red_column_extent(corrected) == (62, 248)
