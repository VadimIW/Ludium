"""CPU regressions for camera-role labels and the raw CRM bottom rotation."""

import numpy as np
from PIL import Image, ImageDraw

from app.object_views import object_views


SIZE = 160
BACKGROUND = (232, 232, 232, 0)
BODY = (140, 140, 140)
MARKERS = {
    "front": ((0.22, 0.20, 0.50), (0.18, 0.18, 0.12), (160, 140, 140)),
    "back": ((-0.22, 0.20, -0.50), (0.18, 0.18, 0.12), (140, 140, 160)),
    "left": ((-0.50, 0.10, 0.22), (0.12, 0.18, 0.18), (140, 160, 140)),
    "right": ((0.50, 0.10, -0.22), (0.12, 0.18, 0.18), (160, 160, 140)),
    "top": ((-0.22, 0.60, 0.22), (0.18, 0.12, 0.18), (160, 140, 160)),
    "bottom": ((0.22, -0.60, 0.22), (0.18, 0.12, 0.18), (140, 160, 160)),
}

# Hand-written expectations in right-handed glTF coordinates. Directions are
# independent of object_views.CAMERAS and its projection helpers.
RAW_CRM_CAMERA_AXES = {
    "front": ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
    "back": ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    "left": ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "right": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "top": ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
    # CRM's raw underside is rotated 180 degrees in-plane relative to the
    # canonical output basis. object_views must correct it once on input.
    "bottom": ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
}
CANONICAL_OUTPUT_AXES = {
    **RAW_CRM_CAMERA_AXES,
    "bottom": ((0, -1, 0), (-1, 0, 0), (0, 0, -1)),
}


def no_background_removal(image):
    return image.convert("RGBA")


def component_corners(center, size):
    return [
        np.asarray(center, dtype=np.float64)
        + np.asarray(
            (sx * size[0] / 2, sy * size[1] / 2, sz * size[2] / 2),
            dtype=np.float64,
        )
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ]


def render_role(role):
    toward, right, up = (np.asarray(axis, dtype=np.float64) for axis in RAW_CRM_CAMERA_AXES[role])
    center = (SIZE - 1) / 2
    shared_max_extent = 1.24
    pixels_per_unit = SIZE * 0.65 / shared_max_extent
    canvas = Image.new("RGBA", (SIZE, SIZE), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    components = [
        ((0.0, 0.0, 0.0), (0.90, 1.10, 0.90), BODY),
        *[(position, extent, color) for position, extent, color in MARKERS.values()],
    ]
    for position, extent, color in sorted(
        components,
        key=lambda item: float(np.dot(np.asarray(item[0]), toward)),
    ):
        corners = component_corners(position, extent)
        horizontal = [float(np.dot(point, right)) for point in corners]
        vertical = [float(np.dot(point, up)) for point in corners]
        left = max(0, int(np.floor(center + min(horizontal) * pixels_per_unit)))
        right_edge = min(SIZE - 1, int(np.ceil(center + max(horizontal) * pixels_per_unit)))
        top = max(0, int(np.floor(center - max(vertical) * pixels_per_unit)))
        bottom = min(SIZE - 1, int(np.ceil(center - min(vertical) * pixels_per_unit)))
        draw.rectangle((left, top, right_edge, bottom), fill=(*color, 255))
    return canvas, pixels_per_unit


def expected_marker_pixel(role, pixels_per_unit):
    position = np.asarray(MARKERS[role][0], dtype=np.float64)
    toward, right, up = (np.asarray(axis, dtype=np.float64) for axis in CANONICAL_OUTPUT_AXES[role])
    # The ratio uses a shared model AABB. Its symmetric bounds are X ±0.54,
    # Y ±0.66 and Z ±0.54, with one max extent of 1.32.
    center_of_aabb = np.zeros(3)
    max_extent = 1.32
    normalized = (position - center_of_aabb) / max_extent
    render_scale = SIZE * 0.76
    image_center = (SIZE - 1) / 2
    return np.asarray(
        (
            image_center + np.dot(normalized, right) * render_scale,
            image_center - np.dot(normalized, up) * render_scale,
        )
    )


def color_centroid(image, color):
    pixels = np.asarray(image).astype(np.int16)
    distance = np.max(np.abs(pixels[:, :, :3] - np.asarray(color, dtype=np.int16)), axis=2)
    selected = (distance <= 8) & (pixels[:, :, 3] >= 128)
    y, x = np.nonzero(selected)
    assert len(x) >= 8, f"Expected the {color} orientation marker to survive rendering"
    return np.asarray((x.mean(), y.mean()), dtype=np.float64)


def mask_iou(left, right):
    union = np.count_nonzero(left | right)
    return np.count_nonzero(left & right) / union if union else 1.0


def test_object_views_preserves_all_six_camera_roles_and_crm_bottom_basis():
    images = {}
    source_masks = {}
    input_pixels_per_unit = None
    for role in RAW_CRM_CAMERA_AXES:
        image, scale = render_role(role)
        images[role] = image
        source_masks[role] = np.asarray(image.getchannel("A")) >= 128
        input_pixels_per_unit = scale

    frames, metadata = object_views(
        images,
        images["front"],
        no_background_removal,
        size=SIZE,
        source_pose="straight_on",
    )

    assert metadata["source_pose"] == "straight_on"
    assert metadata["concept_pose_degrees"] == [0, 0, 0]
    assert set(frames) == set(RAW_CRM_CAMERA_AXES)

    output_masks = {role: np.asarray(frame.getchannel("A")) >= 128 for role, frame in frames.items()}

    # Independent PIL box projections encode the six expected view roles. This
    # catches label swaps even if the returned masks remain individually valid.
    for role, expected in source_masks.items():
        assert mask_iou(output_masks[role], expected) > 0.74, role

    # Opposite orthographic pairs share their vertical basis and mirror
    # horizontally. For top/bottom, the CRM raw bottom correction must restore
    # this same convention after the 180-degree input rotation.
    for first, second in (
        ("front", "back"),
        ("left", "right"),
        ("top", "bottom"),
    ):
        assert np.array_equal(output_masks[first], np.fliplr(output_masks[second])), (first, second)

    center = (SIZE - 1) / 2
    marker_centers = {}
    marker_errors = {}
    for role, (_, _, color) in MARKERS.items():
        observed = color_centroid(frames[role], color)
        expected = expected_marker_pixel(role, input_pixels_per_unit)
        if abs(observed[0] - center) <= 3 and abs(observed[1] - center) <= 3:
            marker_errors[role] = {
                "reason": "marker collapsed to the image center",
                "observed": observed.tolist(),
            }
        # The silhouette-to-volume step is voxelized at 100 cells. Allow up
        # to 10% of the frame for the marker centroid after that reconstruction.
        if np.linalg.norm(observed - expected) >= SIZE * 0.10:
            marker_errors[role] = {
                "observed_pixel": observed.tolist(),
                "expected_pixel": expected.tolist(),
                "error_pixels": float(np.linalg.norm(observed - expected)),
            }
        marker_centers[role] = observed
    assert not marker_errors, marker_errors

    # Distinct top/bottom landmarks occupy the same image-space location after
    # restoring CRM's raw bottom rotation, which proves they share vertical up.
    assert np.linalg.norm(marker_centers["top"] - marker_centers["bottom"]) < 10
    assert marker_centers["top"][0] < center and marker_centers["bottom"][0] < center
    assert marker_centers["top"][1] > center and marker_centers["bottom"][1] > center


if __name__ == "__main__":
    test_object_views_preserves_all_six_camera_roles_and_crm_bottom_basis()
