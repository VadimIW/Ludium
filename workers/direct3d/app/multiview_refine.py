"""Experimental multi-condition refinement for the pinned 512 Direct3D-V3 checkpoint.

Each camera sees the same evolving field, expressed in that camera's frame.
The model, scheduler, CFG schedule, sparse surface extractor and simplifier are
the installed Direct3D-V3 implementations. No model or image weights are trained.
"""
import numpy as np
from scipy import ndimage

from .multiview import VIEWS
from .view_guides import CAMERAS


def axes_for(role, quarter_turns=0):
    toward, up = CAMERAS[role]
    axes = np.asarray([np.cross(up, toward), up, toward], dtype=np.int64)
    turn = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    return axes @ np.linalg.matrix_power(turn, quarter_turns % 4)


def turn_indices(points, axes, side):
    """Discrete cube rotation for both the patch grid and the patch interiors."""
    axes = np.asarray(axes)
    if axes.shape != (3, 3) or not np.array_equal(axes @ axes.T, np.eye(3)) or np.linalg.det(axes) < 0:
        raise ValueError("Camera axes must be a right-handed signed permutation")
    values = np.asarray(points) @ axes.T
    return values + np.where(np.min(axes, axis=1) < 0, side - 1, 0)


def voxel_order(role, side, quarter_turns=0):
    points = np.indices((side,) * 3).reshape(3, -1).T
    moved = turn_indices(points, axes_for(role, quarter_turns), side)
    local = np.ravel_multi_index(moved.T, (side,) * 3)
    return np.argsort(local), local


def _surface_normals(mesh, cells, side):
    # Splat area vectors onto the patch grid and smooth across shared edges.
    # Matching the measured grid span also handles scaling by max_tokens.
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces)
    if not len(f) or not np.isfinite(v).all() or np.ptp(v, axis=0).max() <= 0:
        raise ValueError("Invalid coarse surface")
    extent = (np.ptp(cells, axis=0).max() + 1) / np.ptp(v, axis=0).max()
    centered = (v - (v.min(axis=0) + v.max(axis=0)) / 2) * extent + side / 2
    field = np.zeros((side, side, side, 3), dtype=np.float32)
    for start in range(0, len(f), 65536):
        triangles = centered[f[start:start + 65536]]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        indices = np.floor(triangles.mean(axis=1)).astype(int).clip(0, side - 1)
        np.add.at(field, tuple(indices.T), normals)
    field = ndimage.gaussian_filter(field, sigma=(.85, .85, .85, 0), mode="constant")
    normals = field[tuple(cells.T)]
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)


def facing_weights(mesh, cells, side, roles, anchor_share, quarter_turns=0):
    """Downweight hidden patches and anchor ambiguous regions to the front."""
    if not roles or roles[0] != "front" or len(set(roles)) != len(roles) or not set(roles) <= set(VIEWS):
        raise ValueError("Expected distinct canonical views starting with front")
    if not 0 <= anchor_share <= 1:
        raise ValueError("Invalid front share")
    normals = _surface_normals(mesh, cells, side)
    columns = []
    for role in roles:
        axes = axes_for(role, quarter_turns)
        local = turn_indices(cells, axes, side)
        pixels = local[:, 0] * side + local[:, 1]
        depth = np.full(side * side, -1, dtype=int)
        np.maximum.at(depth, pixels, local[:, 2])
        hidden_by = np.maximum(0, depth[pixels] - local[:, 2] - 1)
        visible = 1 / (1 + hidden_by.astype(float) ** 2)
        columns.append(visible * np.maximum(0, normals @ axes[2]) ** 2)
    scores = np.stack(columns, axis=1)
    # A patch poorly seen by all cameras should not amplify a tiny residual.
    confidence = scores.sum(axis=1, keepdims=True)
    scores *= (1 - anchor_share) / np.maximum(confidence, .15)
    scores[:, 0] += 1 - scores.sum(axis=1)
    return scores.astype(np.float32)


def _mask_tile(mask):
    from PIL import Image

    y, x = np.where(mask)
    if not len(x):
        raise ValueError("Empty camera projection")
    crop = mask[y.min():y.max()+1, x.min():x.max()+1]
    h, w = crop.shape
    ratio = 124 / max(h, w)
    h, w = max(1, round(h * ratio)), max(1, round(w * ratio))
    out = np.zeros((128, 128), dtype=bool)
    i, j = (128 - h) // 2, (128 - w) // 2
    out[i:i+h, j:j+w] = np.asarray(Image.fromarray(crop).resize((w, h), Image.Resampling.NEAREST))
    return out


def register_sides(mesh, frames):
    """Find one rigid upright alignment, without pulling the shape to fit a bad view."""
    from .view_guides import _rasterize

    v = np.asarray(mesh.vertices, dtype=np.float32)
    v = v - (v.min(axis=0) + v.max(axis=0)) / 2
    v /= max(np.linalg.norm(v, axis=1))
    f = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    targets = {role: _mask_tile(np.asarray(frames[role].getchannel("A")) >= 128) for role in VIEWS}
    projections = {}
    for role in VIEWS:
        p = np.ascontiguousarray(v @ axes_for(role).T, dtype=np.float32)
        p[:, :2] = p[:, :2] * [114, -114] + 127.5
        projections[role] = _rasterize(p, f, 256)[1] >= 0
    ring = ("front", "right", "back", "left")
    fits = []
    for turn in range(4):
        masks = {r: projections[ring[(i + turn) % 4]] for i, r in enumerate(ring)}
        masks["top"] = np.rot90(projections["top"], -turn)
        masks["bottom"] = np.rot90(projections["bottom"], turn)
        fits.append({})
        for r, mask in masks.items():
            trial = _mask_tile(mask)
            fits[-1][r] = float((trial & targets[r]).sum() / (trial | targets[r]).sum())
    # Break near-ties in favor of the original orientation of the source model.
    means = [np.mean(list(item.values())) for item in fits]
    best = int(np.argmax(means))
    if means[best] - means[0] < .025:
        best = 0
    return best, fits[best]


class _ViewDenoiser:
    """Use one noise trajectory and one unconditional prediction per step."""

    def __init__(self, model, contexts, coords, mesh, resolution, patch_size, anchor_share,
                 *, concept=None, quarter_turns=0, agreement=None):
        import torch

        self.out_channels = model.out_channels
        if self.out_channels != 1 or resolution % patch_size:
            raise ValueError("Expected a scalar field of complete patches")
        self.model = model
        self.front = contexts["front"] if concept is None else concept
        self.calls = {r: 0 for r in contexts}
        self.unconditional_calls = 0
        grid = resolution // patch_size
        cells = coords[:, 1:].detach().cpu().numpy().astype(np.int64)
        roles = tuple(contexts)
        w = facing_weights(mesh, cells, grid, roles, anchor_share if concept is None else 0, quarter_turns)
        self.views = []
        if concept is not None:
            if not 0 <= anchor_share <= 1 or agreement is None:
                raise ValueError("Concept refinement needs camera reliability and a valid anchor share")
            reliability = np.clip((np.asarray([agreement[k] for k in roles]) - .50) / .40, .05, 1)
            w *= (1 - anchor_share) * reliability
            primary = 1 - w.sum(axis=1, keepdims=True)
            self.views.append(("concept", coords, None, None, concept, torch.as_tensor(primary, device=coords.device)))
            self.calls["concept"] = 0
        self.mean_weight = {r: float(w[:, i].mean()) for i, r in enumerate(roles)}
        if concept is not None:
            self.mean_weight["concept"] = float(primary.mean())
        for i, role in enumerate(roles):
            coordinates = coords
            order = inverse = None
            axes = axes_for(role, quarter_turns)
            if not np.array_equal(axes, np.eye(3)):
                coordinates = coords.clone()
                turned = turn_indices(cells, axes, grid)
                coordinates[:, 1:] = torch.as_tensor(turned, device=coords.device, dtype=coords.dtype)
                order, inverse = (torch.as_tensor(a, device=coords.device)
                                  for a in voxel_order(role, patch_size, quarter_turns))
            weight = torch.as_tensor(w[:, i:i+1], device=coords.device)
            self.views.append((role, coordinates, order, inverse, contexts[role], weight))

    def __call__(self, field, coords, layout, timestep, context):
        # sample_x0 passes the same anchor tensor and a distinct all-zero tensor.
        if context is not self.front:
            if self.unconditional_calls == 0 and bool(context.count_nonzero()):
                raise ValueError("Unexpected scheduler conditioning contract")
            self.unconditional_calls += 1
            return self.model(field, coords, layout, timestep, context)
        result = field.new_zeros(field.shape)
        for role, local_coords, order, inverse, cond, weight in self.views:
            local = field if order is None else field.index_select(1, order)
            prediction = self.model(local, local_coords, layout, timestep, cond)
            aligned = prediction if inverse is None else prediction.index_select(1, inverse)
            result.addcmul_(aligned.float(), weight)
            self.calls[role] += 1
        return result


def refine_views(pipeline, mesh, frames, seed, settings, *, anchor_share=.25, on_step=None, concept=None):
    """Refine a registered mesh using all six Ludium RGBA camera views."""
    import torch
    from direct3d.schedulers import sample_x0
    from direct3d.utils.image import prepare_image
    from direct3d.utils.mesh import export_mesh
    from direct3d.utils.sparse_mc import sparse_mc_infer
    from direct3d.utils.voxelization import mesh_patches

    if set(frames) != set(VIEWS):
        raise ValueError("Expected all six registered views")
    resolution = 512
    config, model = pipeline._denoisers[resolution]
    patch = config["denoiser"]["patch_size"]
    device = pipeline.device
    turn, agreement = (0, None) if concept is None else register_sides(mesh, frames)
    sampling = dict(config["sampling"], steps=settings["num_steps"], guidance_scale=settings["guidance_scale"])
    with torch.inference_mode(), torch.cuda.device(device):
        xyz = torch.tensor(mesh.vertices, device=device, dtype=torch.float32)
        indices = torch.tensor(mesh.faces, device=device, dtype=torch.int32)
        coords = mesh_patches(xyz, indices, resolution, patch, settings["max_tokens"]).int()
        contexts = {}
        pipeline._encoder.to(device)
        try:
            with torch.autocast("cuda", dtype=pipeline.dtype):
                for role in VIEWS:
                    contexts[role] = pipeline._encoder(prepare_image(frames[role]), config["image_size"])
                primary = None if concept is None else pipeline._encoder(prepare_image(concept), config["image_size"])
        finally:
            pipeline._encoder.cpu()
        wrapper = _ViewDenoiser(model, contexts, coords, mesh, resolution, patch, anchor_share,
                                concept=primary, quarter_turns=turn, agreement=agreement)
        with torch.autocast("cuda", dtype=pipeline.dtype):
            sdf = sample_x0(wrapper, coords, wrapper.front, torch.Generator(device=device).manual_seed(seed),
                            patch_size=patch, resolution=resolution, on_sampling_step=on_step, **sampling)
        if any(n != sampling["steps"] for n in wrapper.calls.values()):
            raise RuntimeError("A requested view did not participate in every sampling step")
        vertices, faces = sparse_mc_infer(sdf.float(), coords[:, 1:], resolution, patch,
                                          mc_threshold=config["mc_threshold"])
        info = dict(calls=wrapper.calls, mean_weight=wrapper.mean_weight, patches=len(coords),
                    shared_unconditional_calls=wrapper.unconditional_calls, anchor_share=anchor_share,
                    quarter_turns=turn, camera_agreement=agreement)
        return export_mesh(vertices, faces, settings["target_faces"]), info
