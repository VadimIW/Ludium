"""Paint a static GLB with the configured Ludium FLUX image worker."""

import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import clean_scene, export_model, load_model
from optimize import mesh_objects, require_static, select
from paint_projection import SurfaceAtlas


ATLAS_NAME = "ludium-flux-base-color"


def previous_atlas(objects):
    """Reuse the UV set actually referenced by a previous Ludium paint operation."""
    names = set()
    for obj in objects:
        if not obj.material_slots:
            return None
        for slot in obj.material_slots:
            tree = getattr(slot.material, "node_tree", None)
            if not tree:
                return None
            shader = next((node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
            link = shader.inputs["Base Color"].links if shader else ()
            texture = link[0].from_node if link else None
            if not texture or texture.type != "TEX_IMAGE" or not texture.image:
                return None
            if not texture.image.name.startswith(ATLAS_NAME):
                return None
            coords = texture.inputs["Vector"].links
            if coords and coords[0].from_node.type == "UVMAP":
                name = coords[0].from_node.uv_map
            else:
                name = next((uv.name for uv in obj.data.uv_layers if uv.active_render), None)
            if not name or obj.data.uv_layers.get(name) is None:
                return None
            names.add(name)
    return names.pop() if len(names) == 1 else None


def unwrap(objects, resolution):
    # Keep other UV layers and object transforms. Pack distinct mesh instances together.
    existing = previous_atlas(objects)
    if existing:
        return existing
    name = "Ludium Base Color"
    while any(obj.data.uv_layers.get(name) for obj in objects):
        name += " UV"
    for obj in objects:
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        render_uv = next((uv.name for uv in obj.data.uv_layers if uv.active_render), None)
        layer = obj.data.uv_layers.new(name=name, do_init=False)
        if layer is None:
            raise ValueError(f"No free UV layer for painting {obj.name}")
        obj.data.uv_layers.active = layer
        if render_uv:
            obj.data.uv_layers[render_uv].active_render = True
    select(objects, objects[0])
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        status = bpy.ops.uv.smart_project(island_margin=2 / resolution)
        if "FINISHED" not in status:
            raise RuntimeError("Could not unwrap the model")
        if "FINISHED" not in bpy.ops.uv.pack_islands(margin=3 / resolution):
            raise RuntimeError("Could not pack the model's UV islands")
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    return name


def save_png(path, rgb, alpha=None):
    height, width = rgb.shape[:2]
    image = bpy.data.images.new(path.stem, width, height, alpha=alpha is not None)
    try:
        pixels = np.ones((height, width, 4), dtype=np.float32)
        pixels[:, :, :3] = rgb
        if alpha is not None:
            pixels[:, :, 3] = alpha
        image.pixels.foreach_set(pixels.ravel())
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)


def load_png(path, size):
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        if tuple(image.size) != (size, size):
            raise ValueError(f"Image worker returned {tuple(image.size)} for a {size}px view")
        pixels = np.empty((size, size, 4), dtype=np.float32)
        image.pixels.foreach_get(pixels.ravel())
        return pixels[:, :, :3].copy()
    finally:
        bpy.data.images.remove(image)


def attach_base_color(objects, uv_name, path):
    image = bpy.data.images.load(str(path), check_existing=False)
    image.name = ATLAS_NAME
    image.pack()
    materials = set()
    for obj in objects:
        if not obj.data.materials:
            obj.data.materials.append(bpy.data.materials.new("Painted surface"))
        for slot in obj.material_slots:
            if slot.material is None:
                slot.material = bpy.data.materials.new("Painted surface")
            materials.add(slot.material)
    for material in materials:
        material.use_nodes = True
        tree = material.node_tree
        output = next((node for node in tree.nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output), None)
        if output is None or not output.inputs["Surface"].links:
            raise ValueError(f"Missing surface shader on {material.name}")
        shader = output.inputs["Surface"].links[0].from_node
        if shader.type != "BSDF_PRINCIPLED":
            raise ValueError(f"FLUX texturing requires a Principled surface on {material.name}")
        uv = tree.nodes.new("ShaderNodeUVMap")
        uv.uv_map = uv_name
        texture = tree.nodes.new("ShaderNodeTexImage")
        texture.image = image
        tree.links.new(uv.outputs["UV"], texture.inputs["Vector"])
        tree.links.new(texture.outputs["Color"], shader.inputs["Base Color"])


def edit_view(folder, name, guide, mask, visible_pixels):
    silhouette = np.zeros(mask.shape, dtype=bool)
    silhouette[visible_pixels] = True
    save_png(folder / "view.png", guide, silhouette)
    save_png(folder / "mask.png", mask[:, :, None])
    print(f"LUDIUM_PAINT_VIEW {name}", flush=True)
    if sys.stdin.readline().strip() != "ready":
        raise RuntimeError(f"The FLUX session ended while painting the {name} view")
    return load_png(folder / "result.png", guide.shape[0])


def paint(args):
    if args.input.resolve() == args.output.resolve() or args.output.exists():
        raise ValueError("Select a new output file for the textured GLB")
    if args.input.suffix.lower() != ".glb" or args.output.suffix.lower() != ".glb":
        raise ValueError("Texturing requires a GLB input and output")
    clean_scene()
    load_model(str(args.input.resolve()))
    objects = mesh_objects()
    require_static(objects)
    if any(obj.animation_data for obj in bpy.context.scene.objects):
        raise ValueError("FLUX texturing supports static assets only")
    uv_name = unwrap(objects, args.size)
    atlas = SurfaceAtlas(objects, uv_name, args.size, 512)
    coverage = atlas.paint(lambda name, guide, mask, i: edit_view(args.work, name, guide, mask, atlas.views[i][1]))
    path = args.work / (ATLAS_NAME + ".png")
    save_png(path, atlas.color)
    attach_base_color(objects, uv_name, path)
    export_model(str(args.output.resolve()))
    if not args.output.is_file() or not args.output.stat().st_size:
        raise RuntimeError("Blender did not write the textured GLB")
    return {"success": True, "changed": True, "resolution": args.size,
            "maps": ["base_color"], "visible_uv_fraction": coverage}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=(512, 1024), required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    try:
        report = paint(args)
    except Exception as exc:
        report = {"success": False, "error": str(exc)}
    print("LUDIUM_PAINT_RESULT " + json.dumps(report), flush=True)
    sys.exit(0 if report["success"] else 1)
