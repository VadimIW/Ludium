#!/usr/bin/env python3
"""Rebuild static meshes, bake high-to-low PBR maps, downscale textures, or scale a model to
real-world size, writing the result to a new GLB."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import clean_scene, export_model, load_model


def mesh_objects():
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.data.polygons]


def require_static(objects):
    if not objects:
        raise ValueError("The model contains no mesh faces")
    if any(obj.data.shape_keys or obj.find_armature() for obj in objects):
        raise ValueError("Retopology and baking support static meshes only")


def select(objects, active):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = active


def bake_world_transforms(objects):
    """Move each object's world transform into its mesh data, leaving identity transforms."""
    bpy.context.view_layer.update()
    transforms = [obj.matrix_world.copy() for obj in objects]
    for obj, transform in zip(objects, transforms):
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        obj.parent = None
        obj.matrix_world = Matrix.Identity(4)
        obj.data.transform(transform)
        if transform.to_3x3().determinant() < 0:
            obj.data.flip_normals()


def combined_mesh(objects):
    # Keep both versions in the same world coordinates, including the model origin.
    bake_world_transforms(objects)
    active = objects[0]
    select(objects, active)
    if len(objects) > 1:
        bpy.ops.object.join()
    return active


def bounds_center(objects):
    corners = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    return Vector((
        (min(corner.x for corner in corners) + max(corner.x for corner in corners)) / 2,
        (min(corner.y for corner in corners) + max(corner.y for corner in corners)) / 2,
        (min(corner.z for corner in corners) + max(corner.z for corner in corners)) / 2,
    ))


def create_uv_atlas(obj):
    for layer in list(obj.data.uv_layers):
        obj.data.uv_layers.remove(layer)
    select([obj], obj)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        status = bpy.ops.uv.smart_project(island_margin=0.02)
        if "FINISHED" not in status:
            raise RuntimeError("Blender could not unwrap the target mesh")
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")


def weld_and_check_manifold(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        manifold = bool(bm.faces) and all(
            edge.is_boundary or (edge.is_manifold and edge.is_contiguous) for edge in bm.edges
        )
        bm.to_mesh(mesh)
        mesh.update()
        return manifold
    finally:
        bm.free()


def retopology(target_triangles):
    objects = mesh_objects()
    require_static(objects)
    obj = combined_mesh(objects)
    input_triangles = sum(len(poly.vertices) - 2 for poly in obj.data.polygons)
    manifold = weld_and_check_manifold(obj.data)
    method = "quadriflow"
    if not manifold:
        # QuadriFlow needs a manifold input. Rebuild dirty generated meshes as a solid first.
        bpy.context.view_layer.update()
        voxel_size = max(obj.dimensions) / 160
        if voxel_size <= 0:
            raise ValueError("Cannot remesh a model with zero extent")
        obj.data.remesh_voxel_size = voxel_size
        if "FINISHED" not in bpy.ops.object.voxel_remesh() or not obj.data.polygons:
            raise RuntimeError("Voxel remeshing produced no mesh")
        method = "voxel_then_quadriflow"

    # QuadriFlow rejects nearly coincident edge endpoints using an absolute
    # tolerance. Solve at a normalized scale and return to the original units.
    bpy.context.view_layer.update()
    extent = max(obj.dimensions)
    if extent <= 0:
        raise ValueError("Cannot remesh a model with zero extent")
    center = sum((Vector(corner) for corner in obj.bound_box), Vector()) / 8
    normalize = Matrix.Scale(100.0 / extent, 4) @ Matrix.Translation(-center)
    obj.data.transform(normalize)
    status = bpy.ops.object.quadriflow_remesh(
        use_mesh_symmetry=False,
        use_preserve_boundary=True,
        mode="FACES",
        target_faces=target_triangles // 2,
    )
    if "FINISHED" not in status or not obj.data.polygons:
        raise RuntimeError("QuadriFlow could not rebuild this mesh")
    obj.data.transform(normalize.inverted())
    quad_faces = sum(len(poly.vertices) == 4 for poly in obj.data.polygons)
    if quad_faces != len(obj.data.polygons):
        raise RuntimeError("QuadriFlow did not produce a quad mesh")

    obj.data.materials.clear()
    for poly in obj.data.polygons:
        poly.use_smooth = True
    create_uv_atlas(obj)
    # The combined mesh is the only object this worker exports.
    obj.name = "Retopology"
    return {
        "method": method,
        "target_triangles": target_triangles,
        "input_triangles": input_triangles,
        "triangles": quad_faces * 2,
        "quad_faces": quad_faces,
    }


def source_materials(objects):
    materials = set()
    for obj in objects:
        mesh = obj.data
        if not mesh.materials:
            mesh.materials.append(bpy.data.materials.new("Source Material"))
        for material in mesh.materials:
            if material is None:
                raise ValueError("Assign materials to empty source slots before baking")
            material.use_nodes = True
            nodes = material.node_tree.nodes
            output = next((node for node in nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output), None)
            surface = output.inputs["Surface"] if output else None
            shader = surface.links[0].from_node if surface and surface.is_linked else None
            if shader is None or shader.type != "BSDF_PRINCIPLED":
                raise ValueError("Baking supports opaque source materials with a Principled BSDF")
            alpha = shader.inputs["Alpha"]
            if alpha.is_linked or alpha.default_value < 0.999:
                raise ValueError("Baking supports opaque source materials only")
            materials.add(material)
    # Cache these links before switching the source to emission for the color passes.
    return [
        (material.node_tree, node.inputs["Surface"], node.inputs["Surface"].links[0].from_socket)
        for material in materials
        for node in material.node_tree.nodes
        if node.type == "OUTPUT_MATERIAL" and node.is_active_output
    ]


def bake_map(name, pass_type, target_node, resolution, ray_distance, color=False):
    image = bpy.data.images.new(name, resolution, resolution, alpha=False, float_buffer=not color)
    image.colorspace_settings.name = "sRGB" if color else "Non-Color"
    target_node.image = image
    status = bpy.ops.object.bake(
        type=pass_type,
        use_selected_to_active=True,
        cage_extrusion=ray_distance,
        max_ray_distance=ray_distance * 2,
        margin=max(2, resolution // 128),
        margin_type="EXTEND",
    )
    if "FINISHED" not in status:
        raise RuntimeError(f"Baking {name} did not finish")
    return image


def bake_material_map(sources, socket_name, bake):
    emissions = []
    try:
        for tree, surface, original in sources:
            emission = tree.nodes.new("ShaderNodeEmission")
            emissions.append((tree, surface, original, emission))
            channel = original.node.inputs[socket_name]
            if channel.is_linked:
                tree.links.new(channel.links[0].from_socket, emission.inputs["Color"])
            elif socket_name == "Base Color":
                emission.inputs["Color"].default_value = channel.default_value
            else:
                value = channel.default_value
                emission.inputs["Color"].default_value = (value, value, value, 1)
            tree.links.new(emission.outputs[0], surface)
        return bake()
    finally:
        for tree, surface, original, emission in emissions:
            tree.nodes.remove(emission)
            tree.links.new(original, surface)


def texture_node(tree, image):
    node = tree.nodes.new("ShaderNodeTexImage")
    node.image = image
    return node


def connect_baked_maps(tree, images, resolution):
    import numpy as np

    shader = tree.nodes.get("Principled BSDF")
    base_color = texture_node(tree, images["base_color"])
    tree.links.new(base_color.outputs["Color"], shader.inputs["Base Color"])

    normal_image = texture_node(tree, images["normal"])
    normal = tree.nodes.new("ShaderNodeNormalMap")
    tree.links.new(normal_image.outputs["Color"], normal.inputs["Color"])
    tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])

    # glTF stores occlusion, roughness and metallic in the R, G and B channels.
    orm = bpy.data.images.new("Occlusion Roughness Metallic", resolution, resolution, alpha=False)
    orm.colorspace_settings.name = "Non-Color"
    pixels = np.ones((resolution * resolution, 4), dtype=np.float32)
    values = np.empty_like(pixels)
    for channel, name in enumerate(("ao", "roughness", "metallic")):
        images[name].pixels.foreach_get(values.ravel())
        pixels[:, channel] = values[:, 0]
    orm.pixels.foreach_set(pixels.ravel())
    split = tree.nodes.new("ShaderNodeSeparateColor")
    tree.links.new(texture_node(tree, orm).outputs["Color"], split.inputs["Color"])
    tree.links.new(split.outputs["Green"], shader.inputs["Roughness"])
    tree.links.new(split.outputs["Blue"], shader.inputs["Metallic"])

    gltf_output = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    gltf_output.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    group = tree.nodes.new("ShaderNodeGroup")
    group.node_tree = gltf_output
    tree.links.new(split.outputs["Red"], group.inputs["Occlusion"])
    for image in (images["base_color"], images["normal"], orm):
        image.pack()


def bake_textures(source_path, resolution):
    low_objects = mesh_objects()
    require_static(low_objects)
    low_scene = set(bpy.context.scene.objects)
    target = combined_mesh(low_objects)
    create_uv_atlas(target)
    load_model(source_path)
    high_objects = [obj for obj in mesh_objects() if obj not in low_scene]
    require_static(high_objects)
    bpy.context.view_layer.update()
    ray_distance = max(target.dimensions) * 0.05
    if (bounds_center(high_objects) - bounds_center([target])).length > ray_distance * 2:
        raise ValueError("Bake source and target are offset. Choose a high-poly version aligned with the target")
    sources = source_materials(high_objects)

    material = bpy.data.materials.new("Baked PBR")
    material.use_nodes = True
    target.data.materials.clear()
    target.data.materials.append(material)
    for poly in target.data.polygons:
        poly.material_index = 0
    tree = material.node_tree
    target_node = tree.nodes.new("ShaderNodeTexImage")
    tree.nodes.active = target_node
    select([*high_objects, target], target)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8

    def bake(name, pass_type, color=False):
        return bake_map(name, pass_type, target_node, resolution, ray_distance, color)

    images = {"normal": bake("Normal", "NORMAL"), "ao": bake("Ambient Occlusion", "AO")}
    for name, socket in (("base_color", "Base Color"), ("roughness", "Roughness"), ("metallic", "Metallic")):
        images[name] = bake_material_map(
            sources, socket, lambda: bake(socket, "EMIT", color=name == "base_color")
        )
    tree.nodes.remove(target_node)
    connect_baked_maps(tree, images, resolution)
    return target, {"resolution": resolution, "maps": list(images)}


def material_images(objects):
    materials = {mat for obj in objects for mat in obj.data.materials if mat and mat.use_nodes}
    pending = [mat.node_tree for mat in materials]
    visited = set()
    images = set()
    while pending:
        tree = pending.pop()
        if tree in visited:
            continue
        visited.add(tree)
        for node in tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                images.add(node.image)
            elif node.type == "GROUP" and node.node_tree:
                pending.append(node.node_tree)
    return images


def resize_textures(max_size):
    objects = mesh_objects()
    if not objects:
        raise ValueError("The model contains no mesh faces")
    images = material_images(objects)
    if not images:
        raise ValueError("The model contains no material textures to resize")

    resized = []
    with tempfile.TemporaryDirectory() as temp:
        for index, image in enumerate(sorted(images, key=lambda i: i.name)):
            width, height = image.size[:]
            if not width or not height:
                raise ValueError(f"Texture {image.name} could not be loaded")
            largest_side = max(width, height)
            if largest_side <= max_size:
                continue
            if image.source not in {"FILE", "GENERATED"}:
                raise ValueError(f"Texture {image.name} is not a supported single image")
            new_size = [max(1, round(side * max_size / largest_side)) for side in (width, height)]
            colorspace = image.colorspace_settings.name
            alpha_mode = image.alpha_mode
            image.scale(*new_size)
            image.file_format = "PNG"
            file = str(Path(temp) / f"{index}.png")
            image.save(filepath=file)
            # Reload the scaled PNG so the original packed bytes cannot be exported by mistake.
            replacement = bpy.data.images.load(file, check_existing=False)
            replacement.colorspace_settings.name = colorspace
            replacement.alpha_mode = alpha_mode
            replacement.pack()
            name = image.name
            image.user_remap(replacement)
            bpy.data.images.remove(image)
            replacement.name = name
            resized.append({"name": name, "from": [width, height], "to": new_size})
    return {"max_size": max_size, "textures": resized, "changed": bool(resized)}


AXES = {"width": 0, "depth": 1, "height": 2}


def vertex_bounds(objects):
    """World-space minimum and maximum corner of the objects' vertices (not their bound boxes)."""
    bpy.context.view_layer.update()
    low = Vector((float("inf"),) * 3)
    high = Vector((float("-inf"),) * 3)
    for obj in objects:
        matrix = obj.matrix_world
        for vertex in obj.data.vertices:
            co = matrix @ vertex.co
            for axis in range(3):
                low[axis] = min(low[axis], co[axis])
                high[axis] = max(high[axis], co[axis])
    return low, high


def scale_to_size(axis, target_m):
    """Scale uniformly about the model origin so the chosen axis measures target_m meters.

    Blender's glTF importer converts to Z-up, so width is X, depth is Y and height is Z.
    The scale is applied to the mesh data, so the export has no unapplied object scale.
    """
    if axis not in AXES:
        raise ValueError(f"Unknown axis {axis}")
    if not 0 < target_m <= 10_000:
        raise ValueError("The target size must be between 0 and 10000 meters")
    objects = mesh_objects()
    require_static(objects)
    low, high = vertex_bounds(objects)
    before = [high[i] - low[i] for i in range(3)]
    current = before[AXES[axis]]
    if current <= 1e-9:
        raise ValueError(f"The model has no {axis} to scale")
    factor = target_m / current
    if not 1e-4 <= factor <= 1e4:
        raise ValueError(f"Scaling by {factor:.6g} is out of range; check the model and the spec")
    changed = abs(factor - 1) > 0.005
    if changed:
        bake_world_transforms(objects)
        scale = Matrix.Scale(factor, 4)
        for obj in objects:
            obj.data.transform(scale)
            obj.data.update()
    return {
        "axis": axis,
        "target_m": round(target_m, 6),
        "factor": round(factor, 6),
        "before_m": [round(v, 4) for v in before],
        "after_m": [round(v * factor, 4) for v in before] if changed else [round(v, 4) for v in before],
        "changed": changed,
    }


def reduce_generated_surface(budget, height_m, prepare_game=False):
    """Make a separate triangular, solid geometry copy before UVs and painting."""
    from direct3d_budget import reduce_static_geometry

    objects = mesh_objects()
    require_static(objects)
    if len(objects) != 1:
        raise ValueError("Geometry reduction expects one generated static mesh")
    obj = objects[0]
    bake_world_transforms(objects)
    reduced, attempts = reduce_static_geometry(obj, budget)
    if reduced is None:
        raise RuntimeError(f"No valid reduction within the triangle budget: {attempts}")
    if height_m is not None or prepare_game:
        if height_m is not None and not 0 < height_m <= 10000:
            raise ValueError("Invalid asset height")
        low, high = vertex_bounds([reduced])
        extent = high[2] - low[2]
        if extent <= 1e-9:
            raise ValueError("Empty height")
        bottom = Vector(((low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]))
        factor = height_m / extent if height_m is not None else 1.0
        reduced.data.transform(Matrix.Scale(factor, 4) @ Matrix.Translation(-bottom))
    for face in reduced.data.polygons:
        face.use_smooth = True
    reduced.data.update()
    if prepare_game:
        create_uv_atlas(reduced)
    return reduced, {"method": "direct3d_geometry_budget", "target_triangles": budget,
                     "triangles": attempts[-1]["triangles"], "height_m": height_m, "attempts": attempts,
                     "uv_unwrapped": prepare_game}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("retopology", "bake", "resize_textures", "scale_to_spec",
                                              "geometry_budget"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--size", type=int)
    parser.add_argument("--axis", choices=tuple(AXES))
    parser.add_argument("--target-m", type=float)
    parser.add_argument("--prepare-game", action="store_true", help="Center the base and unwrap the reduced static mesh")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    try:
        if args.operation == "scale_to_spec":
            if args.axis is None or args.target_m is None:
                raise ValueError("Scaling requires --axis and --target-m")
        elif args.size is None:
            raise ValueError(f"{args.operation} requires --size")
        if args.operation == "geometry_budget" and (
            args.input.resolve() == args.output.resolve() or args.output.suffix.lower() != ".glb"
        ):
            raise ValueError("Choose a separate GLB for the reduced geometry")
        clean_scene()
        load_model(str(args.input.resolve()))
        if args.operation == "retopology":
            details = retopology(args.size)
            keep = {bpy.context.view_layer.objects.active}
        elif args.operation == "geometry_budget":
            target, details = reduce_generated_surface(args.size, args.target_m, args.prepare_game)
            keep = {target}
        elif args.operation == "bake":
            if args.source is None:
                raise ValueError("Baking requires a high-poly source version")
            target, details = bake_textures(str(args.source.resolve()), args.size)
            keep = {target}
        elif args.operation == "scale_to_spec":
            details = scale_to_size(args.axis, args.target_m)
            keep = set(mesh_objects())
        else:
            details = resize_textures(args.size)
            keep = set(bpy.context.scene.objects)

        if details.get("changed", True):
            for obj in list(bpy.context.scene.objects):
                if obj not in keep:
                    bpy.data.objects.remove(obj, do_unlink=True)
            export_model(str(args.output.resolve()))
            if not args.output.is_file() or args.output.stat().st_size == 0:
                raise RuntimeError("Blender did not write the output GLB")
            if args.operation == "retopology":
                quad_mesh = args.output.resolve().with_suffix(".blend")
                if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(quad_mesh)):
                    raise RuntimeError("Blender did not save the editable quad mesh")
                details["quad_mesh_path"] = str(quad_mesh)
        report = {"success": True, **details}
    except Exception as error:
        report = {"success": False, "error": str(error)}
    print("---LUDIUM_OPTIMIZE_BEGIN---")
    print(json.dumps(report))
    print("---LUDIUM_OPTIMIZE_END---")
    if not report["success"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
