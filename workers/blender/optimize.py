#!/usr/bin/env python3
"""Rebuild static meshes, bake high-to-low PBR maps, or downscale textures into a GLB."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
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


def combined_mesh(objects):
    # Keep both versions in the same world coordinates, including the model origin.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("retopology", "bake", "resize_textures"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--size", required=True, type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    try:
        clean_scene()
        load_model(str(args.input.resolve()))
        if args.operation == "retopology":
            details = retopology(args.size)
            keep = {bpy.context.view_layer.objects.active}
        elif args.operation == "bake":
            if args.source is None:
                raise ValueError("Baking requires a high-poly source version")
            target, details = bake_textures(str(args.source.resolve()), args.size)
            keep = {target}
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
