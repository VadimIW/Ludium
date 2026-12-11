#!/usr/bin/env python3
"""
Ludium Blender Worker - export.py
Headless format converter between GLB, OBJ, and FBX for Blender.
Usage:
    blender --background --python workers/blender/export.py -- --input path/to/model.obj --output path/to/model.glb

With --collision, convex collision meshes from a collision GLB are added under the names the
engine's importer recognizes:
    unreal  render meshes joined into one object named --name, hulls named UCX_<name>_00, ...
    godot   hulls named <name>_col_00-convcolonly, ... (static body with convex shapes only)
"""

import sys
import os
import json
import argparse

def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser(description="Ludium Blender Format Converter Worker")
    parser.add_argument("--input", "-i", required=True, help="Input 3D model file (.glb, .gltf, .obj, .fbx)")
    parser.add_argument("--output", "-o", required=True, help="Output converted 3D model path (.glb, .gltf, .obj, .fbx)")
    parser.add_argument("--collision", help="GLB of convex collision meshes to include")
    parser.add_argument("--collision-style", choices=("unreal", "godot"), default="godot")
    parser.add_argument("--name", default="Model", help="Render mesh name used in collision names")
    return parser.parse_args(argv)

def clean_scene():
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)

def load_model(filepath):
    import bpy
    ext = os.path.splitext(filepath)[1].lower()
    if ext in [".glb", ".gltf"]:
        bpy.ops.import_scene.gltf(filepath=filepath)
    elif ext == ".obj":
        try:
            bpy.ops.wm.obj_import(filepath=filepath)
        except AttributeError:
            bpy.ops.import_scene.obj(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=filepath)
    else:
        raise ValueError(f"Unsupported input file extension: {ext}")

def export_model(filepath):
    import bpy
    ext = os.path.splitext(filepath)[1].lower()
    out_dir = os.path.dirname(os.path.abspath(filepath))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if ext in [".glb", ".gltf"]:
        bpy.ops.export_scene.gltf(
            filepath=filepath,
            export_format='GLB' if ext == '.glb' else 'GLTF_SEPARATE',
            use_selection=False
        )
    elif ext == ".obj":
        try:
            bpy.ops.wm.obj_export(filepath=filepath)
        except AttributeError:
            bpy.ops.export_scene.obj(filepath=filepath)
    elif ext == ".fbx":
        bpy.ops.export_scene.fbx(filepath=filepath, path_mode='COPY', embed_textures=True)
    else:
        raise ValueError(f"Unsupported export file extension: {ext}")

def flatten(objects):
    """Bake world transforms into the meshes so the objects can be unparented safely."""
    import bpy
    bpy.context.view_layer.update()
    transforms = [obj.matrix_world.copy() for obj in objects]
    for obj, transform in zip(objects, transforms):
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        obj.parent = None
        obj.matrix_world.identity()
        obj.data.transform(transform)
        if transform.to_3x3().determinant() < 0:
            obj.data.flip_normals()


def add_collision(collision_path, style, name):
    import bpy
    render = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not render:
        raise ValueError("The model contains no meshes to attach collision to")
    # Attaching collision flattens the scene, which would drop a skeleton and its bindings.
    if any(obj.type == "ARMATURE" for obj in bpy.context.scene.objects) or any(
        obj.data.shape_keys or obj.find_armature() for obj in render
    ):
        raise ValueError("Collision can only be exported with static meshes; this model has a skeleton or shape keys")
    before = set(bpy.context.scene.objects)
    load_model(collision_path)
    imported = [obj for obj in bpy.context.scene.objects if obj not in before]
    hulls = sorted((obj for obj in imported if obj.type == "MESH"), key=lambda obj: obj.name)
    if not hulls:
        raise ValueError("The collision file contains no meshes")
    flatten(render + hulls)
    # Engines read collision from mesh names; other objects (empties, cameras) are dropped.
    for obj in list(bpy.context.scene.objects):
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)

    names = []
    if style == "unreal":
        bpy.ops.object.select_all(action="DESELECT")
        for obj in render:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = render[0]
        if len(render) > 1:
            bpy.ops.object.join()
        target = bpy.context.view_layer.objects.active
        target.name = name
        target.data.name = name
        for index, hull in enumerate(hulls):
            hull.name = f"UCX_{name}_{index:02d}"
            names.append(hull.name)
    else:
        for index, hull in enumerate(hulls):
            hull.name = f"{name}_col_{index:02d}-convcolonly"
            names.append(hull.name)
    for hull in hulls:
        hull.data.name = hull.name
        hull.data.materials.clear()
    return names


def main():
    args = parse_args()
    input_file = os.path.abspath(args.input)
    output_file = os.path.abspath(args.output)

    if not os.path.exists(input_file):
        report = {"success": False, "error": f"Input file not found: {input_file}"}
        print("---LUDIUM_EXPORT_BEGIN---")
        print(json.dumps(report, indent=2))
        print("---LUDIUM_EXPORT_END---")
        sys.exit(1)

    has_error = False
    try:
        clean_scene()
        load_model(input_file)
        collision_objects = []
        if args.collision:
            collision_objects = add_collision(os.path.abspath(args.collision), args.collision_style, args.name)
        export_model(output_file)
        report = {
            "success": True,
            "input": input_file,
            "output": output_file,
            "format": os.path.splitext(output_file)[1].lower(),
            "collision_objects": collision_objects,
        }
    except Exception as e:
        has_error = True
        report = {
            "success": False,
            "error": str(e),
            "input": input_file
        }

    print("---LUDIUM_EXPORT_BEGIN---")
    print(json.dumps(report, indent=2))
    print("---LUDIUM_EXPORT_END---")

    if has_error:
        sys.exit(1)

if __name__ == "__main__":
    main()
