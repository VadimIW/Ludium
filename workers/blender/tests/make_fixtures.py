"""
Builds small meshes with known defects for testing analyze.py / repair.py.

    blender --background --python workers/blender/tests/make_fixtures.py -- <output_dir>

Writes: clean.glb, hole.glb, inverted.glb, flipped_face.glb, intersecting.glb,
duplicates.obj, degenerate.obj, scaled.glb, parented.glb, seamed.glb, textured.glb
"""
import os
import sys

import bmesh
import bpy

out = sys.argv[sys.argv.index("--") + 1]
os.makedirs(out, exist_ok=True)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def cube(name="Cube", location=(0, 0, 1), size=2.0):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    obj = bpy.context.active_object
    obj.name = name
    return obj


def edit_bmesh(obj, fn):
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    fn(bm)
    bm.to_mesh(obj.data)
    obj.data.update()
    bm.free()


def apply_transform(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)


def export_glb(name):
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, name), export_format="GLB")


def write_obj(name, verts, faces):
    with open(os.path.join(out, name), "w") as f:
        for v in verts:
            f.write("v %f %f %f\n" % v)
        for face in faces:
            f.write("f " + " ".join(str(i + 1) for i in face) + "\n")


# Clean closed cube (pivot at the bottom center)
reset()
cube()
apply_transform(bpy.context.active_object)
export_glb("clean.glb")

# Hole: one face removed
reset()
c = cube()
edit_bmesh(c, lambda bm: (bm.faces.ensure_lookup_table(), bmesh.ops.delete(bm, geom=[bm.faces[0]], context="FACES_ONLY")))
export_glb("hole.glb")

# All normals inverted
reset()
c = cube()
edit_bmesh(c, lambda bm: bmesh.ops.reverse_faces(bm, faces=bm.faces[:]))
export_glb("inverted.glb")

# One face with reversed winding
reset()
c = cube()
edit_bmesh(c, lambda bm: (bm.faces.ensure_lookup_table(), bmesh.ops.reverse_faces(bm, faces=[bm.faces[0]])))
export_glb("flipped_face.glb")

# Two cubes intersecting inside one mesh
reset()
a = cube("A", (0, 0, 1))
b = cube("B", (1, 0, 1.5))
bpy.ops.object.select_all(action="SELECT")
bpy.context.view_layer.objects.active = a
bpy.ops.object.join()
export_glb("intersecting.glb")

# True duplicates: two coplanar quads whose shared edge has its own copy of each vertex
write_obj(
    "duplicates.obj",
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0)],
    [(0, 1, 2, 3), (4, 5, 6, 7)],
)

# A zero-area triangle next to a normal one
write_obj(
    "degenerate.obj",
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 0)],
    [(0, 1, 2), (0, 1, 3)],
)

# Unapplied scale
reset()
c = cube()
c.scale = (2, 2, 2)
export_glb("scaled.glb")

# The mesh is under a non-mesh root, as in some generated glTF models.
reset()
c = cube(location=(1, 0, 1))
root = bpy.data.objects.new("Model root", None)
bpy.context.collection.objects.link(root)
c.parent = root
root.location = (2, 1, 4)
export_glb("parented.glb")

# A closed surface with enough flat-shaded triangles to exercise collapse across split vertices.
reset()
bpy.ops.mesh.primitive_torus_add(major_segments=32, minor_segments=16)
export_glb("seamed.glb")

# Base color texture (512 px) on a UV-mapped cube
reset()
c = cube()
apply_transform(c)
img = bpy.data.images.new("albedo", 512, 512)
img.generated_type = "UV_GRID"
img.filepath_raw = os.path.join(out, "albedo.png")
img.file_format = "PNG"
img.save()
mat = bpy.data.materials.new("Painted")
mat.use_nodes = True
tex = mat.node_tree.nodes.new("ShaderNodeTexImage")
tex.image = img
bsdf = mat.node_tree.nodes["Principled BSDF"]
mat.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
c.data.materials.append(mat)
export_glb("textured.glb")

print("FIXTURES_OK", out)
