#!/usr/bin/env python3
"""Run real Blender regressions for repair.py's conservative local topology repairs.

Usage:
    blender --background --python-exit-code 1 \
      --python workers/blender/tests/verify_local_repair.py -- --output-dir /tmp/ludium-local-repair
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


WORKERS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKERS_DIR))
from analyze import self_intersections


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Exercise local topology repair in real Blender.")
    parser.add_argument("--blender", default=bpy.app.binary_path, help="Blender executable for repair worker subprocesses.")
    parser.add_argument("--output-dir", help="Directory for generated source, repaired GLB, and JSON report.")
    return parser.parse_args(argv)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def add_cube(name, location=(0.0, 0.0, 1.0), size=2.0):
    bpy.ops.mesh.primitive_cube_add(size=size, location=location)
    cube = bpy.context.object
    cube.name = name
    return cube


def export_scene(path):
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB")
    if not path.is_file():
        raise AssertionError(f"Fixture export did not create {path}")


def fixture_clean_cube(path):
    reset_scene()
    add_cube("clean_cube")
    export_scene(path)


def fixture_missing_face(path):
    reset_scene()
    cube = add_cube("cube_with_one_missing_face")
    bm = bmesh.new()
    bm.from_mesh(cube.data)
    bm.faces.ensure_lookup_table()
    face = bm.faces[0]
    bmesh.ops.delete(bm, geom=[face], context="FACES_ONLY")
    bm.to_mesh(cube.data)
    cube.data.update()
    bm.free()
    export_scene(path)


def fixture_redundant_triangle(path):
    """Place one isolated triangle on an existing cube edge.

    The added triangle makes the cube edge have three incident faces. Its other edges are
    boundaries. Welding remains unambiguous because the triangle reuses that edge's vertices.
    """
    reset_scene()
    cube = add_cube("cube_with_redundant_triangle")
    bm = bmesh.new()
    bm.from_mesh(cube.data)
    bm.edges.ensure_lookup_table()
    shared = max(bm.edges, key=lambda edge: edge.calc_length())
    if len(shared.link_faces) != 2:
        raise AssertionError("The chosen source edge is not a manifold cube edge")
    a, b = [v.co.copy() for v in shared.verts]
    middle = (a + b) / 2
    radial = Vector((middle.x, middle.y, middle.z - 1.0))
    radial.normalize()
    third = middle + radial * 0.6
    duplicate_tip = bm.verts.new(third)
    face = bm.faces.new([shared.verts[0], duplicate_tip, shared.verts[1]])
    face.normal_flip()
    bm.to_mesh(cube.data)
    cube.data.update()
    bm.free()
    export_scene(path)


def fixture_open_sheet(path):
    reset_scene()
    mesh = bpy.data.meshes.new("intentional_open_sheet")
    mesh.from_pydata(
        [(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)],
        [],
        [(0, 1, 2), (0, 2, 3)],
    )
    obj = bpy.data.objects.new("intentional_open_sheet", mesh)
    bpy.context.collection.objects.link(obj)
    export_scene(path)


def fixture_intersecting_cubes(path):
    reset_scene()
    first = add_cube("intersecting_left_cube", (0.0, 0.0, 1.0))
    second = add_cube("intersecting_right_cube", (1.0, 0.0, 1.5))
    bpy.ops.object.select_all(action="DESELECT")
    first.select_set(True)
    second.select_set(True)
    bpy.context.view_layer.objects.active = first
    bpy.ops.object.join()
    export_scene(path)


def fixture_open_intersecting_cubes(path):
    reset_scene()
    open_cube = add_cube("intersecting_cube_with_open_face", (0.0, 0.0, 1.0))
    bm = bmesh.new()
    bm.from_mesh(open_cube.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[0]], context="FACES_ONLY")
    bm.to_mesh(open_cube.data)
    open_cube.data.update()
    bm.free()
    other_cube = add_cube("intersecting_intact_cube", (1.0, 0.0, 1.5))
    bpy.ops.object.select_all(action="DESELECT")
    open_cube.select_set(True)
    other_cube.select_set(True)
    bpy.context.view_layer.objects.active = open_cube
    bpy.ops.object.join()
    export_scene(path)


def fixture_composite_object(path):
    reset_scene()
    first = add_cube("composite_left_component", (-2.0, 0.0, 1.0))
    second = add_cube("composite_right_component", (2.0, 0.0, 1.0))
    bpy.ops.object.select_all(action="DESELECT")
    first.select_set(True)
    second.select_set(True)
    bpy.context.view_layer.objects.active = first
    bpy.ops.object.join()
    export_scene(path)


def fixture_multi_object_asset(path):
    reset_scene()
    add_cube("separate_left_mesh", (-2.0, 0.0, 1.0))
    add_cube("separate_right_mesh", (2.0, 0.0, 1.0))
    export_scene(path)


def result_json(text, marker):
    start = f"---LUDIUM_{marker}_BEGIN---"
    end = f"---LUDIUM_{marker}_END---"
    if start not in text or end not in text:
        raise AssertionError(f"Worker did not return a {marker} JSON report")
    payload = text.split(start, 1)[1].split(end, 1)[0].strip()
    return json.loads(payload)


def repair_file(blender, source, output, closed_surface):
    output.unlink(missing_ok=True)
    command = [
        blender,
        "--background",
        "--python-exit-code",
        "1",
        "--python",
        str(WORKERS_DIR / "repair.py"),
        "--",
        "--input",
        str(source),
        "--output",
        str(output),
        "--keep-pivot",
    ]
    if closed_surface:
        command.append("--closed-surface")
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    report = result_json(completed.stdout, "REPAIR")
    if completed.returncode != 0 or report.get("success") is not True:
        raise AssertionError(
            f"repair.py failed for {source.name}\n"
            f"exit code: {completed.returncode}\n"
            f"worker error: {report.get('error')}\n"
            f"Blender output:\n{completed.stdout[-5000:]}"
        )
    if not output.is_file():
        raise AssertionError(f"repair.py reported success but did not write {output}")
    return report


def mesh_components(bm):
    remaining = set(bm.faces)
    components = []
    while remaining:
        component = set()
        stack = [remaining.pop()]
        while stack:
            face = stack.pop()
            component.add(face)
            for edge in face.edges:
                for neighbor in edge.link_faces:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
        components.append(component)
    return components


def boundary_groups(bm):
    pending = {edge for edge in bm.edges if edge.is_boundary}
    loops = 0
    chains = 0
    while pending:
        stack = [pending.pop()]
        group = set(stack)
        while stack:
            edge = stack.pop()
            for vertex in edge.verts:
                for neighbor in vertex.link_edges:
                    if neighbor in pending:
                        pending.remove(neighbor)
                        group.add(neighbor)
                        stack.append(neighbor)
        vertex_degree = {}
        for edge in group:
            for vertex in edge.verts:
                vertex_degree[vertex] = vertex_degree.get(vertex, 0) + 1
        if all(degree == 2 for degree in vertex_degree.values()):
            loops += 1
        else:
            chains += 1
    return loops, chains


def signed_volume(faces):
    volume = 0.0
    for face in faces:
        vertices = [vertex.co for vertex in face.verts]
        for index in range(1, len(vertices) - 1):
            volume += vertices[0].dot(vertices[index].cross(vertices[index + 1])) / 6.0
    return volume


def inspect_glb(path):
    reset_scene()
    bpy.ops.import_scene.gltf(filepath=str(path))
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not objects:
        raise AssertionError(f"Imported GLB {path.name} contains no meshes")

    metrics = {
        "objects": len(objects),
        "triangles": 0,
        "vertices": 0,
        "boundary_edges": 0,
        "boundary_loops": 0,
        "boundary_chains": 0,
        "overused_edges": 0,
        "loose_edges": 0,
        "components": 0,
        "inconsistent_winding_edges": 0,
        "self_intersections": 0,
        "all_components_positive_volume": True,
        "all_meshes_have_uv": True,
        "all_triangles_have_valid_normals": True,
    }

    for obj in objects:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.transform(obj.matrix_world)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
        bm.normal_update()

        metrics["triangles"] += sum(len(face.verts) - 2 for face in bm.faces if len(face.verts) >= 3)
        metrics["vertices"] += len(bm.verts)
        metrics["boundary_edges"] += sum(edge.is_boundary for edge in bm.edges)
        metrics["overused_edges"] += sum(len(edge.link_faces) > 2 for edge in bm.edges)
        metrics["loose_edges"] += sum(not edge.link_faces for edge in bm.edges)
        metrics["inconsistent_winding_edges"] += sum(
            len(edge.link_faces) == 2 and not edge.is_contiguous for edge in bm.edges
        )
        loops, chains = boundary_groups(bm)
        metrics["boundary_loops"] += loops
        metrics["boundary_chains"] += chains

        components = mesh_components(bm)
        metrics["components"] += len(components)
        for component in components:
            if all(len(edge.link_faces) == 2 for face in component for edge in face.edges):
                if signed_volume(component) <= 0:
                    metrics["all_components_positive_volume"] = False

        metrics["self_intersections"] += self_intersections(bm)
        if not obj.data.uv_layers:
            metrics["all_meshes_have_uv"] = False
        if any(face.normal.length < 0.999 for face in bm.faces):
            metrics["all_triangles_have_valid_normals"] = False
        bm.free()

    return metrics


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


def check_no_topology_edits(report, case):
    summary = report["repair_summary"]
    expect(summary["extra_faces_removed"] == 0, f"{case}: unexpected face removal {summary}")
    expect(summary["boundary_loops_filled"] == 0, f"{case}: unexpected boundary fill {summary}")


def run_case(blender, root, name, create, closed_surface):
    source = root / f"{name}.source.glb"
    output = root / f"{name}.repaired.glb"
    create(source)
    input_metrics = inspect_glb(source)
    worker = repair_file(blender, source, output, closed_surface)
    metrics = inspect_glb(output)
    return {
        "source": str(source),
        "output": str(output),
        "input_metrics": input_metrics,
        "worker": worker,
        "metrics": metrics,
    }


def main():
    args = parse_args()
    if args.output_dir:
        root = Path(args.output_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
    else:
        root = Path(tempfile.mkdtemp(prefix="ludium-local-repair-"))

    results = {}

    results["missing_face"] = run_case(
        args.blender, root, "missing_face", fixture_missing_face, closed_surface=True
    )
    missing = results["missing_face"]
    expect(missing["worker"]["repair_summary"]["boundary_loops_filled"] == 1,
           "missing_face: expected one detected and filled loop")
    expect(missing["metrics"]["triangles"] == 12, "missing_face: expected a repaired 12-triangle cube")
    expect(missing["metrics"]["boundary_edges"] == 0, "missing_face: output remains open")
    expect(missing["metrics"]["overused_edges"] == 0, "missing_face: output contains an overused edge")
    expect(missing["metrics"]["components"] == 1, "missing_face: component count changed")
    expect(missing["metrics"]["inconsistent_winding_edges"] == 0, "missing_face: inconsistent edge winding")
    expect(missing["metrics"]["all_components_positive_volume"], "missing_face: the closed shell has inward winding")
    expect(missing["metrics"]["all_meshes_have_uv"], "missing_face: output has no UV layer")
    expect(missing["metrics"]["all_triangles_have_valid_normals"], "missing_face: invalid shading normals")
    second_repair = repair_file(args.blender, missing["output"], root / "missing_face.repaired_again.glb",
                                closed_surface=True)
    second_metrics = inspect_glb(root / "missing_face.repaired_again.glb")
    check_no_topology_edits(second_repair, "missing_face second pass")
    expect(second_metrics == missing["metrics"], "missing_face: a second repair changed its mesh")
    results["missing_face"]["second_worker"] = second_repair
    results["missing_face"]["second_metrics"] = second_metrics

    results["redundant_triangle"] = run_case(
        args.blender, root, "redundant_triangle", fixture_redundant_triangle, closed_surface=True
    )
    redundant = results["redundant_triangle"]
    expect(redundant["input_metrics"]["overused_edges"] == 1,
           "redundant_triangle: fixture is missing its triple-incident edge")
    expect(redundant["input_metrics"]["boundary_edges"] == 2,
           "redundant_triangle: expected two open edges alongside the redundant face")
    expect(redundant["worker"]["repair_summary"]["extra_faces_removed"] == 1,
           "redundant_triangle: expected one redundant face to be removed")
    expect(redundant["metrics"]["triangles"] == 12, "redundant_triangle: extra triangle remains or surface was filled")
    expect(redundant["metrics"]["boundary_edges"] == 0, "redundant_triangle: output remains open")
    expect(redundant["metrics"]["overused_edges"] == 0, "redundant_triangle: output contains an overused edge")
    expect(redundant["metrics"]["components"] == 1, "redundant_triangle: component count changed")
    expect(redundant["metrics"]["self_intersections"] == 0, "redundant_triangle: output self-intersects")
    expect(redundant["metrics"]["inconsistent_winding_edges"] == 0, "redundant_triangle: inconsistent edge winding")

    results["intentional_open_sheet"] = run_case(
        args.blender, root, "intentional_open_sheet", fixture_open_sheet, closed_surface=False
    )
    sheet = results["intentional_open_sheet"]
    expect(sheet["input_metrics"]["boundary_edges"] == 4, "intentional open sheet: bad source fixture")
    check_no_topology_edits(sheet["worker"], "intentional open sheet")
    expect(sheet["metrics"]["triangles"] == 2, "intentional open sheet: original triangles changed")
    expect(sheet["metrics"]["boundary_edges"] == 4, "intentional open sheet: it was unexpectedly closed")
    expect(sheet["metrics"]["boundary_loops"] == 1, "intentional open sheet: its boundary is not one loop")
    expect(sheet["metrics"]["all_meshes_have_uv"], "intentional open sheet: output has no UV layer")

    results["clean_cube"] = run_case(
        args.blender, root, "clean_cube", fixture_clean_cube, closed_surface=True
    )
    clean = results["clean_cube"]
    check_no_topology_edits(clean["worker"], "clean cube")
    expect(clean["metrics"]["triangles"] == 12, "clean cube: its face count changed")
    expect(clean["metrics"]["boundary_edges"] == 0, "clean cube: it unexpectedly became open")
    expect(clean["metrics"]["components"] == 1, "clean cube: component count changed")
    second_clean = repair_file(args.blender, clean["output"], root / "clean_cube.repaired_again.glb",
                               closed_surface=True)
    check_no_topology_edits(second_clean, "clean cube second pass")
    expect(inspect_glb(root / "clean_cube.repaired_again.glb") == clean["metrics"],
           "clean cube: a second repair changed its mesh")
    results["clean_cube"]["second_worker"] = second_clean

    results["intersecting_shells"] = run_case(
        args.blender, root, "intersecting_shells", fixture_intersecting_cubes, closed_surface=True
    )
    intersecting = results["intersecting_shells"]
    expect(intersecting["input_metrics"]["self_intersections"] > 0,
           "intersecting shells: fixture did not present intersections")
    check_no_topology_edits(intersecting["worker"], "intersecting shells")
    expect(intersecting["metrics"]["self_intersections"] == intersecting["input_metrics"]["self_intersections"],
           "intersecting shells: repair changed the intersecting geometry")

    results["intersecting_repair_rejected"] = run_case(
        args.blender, root, "intersecting_repair_rejected", fixture_open_intersecting_cubes,
        closed_surface=True
    )
    rejected = results["intersecting_repair_rejected"]
    expect(rejected["input_metrics"]["self_intersections"] > 0,
           "intersecting repair: fixture did not present intersections")
    expect(rejected["input_metrics"]["boundary_loops"] >= 1,
           "intersecting repair: fixture did not contain a cap candidate")
    expect(rejected["worker"]["repair_summary"]["topology_edits_rejected"] > 0,
           "intersecting repair: worker did not report the intersecting edit rejected for review")
    check_no_topology_edits(rejected["worker"], "intersecting repair")
    expect(rejected["metrics"]["self_intersections"] == rejected["input_metrics"]["self_intersections"],
           "intersecting repair: output no longer matches its input intersection count")
    expect(rejected["metrics"]["boundary_edges"] == rejected["input_metrics"]["boundary_edges"],
           "intersecting repair: a cap was accepted despite self-intersections")

    results["composite_shells"] = run_case(
        args.blender, root, "composite_shells", fixture_composite_object, closed_surface=True
    )
    composite = results["composite_shells"]
    expect(composite["input_metrics"]["components"] == 2, "composite shells: expected two source components")
    check_no_topology_edits(composite["worker"], "composite shells")
    expect(composite["metrics"]["components"] == 2, "composite shells: expected two preserved closed components")
    expect(composite["metrics"]["boundary_edges"] == 0, "composite shells: output remains open")
    expect(composite["metrics"]["overused_edges"] == 0, "composite shells: output contains an overused edge")
    expect(composite["metrics"]["self_intersections"] == 0, "composite shells: separate shells intersect")
    expect(composite["metrics"]["all_components_positive_volume"], "composite shells: inward-facing shell")

    results["multi_object_asset"] = run_case(
        args.blender, root, "multi_object_asset", fixture_multi_object_asset, closed_surface=True
    )
    multi_object = results["multi_object_asset"]
    expect(multi_object["input_metrics"]["objects"] == 2, "multi-object asset: source GLB has to contain two meshes")
    check_no_topology_edits(multi_object["worker"], "multi-object asset")
    expect(multi_object["metrics"]["objects"] == 2, "multi-object asset: mesh objects were merged or dropped")
    expect(multi_object["metrics"]["components"] == 2, "multi-object asset: expected two preserved shell components")
    expect(multi_object["metrics"]["boundary_edges"] == 0, "multi-object asset: output remains open")
    expect(multi_object["metrics"]["overused_edges"] == 0, "multi-object asset: output contains an overused edge")
    expect(multi_object["metrics"]["self_intersections"] == 0, "multi-object asset: separated shells intersect")
    expect(multi_object["metrics"]["all_components_positive_volume"], "multi-object asset: inward-facing shell")
    expect(multi_object["metrics"]["all_meshes_have_uv"], "multi-object asset: an output mesh has no UV layer")
    expect(multi_object["metrics"]["all_triangles_have_valid_normals"],
           "multi-object asset: a mesh contains invalid shading normals")

    report_path = root / "verify_local_repair.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"LOCAL_REPAIR_FIXTURES_OK {report_path}")
    for name, result in results.items():
        print(f"LOCAL_REPAIR {name}: {json.dumps(result['metrics'], sort_keys=True)}")


if __name__ == "__main__":
    main()
