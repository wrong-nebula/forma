"""Build editable Blender meshes from Sculta's shared vertices and polygon loops."""

import json
from math import radians
from pathlib import Path
import sys

import bmesh
import bpy
from mathutils import Vector


def srgb_to_linear(channel):
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def make_material(spec, has_colors):
    material = bpy.data.materials.new(spec["name"] if spec else "Vertex color")
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    if spec is None:
        shader.inputs["Base Color"].default_value = (1, 1, 1, 1)
        apply_color_attribute(material, shader)
        return material
    material.use_backface_culling = not spec["double_sided"]
    alpha = spec["color"][3]
    color = (*map(srgb_to_linear, spec["color"][:3]), alpha)
    material.diffuse_color = color
    if alpha < 0.9999:
        if hasattr(material, "surface_render_method"):
            material.surface_render_method = "BLENDED"
        else:
            material.blend_method = "BLEND"
    shader = material.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Metallic"].default_value = spec["metallic"]
    shader.inputs["Roughness"].default_value = spec["roughness"]
    shader.inputs["Alpha"].default_value = alpha
    shader.inputs["IOR"].default_value = spec["ior"]
    shader.inputs["Transmission Weight"].default_value = spec["transmission"]
    shader.inputs["Emission Color"].default_value = (*map(srgb_to_linear, spec["emissive"]), 1.0)
    shader.inputs["Emission Strength"].default_value = spec["emissive_strength"]
    if has_colors:
        apply_color_attribute(material, shader)
    return material


def apply_color_attribute(material, shader):
    tree = material.node_tree
    attribute = tree.nodes.new("ShaderNodeVertexColor")
    attribute.layer_name = "Color"
    multiply = tree.nodes.new("ShaderNodeMixRGB")
    multiply.blend_type = "MULTIPLY"
    multiply.inputs[0].default_value = 1
    multiply.inputs[1].default_value = shader.inputs["Base Color"].default_value
    tree.links.new(attribute.outputs["Color"], multiply.inputs[2])
    tree.links.new(multiply.outputs[0], shader.inputs["Base Color"])
    alpha = tree.nodes.new("ShaderNodeMath")
    alpha.operation = "MULTIPLY"
    alpha.inputs[0].default_value = shader.inputs["Alpha"].default_value
    tree.links.new(attribute.outputs["Alpha"], alpha.inputs[1])
    tree.links.new(alpha.outputs[0], shader.inputs["Alpha"])


def coplanar_neighbors(edge):
    if not edge.is_manifold or not edge.is_contiguous:
        return False
    a, b = edge.link_faces
    if (
        a.material_index != b.material_index
        or a.normal.dot(b.normal) <= 0
        or a.normal.cross(b.normal).length_squared >= 1e-10
    ):
        return False
    origin = edge.verts[0].co
    offsets = [vertex.co - origin for face in (a, b) for vertex in face.verts]
    tolerance = max(offset.length for offset in offsets) * 5e-7
    return all(abs(offset.dot(a.normal)) <= tolerance for offset in offsets)


def axial_edge(edge):
    offset = edge.verts[1].co - edge.verts[0].co
    return max(map(abs, offset)) >= offset.length * 0.999999


def has_single_boundary(a, b, uv):
    # Two faces can share several edges. Join only when cancelling all shared edges
    # leaves a simple polygon, with no hole or repeated vertex.
    boundary = {}
    shared_uvs = {loop.vert: tuple(loop[uv].uv) for loop in a.loops} if uv else {}
    for face in (a, b):
        for loop in face.loops:
            v, w = loop.vert, loop.link_loop_next.vert
            if face == b and v in shared_uvs and tuple(loop[uv].uv) != shared_uvs[v]:
                return False
            if (w, v) in boundary:
                del boundary[w, v]
            else:
                boundary[v, w] = None
    next_vertex = dict(boundary.keys())
    count = len(boundary)
    if count < 3 or len(next_vertex) != count:
        return False
    start = next(iter(next_vertex))
    current = start
    for step in range(count):
        if current not in next_vertex:
            return False
        current = next_vertex[current]
        if current == start:
            return step + 1 == count
    return False


def simplify_planar_faces(bm):
    # Only pass topologically shared, numerically coplanar edges to Limited Dissolve.
    # Its angular threshold accommodates Blender's float32 angle calculation.
    bm.normal_update()
    # Prefer removing diagonals so the splits left around holes tend to follow the model axes.
    for diagonal_only in (True, False):
        edges = [
            edge for edge in bm.edges
            if (not diagonal_only or not axial_edge(edge)) and coplanar_neighbors(edge)
        ]
        bmesh.ops.dissolve_limit(
            bm, angle_limit=0.001, edges=edges, delimit={"NORMAL", "MATERIAL", "UV"},
            use_dissolve_boundaries=False,
        )
        bm.normal_update()
    # Limited Dissolve works one edge at a time. A pair can still have a common chain
    # whose removal is legal only as a whole.
    uv = bm.loops.layers.uv.active
    while True:
        bm.normal_update()
        merged = False
        for edge in list(bm.edges):
            if not edge.is_valid or not coplanar_neighbors(edge):
                continue
            a, b = edge.link_faces
            if not has_single_boundary(a, b, uv):
                continue
            result = bmesh.ops.dissolve_faces(bm, faces=[a, b], use_verts=False)
            for face in result["region"]:
                face.normal_update()
            merged = merged or not (a.is_valid and b.is_valid)
        if not merged:
            return


def make_mesh(name, spec, meters, materials):
    mesh = bpy.data.meshes.new(name)
    faces = spec["faces"]
    mesh.from_pydata(
        [[meters * coordinate for coordinate in vertex] for vertex in spec["vertices"]],
        [],
        [face["vertices"] for face in faces],
    )
    has_colors = any(face["colors"] for face in faces)
    for material in spec["materials"] or ([None] if has_colors else []):
        key = (json.dumps(material, sort_keys=True), has_colors)
        if key not in materials:
            materials[key] = make_material(material, has_colors)
        mesh.materials.append(materials[key])
    uv = mesh.uv_layers.new(name="UVMap") if any(face["uv"] for face in faces) else None
    colors = mesh.color_attributes.new(name="Color", type="FLOAT_COLOR", domain="CORNER") if has_colors else None
    if colors:
        for entry in colors.data:
            entry.color = (1, 1, 1, 1)
    for poly, face in zip(mesh.polygons, faces):
        poly.material_index = face["material"]
        if uv and len(face["uv"]) == poly.loop_total:
            for index, coord in zip(poly.loop_indices, face["uv"]):
                uv.uv[index].vector = coord
        if colors and len(face["colors"]) == poly.loop_total:
            for index, rgba in zip(poly.loop_indices, face["colors"]):
                colors.data[index].color_srgb = rgba

    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        # Blender Limited Dissolve can discard per-corner paint values.
        if not has_colors:
            simplify_planar_faces(bm)
        angle = spec["smooth_angle"]
        if angle is not None:
            bm.normal_update()
            for face in bm.faces:
                face.smooth = True
            for edge in bm.edges:
                edge.smooth = edge.is_manifold and edge.calc_face_angle(0) <= radians(angle)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    return mesh


def frame_objects(objects):
    bpy.context.view_layer.update()
    bounds = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    lower = Vector([min(point[axis] for point in bounds) for axis in range(3)])
    upper = Vector([max(point[axis] for point in bounds) for axis in range(3)])
    size = max((upper - lower).length, 1e-6)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                view = area.spaces.active
                view.region_3d.view_location = (lower + upper) / 2
                view.region_3d.view_distance = size * 1.65
                view.clip_start = min(view.clip_start, size * 0.002)
                view.clip_end = max(view.clip_end, size * 5)
    bpy.context.view_layer.objects.active = objects[0]
    objects[0].select_set(True)


def export_blend(src, dst):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    data = json.loads(Path(src).read_text(encoding="utf-8"))
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    meters = data["meters_per_unit"]
    materials, meshes, collections = {}, {}, {"": scene.collection}
    objects = []
    for entry in data["objects"]:
        index, name = entry["mesh"], entry["name"]
        if index not in meshes:
            meshes[index] = make_mesh(name, data["meshes"][index], meters, materials)
        obj = bpy.data.objects.new(name, meshes[index])
        group = ""
        for segment in filter(None, (entry["group"] or "").split("/")):
            nested = f"{group}/{segment}"
            if nested not in collections:
                collections[nested] = bpy.data.collections.new(segment)
                collections[group].children.link(collections[nested])
            group = nested
        collections[group].objects.link(obj)
        objects.append(obj)
        obj.location = [value * meters for value in entry["translation"]]
        x, y, z, w = entry["rotation"]
        obj.rotation_mode = "QUATERNION"
        obj.rotation_quaternion = (w, x, y, z)
        obj.scale = entry["scale"]
        source_mesh = data["meshes"][index]
        if source_mesh["smooth_angle"] is not None and source_mesh["weighted_normals"]:
            normals = obj.modifiers.new(name="Weighted Normals", type="WEIGHTED_NORMAL")
            normals.keep_sharp = True

    frame_objects(objects)
    bpy.ops.wm.save_as_mainfile(filepath=dst)


export_blend(*sys.argv[sys.argv.index("--") + 1:])
