"""Render a ForceGrow OBJ in Cycles using Blender's bundled Python."""

import argparse
from pathlib import Path
import sys

import bpy
from mathutils import Vector


_VIEWS = {
    "bridge": ((0.38, -1.0, 0.26), (0.90, 0.91, 0.93), (0.20, 0.23, 0.27)),
    "canopy": ((0.58, -1.0, 0.22), (0.89, 0.85, 0.78), (0.23, 0.34, 0.42)),
    "shelf_bracket": ((0.56, -1.0, 0.32), (0.80, 0.54, 0.30), (0.17, 0.19, 0.22)),
    "stool": ((0.76, -1.0, 0.54), (0.77, 0.80, 0.84), (0.38, 0.22, 0.11)),
}
_SIZE = (1600, 1000)
_LEGACY = bpy.app.version < (2, 80, 0)


def _material(name: str, color: tuple, *, metallic: float, roughness: float) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Metallic"].default_value = metallic
    shader.inputs["Roughness"].default_value = roughness
    return material


def _import_mesh(path: Path) -> bpy.types.Object:
    source = str(path.absolute())
    if bpy.app.version >= (4, 0, 0):
        bpy.ops.wm.obj_import(filepath=source, forward_axis="NEGATIVE_Z", up_axis="Y")
    else:
        bpy.ops.import_scene.obj(filepath=source, axis_forward="-Z", axis_up="Y")
    meshes = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
    if len(meshes) != 1 or not len(meshes[0].data.polygons):
        raise ValueError("Expected one nonempty OBJ mesh.")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return meshes[0]


def _place_model(model: bpy.types.Object, case_name: str, org_color: tuple, pas_color: tuple) -> list:
    corners = [Vector(corner) for corner in model.bound_box]
    lower = Vector(tuple(min(corner[axis] for corner in corners) for axis in range(3)))
    upper = Vector(tuple(max(corner[axis] for corner in corners) for axis in range(3)))
    span = upper - lower
    scale = 2.0 / max(span)
    origin = (lower + upper) / 2
    origin.z = lower.z
    model.scale = (scale,) * 3
    model.location = -scale * origin
    model.data.materials.clear()
    model.data.materials.append(_material("Organic skeleton", org_color, metallic=0.58, roughness=0.25))
    model.data.materials.append(_material("Functional passive", pas_color, metallic=0.15, roughness=0.40))
    verts = model.data.vertices
    for face in model.data.polygons:
        face.use_smooth = True
        c = sum((verts[i].co for i in face.vertices), Vector((0, 0, 0))) / len(face.vertices)
        rx = (c.x - lower.x) / max(1e-6, span.x)
        rz = (c.z - lower.z) / max(1e-6, span.z)
        passive = False
        if case_name == "bridge":
            passive = 0.34 <= rz <= 0.44
        elif case_name == "shelf_bracket":
            passive = rz >= 0.93 or rx <= 0.06
        else:
            passive = rz >= 0.92
        face.material_index = 1 if passive else 0
    return [(corner - origin) * scale for corner in corners]


def _point_at(obj: bpy.types.Object, target: Vector) -> None:
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def _add_camera(scene: bpy.types.Scene, corners: list, view: tuple) -> None:
    direction = Vector(view).normalized()
    right = Vector((0, 0, 1)).cross(direction).normalized()
    up = direction.cross(right)
    x = [corner.dot(right) for corner in corners]
    y = [corner.dot(up) for corner in corners]
    target = right * ((min(x) + max(x)) / 2) + up * ((min(y) + max(y)) / 2)
    bpy.ops.object.camera_add(location=target + 5 * direction)
    camera = bpy.context.object
    _point_at(camera, target)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 1.17 * max(max(x) - min(x), (max(y) - min(y)) * _SIZE[0] / _SIZE[1])
    scene.camera = camera


def _add_area(location: tuple, power: float, size: float, color: tuple) -> None:
    add_light = bpy.ops.object.lamp_add if _LEGACY else bpy.ops.object.light_add
    add_light(type="AREA", location=location)
    light = bpy.context.object
    light.data.energy = power
    light.data.color = color
    light.data.size = size
    _point_at(light, Vector((0, 0, 0.45)))


def _light_scene(scene: bpy.types.Scene) -> None:
    scene.world = bpy.data.worlds.new("Sky fill")
    scene.world.use_nodes = True
    nodes = scene.world.node_tree.nodes
    sky = nodes.new("ShaderNodeTexSky")
    sky.sky_type = "HOSEK_WILKIE"
    sky.sun_direction = Vector((-0.5, -0.4, 0.75)).normalized()
    background = nodes.get("Background")
    scene.world.node_tree.links.new(sky.outputs["Color"], background.inputs["Color"])
    background.inputs["Strength"].default_value = 0.22
    _add_area((-2.4, -3.0, 4.4), 740, 3.2, (1.0, 0.86, 0.72))
    _add_area((3.0, -1.5, 2.7), 380, 2.5, (0.71, 0.86, 1.0))
    _add_area((0.6, 3.0, 3.5), 560, 2.0, (0.84, 0.92, 1.0))


def main() -> None:
    """Import one model, frame it over a studio floor and save the PNG render."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=tuple(_VIEWS))
    parser.add_argument("obj", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--samples", type=int, default=48)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not args.obj.is_file() or args.samples < 1:
        parser.error("Supply an existing OBJ and a positive sample count.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    if _LEGACY:
        scene.render.layers[0].cycles.use_denoising = True
    else:
        scene.cycles.use_denoising = True

    view, org_color, pas_color = _VIEWS[args.case]
    model = _import_mesh(args.obj)
    corners = _place_model(model, args.case, org_color, pas_color)
    bpy.ops.mesh.primitive_plane_add(location=(0, 0, -0.012))
    ground = bpy.context.object
    ground.scale = (200, 200, 200)
    ground.data.materials.append(_material("Studio floor", (0.88, 0.87, 0.84), metallic=0.0, roughness=0.65))
    _add_camera(scene, corners, view)
    _light_scene(scene)

    scene.render.resolution_x, scene.render.resolution_y = _SIZE
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(args.out.absolute())
    bpy.ops.render.render(write_still=True)
    print("Rendered {} triangles to {}".format(len(model.data.polygons), scene.render.filepath))


if __name__ == "__main__":
    main()
