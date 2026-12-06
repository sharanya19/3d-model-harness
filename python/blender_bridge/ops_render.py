"""Headless multi-view studio renderer and UV layout exporter for Blender 4.3+ / 5.0."""

from __future__ import annotations

import math
import os
import re
import struct
import zlib
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector


_LOD_SUFFIX_RE = re.compile(r"_LOD[1-9]\d*$")

_CANONICAL_VIEWS: dict[str, Vector] = {
    "front": Vector((0.0, -1.0, 0.0)),
    "back": Vector((0.0, 1.0, 0.0)),
    "left": Vector((-1.0, 0.0, 0.0)),
    "right": Vector((1.0, 0.0, 0.0)),
    "top": Vector((0.0, -0.001, 1.0)),
    "hero_3q": Vector((0.68, -0.78, 0.42)),
}


def _is_excluded_auto_mesh(obj: bpy.types.Object) -> bool:
    if obj.name.startswith("_Studio") or obj.name.startswith("_Harness"):
        return True
    if obj.get("is_highpoly_backup") or obj.name.endswith("_highpoly"):
        return True
    if obj.get("is_lod") or _LOD_SUFFIX_RE.search(obj.name):
        return True
    if obj.hide_render:
        return True
    return False


def _collect_target_meshes(object_names: list[str] | None) -> list[bpy.types.Object]:
    scene = bpy.context.scene
    if object_names:
        objs: list[bpy.types.Object] = []
        for name in object_names:
            obj = bpy.data.objects.get(name)
            if obj is None:
                raise ValueError(f"Target object not found: {name}")
            if obj.type != "MESH":
                raise ValueError(f"Target object '{name}' is type {obj.type}, expected MESH")
            objs.append(obj)
        return objs

    visible = [
        o
        for o in scene.objects
        if o.type == "MESH" and not _is_excluded_auto_mesh(o) and not o.hide_viewport
    ]
    if visible:
        return visible

    return [
        o
        for o in scene.objects
        if o.type == "MESH" and not _is_excluded_auto_mesh(o)
    ]


def _combined_world_aabb(
    objs: list[bpy.types.Object],
) -> tuple[Vector, Vector, list[Vector]]:
    """Compute combined world AABB min, max, and 8 corner Vectors."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mins = Vector((float("inf"), float("inf"), float("inf")))
    maxs = Vector((float("-inf"), float("-inf"), float("-inf")))

    for obj in objs:
        eval_obj = obj.evaluated_get(depsgraph)
        mw = eval_obj.matrix_world
        for corner in eval_obj.bound_box:
            wp = mw @ Vector(corner)
            if math.isfinite(wp.x) and math.isfinite(wp.y) and math.isfinite(wp.z):
                mins.x = min(mins.x, wp.x)
                mins.y = min(mins.y, wp.y)
                mins.z = min(mins.z, wp.z)
                maxs.x = max(maxs.x, wp.x)
                maxs.y = max(maxs.y, wp.y)
                maxs.z = max(maxs.z, wp.z)

    if not math.isfinite(mins.x):
        mins = Vector((-0.5, -0.5, 0.0))
        maxs = Vector((0.5, 0.5, 1.0))

    # Pad zero-thickness dimensions slightly so camera framing stays non-degenerate
    for axis in range(3):
        if maxs[axis] - mins[axis] < 1e-4:
            mid = (mins[axis] + maxs[axis]) * 0.5
            mins[axis] = mid - 5e-4
            maxs[axis] = mid + 5e-4

    corners = [
        Vector((x, y, z))
        for x in (mins.x, maxs.x)
        for y in (mins.y, maxs.y)
        for z in (mins.z, maxs.z)
    ]
    return mins, maxs, corners


def _select_primary_eevee_engine(scene: bpy.types.Scene) -> str:
    enum_items = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
    ver = getattr(bpy.app, "version", (4, 3, 0))
    if ver >= (5, 0, 0):
        candidates = ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT")
    elif ver >= (4, 2, 0):
        candidates = ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE")
    else:
        candidates = ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT")

    for eng in candidates:
        if eng in enum_items:
            return eng
    return "CYCLES"


def _configure_render_engine(
    scene: bpy.types.Scene,
    engine: str,
    res_x: int,
    res_y: int,
    samples: int,
    use_gpu: bool = False,
    use_raytracing: bool = False,
    ao_samples: int = 6,
) -> str:
    scene.render.engine = engine
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = False

    if engine in {"BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"}:
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = samples
        if hasattr(scene.eevee, "use_shadows"):
            scene.eevee.use_shadows = True
        if hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = use_raytracing
        ao_obj = getattr(scene.eevee, "ao", None)
        if ao_obj is not None and hasattr(ao_obj, "samples"):
            ao_obj.samples = ao_samples
        elif hasattr(scene.eevee, "gtao_samples"):
            scene.eevee.gtao_samples = ao_samples
    elif engine == "CYCLES":
        scene.cycles.samples = max(1, samples)
        if hasattr(scene.cycles, "use_adaptive_sampling"):
            scene.cycles.use_adaptive_sampling = True
        if hasattr(scene.cycles, "use_denoising"):
            scene.cycles.use_denoising = True
        device = "CPU"
        if use_gpu and os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
            try:
                prefs = bpy.context.preferences.addons["cycles"].preferences
                for compute_type in ("OPTIX", "CUDA"):
                    prefs.compute_device_type = compute_type
                    prefs.get_devices()
                    if any(d.type == compute_type for d in prefs.devices):
                        for d in prefs.devices:
                            d.use = d.type == compute_type
                        device = "GPU"
                        break
            except Exception:
                device = "CPU"
        scene.cycles.device = device

    if hasattr(scene, "display_settings") and hasattr(scene.display_settings, "display_device"):
        try:
            scene.display_settings.display_device = "sRGB"
        except TypeError:
            pass
    try:
        scene.view_settings.view_transform = "AgX"
        try:
            scene.view_settings.look = "AgX - Medium High Contrast"
        except TypeError:
            scene.view_settings.look = "None"
    except TypeError:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    if hasattr(scene.view_settings, "gamma"):
        scene.view_settings.gamma = 1.0
    return engine


def _create_studio_world() -> bpy.types.World:
    world = bpy.data.worlds.new("_HarnessStudioWorld")
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    # Neutral mid-gray linear background (~0.18 linear -> ~0.46 sRGB)
    bg.inputs["Color"].default_value = (0.18, 0.18, 0.18, 1.0)
    bg.inputs["Strength"].default_value = 0.85
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return world


def _create_three_point_lights(
    rig_col: bpy.types.Collection,
    center: Vector,
    diag: float,
) -> list[bpy.types.Object]:
    scale = max(0.1, diag)
    # Power scales roughly with r^2 so small & large assets receive balanced exposure
    energy_scale = scale * scale
    specs = [
        (
            "_HarnessKeyLight",
            Vector((0.85 * scale, -1.15 * scale, 0.75 * scale)),
            0.9 * scale,
            0.9 * scale,
            95.0 * energy_scale,
            (1.0, 0.97, 0.94),
        ),
        (
            "_HarnessFillLight",
            Vector((-1.10 * scale, -0.95 * scale, 0.25 * scale)),
            1.2 * scale,
            1.0 * scale,
            45.0 * energy_scale,
            (0.88, 0.93, 1.0),
        ),
        (
            "_HarnessRimLight",
            Vector((-0.45 * scale, 1.20 * scale, 0.85 * scale)),
            0.9 * scale,
            0.8 * scale,
            110.0 * energy_scale,
            (0.96, 0.98, 1.0),
        ),
    ]

    lights: list[bpy.types.Object] = []
    for name, offset, sx, sy, energy, color in specs:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.shape = "RECTANGLE"
        ldata.size = sx
        ldata.size_y = sy
        ldata.energy = energy
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        rig_col.objects.link(lobj)
        pos = center + offset
        lobj.location = pos
        lobj.rotation_euler = (center - pos).to_track_quat("-Z", "Y").to_euler()
        lights.append(lobj)
    return lights


def _build_wireframe_materials() -> tuple[bpy.types.Material, bpy.types.Material]:
    clay = bpy.data.materials.new("_HarnessClayMat")
    if hasattr(clay, "use_nodes"):
        clay.use_nodes = True
    bsdf = next(n for n in clay.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (0.72, 0.74, 0.78, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35

    wire = bpy.data.materials.new("_HarnessWireMat")
    if hasattr(wire, "use_nodes"):
        wire.use_nodes = True
    wbsdf = next(n for n in wire.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    wbsdf.inputs["Base Color"].default_value = (0.02, 0.025, 0.035, 1.0)
    wbsdf.inputs["Roughness"].default_value = 0.90
    if "Specular IOR Level" in wbsdf.inputs:
        wbsdf.inputs["Specular IOR Level"].default_value = 0.05
    return clay, wire


def _macro_target_box(
    bmin: Vector,
    bmax: Vector,
) -> tuple[Vector, list[Vector], float]:
    """Compute a close-up upper/focal AABB (Head bone if rigged, else upper 38%)."""
    span = bmax - bmin
    total_h = max(0.05, span.z)
    center_xy = Vector(((bmin.x + bmax.x) * 0.5, (bmin.y + bmax.y) * 0.5, 0.0))

    for obj in bpy.context.scene.objects:
        if obj.type == "ARMATURE" and not obj.hide_render:
            for bone_name in ("Head", "head", "DEF-head", "mixamorig:Head"):
                pb = obj.pose.bones.get(bone_name)
                if pb is not None:
                    head_w = obj.matrix_world @ pb.head
                    tail_w = obj.matrix_world @ pb.tail
                    mid = (head_w + tail_w) * 0.5
                    half = max(0.12, (tail_w - head_w).length * 0.85, total_h * 0.12)
                    m_min = Vector((mid.x - half, mid.y - half, mid.z - half))
                    m_max = Vector((mid.x + half, mid.y + half, mid.z + half))
                    corners = [
                        Vector((x, y, z))
                        for x in (m_min.x, m_max.x)
                        for y in (m_min.y, m_max.y)
                        for z in (m_min.z, m_max.z)
                    ]
                    return mid, corners, (m_max - m_min).length

    half_x = max(0.02, span.x * 0.38)
    half_y = max(0.02, span.y * 0.38)
    z_low = bmin.z + span.z * 0.62
    z_high = bmax.z
    if z_high - z_low < 0.02:
        z_mid = (bmin.z + bmax.z) * 0.5
        z_low = z_mid - 0.01
        z_high = z_mid + 0.01
    m_min = Vector((center_xy.x - half_x, center_xy.y - half_y, z_low))
    m_max = Vector((center_xy.x + half_x, center_xy.y + half_y, z_high))
    m_center = (m_min + m_max) * 0.5
    corners = [
        Vector((x, y, z))
        for x in (m_min.x, m_max.x)
        for y in (m_min.y, m_max.y)
        for z in (m_min.z, m_max.z)
    ]
    return m_center, corners, max(0.04, (m_max - m_min).length)


def _aim_and_fit_camera(
    cam_obj: bpy.types.Object,
    corners: list[Vector],
    center: Vector,
    view_dir: Vector,
    diag: float,
    margin_ratio: float,
) -> None:
    vdir = view_dir.normalized()
    cam_obj.location = center + vdir * max(1.0, diag * 2.0)
    cam_obj.rotation_euler = (-vdir).to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()

    depsgraph = bpy.context.evaluated_depsgraph_get()
    flat_coords = [c for corner in corners for c in (corner.x, corner.y, corner.z)]
    co, _ortho_scale = cam_obj.camera_fit_coords(depsgraph, flat_coords)

    # Pull back along the camera look axis by margin_ratio (default 12%)
    fit_dist = max(diag * 0.5, (co - center).dot(vdir))
    cam_obj.location = co + vdir * (fit_dist * max(0.0, margin_ratio))

    total_dist = (cam_obj.location - center).length
    cam_obj.data.clip_start = max(0.001, min(0.05, total_dist * 0.01))
    cam_obj.data.clip_end = max(100.0, total_dist + diag * 6.0)
    bpy.context.view_layer.update()


def _render_with_fallback(
    scene: bpy.types.Scene,
    out_path: Path,
    res_x: int,
    res_y: int,
    samples: int,
    use_gpu: bool,
    current_engine: str,
) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_path)
    try:
        bpy.ops.render.render(write_still=True)
        if out_path.is_file() and out_path.stat().st_size > 0:
            return current_engine
        raise RuntimeError("Rendered output file was missing or empty")
    except Exception:
        if current_engine != "CYCLES":
            _configure_render_engine(
                scene,
                "CYCLES",
                res_x,
                res_y,
                samples=min(16, max(8, samples)),
                use_gpu=use_gpu,
            )
            try:
                bpy.ops.render.render(write_still=True)
                if out_path.is_file() and out_path.stat().st_size > 0:
                    return "CYCLES"
            except Exception:
                scene.cycles.device = "CPU"
                bpy.ops.render.render(write_still=True)
                return "CYCLES"
        elif scene.cycles.device != "CPU":
            scene.cycles.device = "CPU"
            bpy.ops.render.render(write_still=True)
            return "CYCLES"
        raise


def handle_render_multiview(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Render 6 canonical views (+ optional wireframe hero view) of target mesh(es)."""
    opts = params or {}
    out_dir_raw = opts.get("out_dir")
    if not out_dir_raw:
        raise ValueError("out_dir is required")
    out_dir = Path(str(out_dir_raw)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    object_names: list[str] | None = opts.get("object_names")
    res_param = opts.get("resolution", 512)
    if isinstance(res_param, (list, tuple)) and len(res_param) == 2:
        res_x, res_y = int(res_param[0]), int(res_param[1])
    else:
        res_x = int(opts.get("width", res_param))
        res_y = int(opts.get("height", res_param))

    requested_views: list[str] = list(
        opts.get("views") or ["front", "back", "left", "right", "top", "hero_3q"]
    )
    include_wireframe = bool(opts.get("include_wireframe", True))
    if "wireframe" in requested_views:
        include_wireframe = True
        requested_views = [v for v in requested_views if v != "wireframe"]
    include_macro = bool(opts.get("include_macro", False))
    if "macro_detail" in requested_views:
        include_macro = True
        requested_views = [v for v in requested_views if v != "macro_detail"]
    wireframe_mode = str(opts.get("wireframe_mode", "wireframe_modifier"))
    samples = int(opts.get("samples", 24))
    use_raytracing = bool(opts.get("use_raytracing", False))
    ao_samples = int(opts.get("ao_samples", 6))
    margin_ratio = float(opts.get("margin_ratio", 0.12))
    prefix = str(opts.get("prefix", ""))
    use_gpu = bool(opts.get("use_gpu", False))

    scene = bpy.context.scene
    active = bpy.context.view_layer.objects.active
    if active is not None and active.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError:
            pass

    objs = _collect_target_meshes(object_names)
    if not objs:
        raise ValueError("No target mesh objects found to render")

    bmin, bmax, corners = _combined_world_aabb(objs)
    center = (bmin + bmax) * 0.5
    diag = max(0.05, (bmax - bmin).length)

    # Save existing scene state
    orig_engine = scene.render.engine
    orig_res = (
        scene.render.resolution_x,
        scene.render.resolution_y,
        scene.render.resolution_percentage,
    )
    orig_filepath = scene.render.filepath
    orig_fmt = scene.render.image_settings.file_format
    orig_cm = scene.render.image_settings.color_mode
    orig_film = scene.render.film_transparent
    orig_vt = scene.view_settings.view_transform
    orig_look = scene.view_settings.look
    orig_exp = scene.view_settings.exposure
    orig_gamma = getattr(scene.view_settings, "gamma", 1.0)
    orig_display_dev = (
        scene.display_settings.display_device
        if hasattr(scene, "display_settings")
        else None
    )
    orig_cam = scene.camera
    orig_world = scene.world
    orig_freestyle = getattr(scene.render, "use_freestyle", False)
    orig_eevee_taa = getattr(scene.eevee, "taa_render_samples", None) if hasattr(scene, "eevee") else None
    orig_eevee_rt = getattr(scene.eevee, "use_raytracing", None) if hasattr(scene, "eevee") else None
    orig_eevee_ao_samples = (
        getattr(scene.eevee.ao, "samples", None)
        if hasattr(scene, "eevee") and hasattr(scene.eevee, "ao")
        else getattr(scene.eevee, "gtao_samples", None) if hasattr(scene, "eevee") else None
    )
    orig_cycles_samples = getattr(scene.cycles, "samples", 128) if hasattr(scene, "cycles") else None
    orig_cycles_device = getattr(scene.cycles, "device", "CPU") if hasattr(scene, "cycles") else None
    orig_cycles_denoise = (
        getattr(scene.cycles, "use_denoising", True) if hasattr(scene, "cycles") else None
    )

    hidden_lights: list[tuple[bpy.types.Object, bool]] = []
    for obj in scene.objects:
        if obj.type == "LIGHT" and not obj.hide_render:
            hidden_lights.append((obj, obj.hide_render))
            obj.hide_render = True

    orig_mesh_hide: list[tuple[bpy.types.Object, bool]] = [(o, o.hide_render) for o in objs]

    rig_col = bpy.data.collections.new("_HarnessRenderRig")
    scene.collection.children.link(rig_col)
    studio_world = _create_studio_world()
    scene.world = studio_world
    _create_three_point_lights(rig_col, center, diag)

    cam_data = bpy.data.cameras.new("_HarnessCam")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = max(0.001, diag * 0.001)
    cam_data.clip_end = max(100.0, diag * 50.0)
    cam_obj = bpy.data.objects.new("_HarnessCam", cam_data)
    rig_col.objects.link(cam_obj)
    scene.camera = cam_obj

    wire_objs: list[bpy.types.Object] = []
    clay_mat: bpy.types.Material | None = None
    wire_mat: bpy.types.Material | None = None

    try:
        engine = _select_primary_eevee_engine(scene)
        engine = _configure_render_engine(
            scene,
            engine,
            res_x,
            res_y,
            samples=samples,
            use_gpu=use_gpu,
            use_raytracing=use_raytracing,
            ao_samples=ao_samples,
        )

        rendered_views: dict[str, str] = {}
        for view_name in requested_views:
            if view_name not in _CANONICAL_VIEWS:
                raise ValueError(f"Unknown view '{view_name}'; expected one of {sorted(_CANONICAL_VIEWS)}")
            _aim_and_fit_camera(
                cam_obj, corners, center, _CANONICAL_VIEWS[view_name], diag, margin_ratio
            )
            out_file = out_dir / f"{prefix}{view_name}.png"
            engine = _render_with_fallback(
                scene, out_file, res_x, res_y, samples, use_gpu, engine
            )
            rendered_views[view_name] = str(out_file)

        if include_macro:
            m_center, m_corners, m_diag = _macro_target_box(bmin, bmax)
            prev_lens = cam_data.lens
            cam_data.lens = 75.0
            try:
                _aim_and_fit_camera(
                    cam_obj,
                    m_corners,
                    m_center,
                    Vector((0.28, -0.94, 0.18)),
                    m_diag,
                    min(0.08, margin_ratio),
                )
                macro_file = out_dir / f"{prefix}macro_detail.png"
                engine = _render_with_fallback(
                    scene, macro_file, res_x, res_y, samples, use_gpu, engine
                )
                rendered_views["macro_detail"] = str(macro_file)
            finally:
                cam_data.lens = prev_lens

        if include_wireframe:
            _aim_and_fit_camera(
                cam_obj, corners, center, _CANONICAL_VIEWS["hero_3q"], diag, margin_ratio
            )
            wire_file = out_dir / f"{prefix}wireframe.png"

            if wireframe_mode == "freestyle" and hasattr(scene.render, "use_freestyle"):
                scene.render.use_freestyle = True
                view_layer = bpy.context.view_layer
                if view_layer.freestyle_settings.linesets:
                    ls = view_layer.freestyle_settings.linesets[0]
                else:
                    ls = view_layer.freestyle_settings.linesets.new("_HarnessWireLS")
                ls.select_edge_mark = True
                ls.select_crease = True
                ls.select_silhouette = True
                ls.select_border = True
                engine = _render_with_fallback(
                    scene, wire_file, res_x, res_y, samples, use_gpu, engine
                )
            else:
                clay_mat, wire_mat = _build_wireframe_materials()
                depsgraph = bpy.context.evaluated_depsgraph_get()
                for mobj in objs:
                    mobj.hide_render = True
                    eval_obj = mobj.evaluated_get(depsgraph)
                    mesh_copy = bpy.data.meshes.new_from_object(eval_obj)
                    mesh_copy.materials.clear()
                    mesh_copy.materials.append(clay_mat)
                    mesh_copy.materials.append(wire_mat)
                    wobj = bpy.data.objects.new(f"_HarnessWire_{mobj.name}", mesh_copy)
                    wobj.matrix_world = mobj.matrix_world.copy()
                    rig_col.objects.link(wobj)
                    wire_objs.append(wobj)

                    wmod = wobj.modifiers.new("_HarnessWireframe", "WIREFRAME")
                    wmod.thickness = max(0.0004, diag * 0.0012)
                    wmod.use_replace = False
                    wmod.material_offset = 1
                    wmod.use_even_offset = True

                bpy.context.view_layer.update()
                engine = _render_with_fallback(
                    scene, wire_file, res_x, res_y, samples, use_gpu, engine
                )
                for mobj, prev_hide in orig_mesh_hide:
                    mobj.hide_render = prev_hide

            rendered_views["wireframe"] = str(wire_file)

        return {
            "views": rendered_views,
            "engine_used": engine,
            "resolution": [res_x, res_y],
            "bbox_min": [round(bmin.x, 6), round(bmin.y, 6), round(bmin.z, 6)],
            "bbox_max": [round(bmax.x, 6), round(bmax.y, 6), round(bmax.z, 6)],
        }
    finally:
        for mobj, prev_hide in orig_mesh_hide:
            try:
                mobj.hide_render = prev_hide
            except ReferenceError:
                pass
        for obj, prev_hide in hidden_lights:
            try:
                obj.hide_render = prev_hide
            except ReferenceError:
                pass
        for wobj in wire_objs:
            try:
                mdata = wobj.data
                bpy.data.objects.remove(wobj, do_unlink=True)
                if mdata and mdata.users == 0:
                    bpy.data.meshes.remove(mdata)
            except ReferenceError:
                pass
        for obj in list(rig_col.objects):
            try:
                data = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                if data and getattr(data, "users", 0) == 0:
                    if isinstance(data, bpy.types.Camera):
                        bpy.data.cameras.remove(data)
                    elif isinstance(data, bpy.types.Light):
                        bpy.data.lights.remove(data)
            except ReferenceError:
                pass
        try:
            scene.collection.children.unlink(rig_col)
            bpy.data.collections.remove(rig_col)
        except Exception:
            pass
        for mat in (clay_mat, wire_mat):
            if mat is not None and mat.users == 0:
                bpy.data.materials.remove(mat)

        scene.world = orig_world
        try:
            if studio_world.users == 0:
                bpy.data.worlds.remove(studio_world)
        except ReferenceError:
            pass
        scene.camera = orig_cam
        scene.render.engine = orig_engine
        (
            scene.render.resolution_x,
            scene.render.resolution_y,
            scene.render.resolution_percentage,
        ) = orig_res
        scene.render.filepath = orig_filepath
        scene.render.image_settings.file_format = orig_fmt
        scene.render.image_settings.color_mode = orig_cm
        scene.render.film_transparent = orig_film
        scene.view_settings.view_transform = orig_vt
        scene.view_settings.look = orig_look
        scene.view_settings.exposure = orig_exp
        if hasattr(scene.view_settings, "gamma"):
            scene.view_settings.gamma = orig_gamma
        if orig_display_dev is not None and hasattr(scene, "display_settings"):
            scene.display_settings.display_device = orig_display_dev
        if hasattr(scene, "eevee"):
            if orig_eevee_taa is not None and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = orig_eevee_taa
            if orig_eevee_rt is not None and hasattr(scene.eevee, "use_raytracing"):
                scene.eevee.use_raytracing = orig_eevee_rt
            if orig_eevee_ao_samples is not None:
                if hasattr(scene.eevee, "ao") and hasattr(scene.eevee.ao, "samples"):
                    scene.eevee.ao.samples = orig_eevee_ao_samples
                elif hasattr(scene.eevee, "gtao_samples"):
                    scene.eevee.gtao_samples = orig_eevee_ao_samples
        if hasattr(scene.render, "use_freestyle"):
            scene.render.use_freestyle = orig_freestyle
        if hasattr(scene, "cycles"):
            if orig_cycles_samples is not None:
                scene.cycles.samples = orig_cycles_samples
            if orig_cycles_device is not None:
                scene.cycles.device = orig_cycles_device
            if orig_cycles_denoise is not None and hasattr(scene.cycles, "use_denoising"):
                scene.cycles.use_denoising = orig_cycles_denoise


def _write_rgba_png_pure_python(filepath: Path, width: int, height: int, rgba_bytes: bytes) -> None:
    """Write an RGBA8 PNG file using stdlib zlib/struct (zero external deps)."""
    stride = width * 4
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        start = y * stride
        raw_rows.extend(rgba_bytes[start : start + stride])

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    png = b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", ihdr),
            _chunk(b"IDAT", idat),
            _chunk(b"IEND", b""),
        ]
    )
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_bytes(png)


def _draw_line_rgba(
    buf: bytearray,
    width: int,
    height: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int, int],
) -> None:
    dx = abs(x1 - x0)
    sx = 1 if x0 < x1 else -1
    dy = -abs(y1 - y0)
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    r, g, b, a = color
    while True:
        if 0 <= x0 < width and 0 <= y0 < height:
            idx = (y0 * width + x0) * 4
            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b
            buf[idx + 3] = a
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def _fill_tri_rgba(
    buf: bytearray,
    width: int,
    height: int,
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    fill_rgb: tuple[int, int, int],
    alpha: float,
) -> None:
    min_x = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
    max_x = min(width - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
    min_y = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
    max_y = min(height - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
    if min_x > max_x or min_y > max_y:
        return

    denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
    if abs(denom) < 1e-9:
        return
    inv_denom = 1.0 / denom
    inv_a = 1.0 - alpha
    fr, fg, fb = fill_rgb

    for y in range(min_y, max_y + 1):
        py = y + 0.5
        for x in range(min_x, max_x + 1):
            px = x + 0.5
            w0 = ((p1[1] - p2[1]) * (px - p2[0]) + (p2[0] - p1[0]) * (py - p2[1])) * inv_denom
            w1 = ((p2[1] - p0[1]) * (px - p2[0]) + (p0[0] - p2[0]) * (py - p2[1])) * inv_denom
            w2 = 1.0 - w0 - w1
            if w0 >= 0.0 and w1 >= 0.0 and w2 >= 0.0:
                idx = (y * width + x) * 4
                buf[idx] = int(buf[idx] * inv_a + fr * alpha)
                buf[idx + 1] = int(buf[idx + 1] * inv_a + fg * alpha)
                buf[idx + 2] = int(buf[idx + 2] * inv_a + fb * alpha)
                buf[idx + 3] = 255


def _export_uv_layout_fallback(
    objs: list[bpy.types.Object],
    out_file: Path,
    size_x: int,
    size_y: int,
    opacity: float,
) -> None:
    """Pure-Python / Pillow fallback rasterizer for UV layout PNG export."""
    polygons_uv: list[list[tuple[float, float]]] = []
    for obj in objs:
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            for face in bm.faces:
                pts = [(loop[uv_layer].uv.x, loop[uv_layer].uv.y) for loop in face.loops]
                if len(pts) >= 3:
                    polygons_uv.append(pts)
        finally:
            bm.free()

    try:
        from PIL import Image, ImageDraw  # type: ignore

        img = Image.new("RGBA", (size_x, size_y), (22, 24, 30, 255))
        draw = ImageDraw.Draw(img, "RGBA")
        # Subtle quadrant grid
        for frac in (0.25, 0.5, 0.75):
            gx = int(frac * (size_x - 1))
            gy = int(frac * (size_y - 1))
            draw.line([(gx, 0), (gx, size_y - 1)], fill=(42, 46, 56, 255), width=1)
            draw.line([(0, gy), (size_x - 1, gy)], fill=(42, 46, 56, 255), width=1)
        draw.rectangle([(0, 0), (size_x - 1, size_y - 1)], outline=(90, 96, 112, 255), width=2)

        fill_alpha = max(16, min(220, int(opacity * 255)))
        for pts in polygons_uv:
            px_pts = [
                (u * (size_x - 1), (1.0 - v) * (size_y - 1)) for u, v in pts
            ]
            draw.polygon(px_pts, fill=(90, 175, 255, fill_alpha), outline=(225, 240, 255, 255))

        out_file.parent.mkdir(parents=True, exist_ok=True)
        img.save(str(out_file), format="PNG")
        return
    except ImportError:
        pass

    # Pure-Python stdlib RGBA fallback when Pillow is absent in Blender's Python
    buf = bytearray([22, 24, 30, 255] * (size_x * size_y))
    for frac in (0.25, 0.5, 0.75):
        gx = int(frac * (size_x - 1))
        gy = int(frac * (size_y - 1))
        _draw_line_rgba(buf, size_x, size_y, gx, 0, gx, size_y - 1, (42, 46, 56, 255))
        _draw_line_rgba(buf, size_x, size_y, 0, gy, size_x - 1, gy, (42, 46, 56, 255))

    fill_alpha = max(0.08, min(0.85, opacity))
    for pts in polygons_uv:
        px_pts = [(u * (size_x - 1), (1.0 - v) * (size_y - 1)) for u, v in pts]
        for i in range(1, len(px_pts) - 1):
            _fill_tri_rgba(
                buf,
                size_x,
                size_y,
                px_pts[0],
                px_pts[i],
                px_pts[i + 1],
                (90, 175, 255),
                fill_alpha,
            )
        for i in range(len(px_pts)):
            a = px_pts[i]
            b = px_pts[(i + 1) % len(px_pts)]
            _draw_line_rgba(
                buf,
                size_x,
                size_y,
                int(round(a[0])),
                int(round(a[1])),
                int(round(b[0])),
                int(round(b[1])),
                (225, 240, 255, 255),
            )

    _write_rgba_png_pure_python(out_file, size_x, size_y, bytes(buf))


def handle_export_uv_layout(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Export UV layout PNG via bpy.ops.uv.export_layout with pure-Python/Pillow fallback."""
    opts = params or {}
    out_path_raw = opts.get("out_path")
    if not out_path_raw:
        raise ValueError("out_path is required")
    out_file = Path(str(out_path_raw)).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    object_names: list[str] | None = opts.get("object_names")
    if not object_names and opts.get("object_name"):
        object_names = [str(opts["object_name"])]

    size_param = opts.get("size", 1024)
    if isinstance(size_param, (list, tuple)) and len(size_param) == 2:
        size_x, size_y = int(size_param[0]), int(size_param[1])
    else:
        size_x = size_y = int(size_param)
    opacity = float(opts.get("opacity", 0.25))
    export_all = bool(opts.get("export_all", True))

    objs = _collect_target_meshes(object_names)
    if not objs:
        raise ValueError("No target mesh objects found for UV layout export")
    if not any(len(o.data.uv_layers) > 0 for o in objs):
        raise ValueError("Target mesh object(s) have no UV maps")

    view_layer = bpy.context.view_layer
    prev_selected = [o for o in view_layer.objects if o.select_get()]
    prev_active = view_layer.objects.active
    prev_mode = prev_active.mode if prev_active is not None else None

    if prev_active is not None and prev_active.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError:
            pass

    method = "bpy_ops"
    try:
        for o in view_layer.objects:
            o.select_set(False)
        for o in objs:
            o.select_set(True)
        primary_obj = next((o for o in objs if len(o.data.uv_layers) > 0), objs[0])
        view_layer.objects.active = primary_obj

        override_kwargs: dict[str, Any] = {
            "scene": bpy.context.scene,
            "view_layer": view_layer,
            "active_object": primary_obj,
            "object": primary_obj,
            "selected_objects": objs,
            "selected_editable_objects": objs,
        }
        window = getattr(bpy.context, "window", None)
        if window is not None:
            override_kwargs["window"] = window

        with bpy.context.temp_override(**override_kwargs):
            bpy.ops.uv.export_layout(
                filepath=str(out_file),
                export_all=export_all,
                mode="PNG",
                size=(size_x, size_y),
                opacity=opacity,
                check_existing=False,
            )

        if not (out_file.is_file() and out_file.stat().st_size > 0):
            raise RuntimeError("uv.export_layout produced no output file")
    except Exception:
        method = "fallback_raster"
        _export_uv_layout_fallback(objs, out_file, size_x, size_y, opacity)
    finally:
        try:
            for o in view_layer.objects:
                o.select_set(o in prev_selected)
            view_layer.objects.active = prev_active
            if prev_active is not None and prev_mode and prev_mode != "OBJECT":
                bpy.ops.object.mode_set(mode=prev_mode)
        except Exception:
            pass

    return {
        "uv_layout_path": str(out_file),
        "method": method,
        "size": [size_x, size_y],
    }


HANDLERS = {
    "render_multiview": handle_render_multiview,
    "export_uv_layout": handle_export_uv_layout,
}
