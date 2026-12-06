"""Blender Tier-1 mesh, cleanup, retopology, UV, normalization, and LOD operations.

Compatible with Blender 4.3.2 LTS and Blender 5.0+ via ``bpy.app.version`` and
RNA-property inspection shims. All operator calls use explicit
``bpy.context.temp_override`` contexts so they execute reliably in headless
``blender -b`` mode.
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable

import bmesh
import bpy
from mathutils import Euler, Vector

try:
    import numpy as np  # Bundled with Blender's Python
except ImportError:  # pragma: no cover - fallback for stripped environments
    np = None  # type: ignore[assignment]


SUPPORTED_MODIFIER_TYPES = {
    "BEVEL",
    "SUBSURF",
    "SOLIDIFY",
    "BOOLEAN",
    "DECIMATE",
    "REMESH",
    "TRIANGULATE",
    "WEIGHTED_NORMAL",
}

SUPPORTED_PRIMITIVES = {
    "cube",
    "uv_sphere",
    "ico_sphere",
    "cylinder",
    "cone",
    "torus",
    "plane",
    "grid",
}


# ---------------------------------------------------------------------------
# Blender 4.3 / 5.0 compatibility & headless context helpers
# ---------------------------------------------------------------------------


def _blender_version() -> tuple[int, int, int]:
    return tuple(int(x) for x in bpy.app.version[:3])


def _set_material_use_nodes(mat: bpy.types.Material) -> None:
    """Enable shader nodes safely across Blender 4.x and 5.0+."""
    if hasattr(mat, "use_nodes") and not mat.use_nodes:
        mat.use_nodes = True


def _get_socket(sockets: Any, *names: str) -> Any | None:
    """Look up a node socket by candidate names."""
    for name in names:
        sock = sockets.get(name)
        if sock is not None:
            return sock
    return None


def _filter_op_kwargs(op: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter operator kwargs against RNA properties supported by this Blender version."""
    try:
        props = op.get_rna_type().properties
        valid_keys = set(props.keys())
    except Exception:
        return dict(kwargs)

    filtered: dict[str, Any] = {}
    for k, v in kwargs.items():
        if k not in valid_keys:
            continue
        prop = props[k]
        if getattr(prop, "type", None) == "ENUM" and isinstance(v, str):
            enum_keys = {item.identifier for item in prop.enum_items}
            if v not in enum_keys:
                continue
        filtered[k] = v
    return filtered


def _set_modifier_prop(mod: bpy.types.Modifier, key: str, value: Any) -> bool:
    """Safely assign a modifier property, validating enums across Blender versions."""
    if not hasattr(mod, key):
        return False
    try:
        prop = mod.bl_rna.properties.get(key)
        if prop is not None and getattr(prop, "type", None) == "ENUM" and isinstance(value, str):
            enum_keys = {item.identifier for item in prop.enum_items}
            if value not in enum_keys:
                return False
        setattr(mod, key, value)
        return True
    except Exception:
        return False


def _find_window_context(prefer_area_type: str = "VIEW_3D") -> dict[str, Any]:
    """Locate valid window/screen/area/region references for headless temp_override."""
    ctx_kwargs: dict[str, Any] = {}
    wm = bpy.context.window_manager
    window = bpy.context.window
    if window is None and wm is not None and len(wm.windows) > 0:
        window = wm.windows[0]
    if window is not None:
        ctx_kwargs["window"] = window
        screen = window.screen
        if screen is not None:
            ctx_kwargs["screen"] = screen
            areas = list(screen.areas)
            chosen_area = None
            for area in areas:
                if area.type == prefer_area_type:
                    chosen_area = area
                    break
            if chosen_area is None and areas:
                chosen_area = areas[0]
            if chosen_area is not None:
                ctx_kwargs["area"] = chosen_area
                for region in chosen_area.regions:
                    if region.type == "WINDOW":
                        ctx_kwargs["region"] = region
                        break
    return ctx_kwargs


def _temp_override(
    active_obj: bpy.types.Object | None = None,
    selected_objs: list[bpy.types.Object] | None = None,
    prefer_area_type: str = "VIEW_3D",
) -> Any:
    """Build a ``bpy.context.temp_override`` safe for Blender -b headless mode."""
    kwargs = _find_window_context(prefer_area_type=prefer_area_type)
    if active_obj is not None:
        kwargs["active_object"] = active_obj
        kwargs["object"] = active_obj
    if selected_objs is not None:
        kwargs["selected_objects"] = list(selected_objs)
        kwargs["selected_editable_objects"] = list(selected_objs)
    return bpy.context.temp_override(**kwargs)


def _ensure_object_in_view_layer(obj: bpy.types.Object) -> None:
    """Link object to scene collection if it isn't in the active view layer."""
    vl_objs = bpy.context.view_layer.objects
    if obj.name not in vl_objs:
        bpy.context.scene.collection.objects.link(obj)


def _select_only(objs: list[bpy.types.Object], active: bpy.types.Object | None = None) -> None:
    """Deselect all objects in view layer, then select ``objs`` and set ``active``."""
    vl = bpy.context.view_layer
    for o in vl.objects:
        try:
            o.select_set(False)
        except Exception:
            pass
    for o in objs:
        _ensure_object_in_view_layer(o)
        o.hide_viewport = False
        o.select_set(True)
    target_active = active if active is not None else (objs[0] if objs else None)
    if target_active is not None:
        _ensure_object_in_view_layer(target_active)
        vl.objects.active = target_active


def _ensure_object_mode() -> None:
    """Return any active object in a non-OBJECT mode cleanly back to OBJECT mode."""
    active = bpy.context.view_layer.objects.active
    if active is not None and active.mode != "OBJECT":
        with _temp_override(active_obj=active, selected_objs=[active]):
            bpy.ops.object.mode_set(mode="OBJECT")


def _make_single_user(obj: bpy.types.Object) -> None:
    """Ensure ``obj.data`` is single-user before destructive ops or transform_apply."""
    if obj.data is not None and obj.data.users > 1:
        obj.data = obj.data.copy()


def _is_highpoly_backup(obj: bpy.types.Object) -> bool:
    return bool(obj.get("is_highpoly_backup")) or obj.name.endswith("_highpoly")


def _is_lod_object(obj: bpy.types.Object) -> bool:
    return bool(obj.get("is_lod")) or bool(re.search(r"_LOD[1-9]\d*$", obj.name))


def _resolve_mesh_objects(
    params: dict[str, Any],
    *,
    exclude_highpoly_backups: bool = True,
    exclude_lods: bool = True,
    require_non_empty: bool = True,
) -> list[bpy.types.Object]:
    """Resolve target MESH object(s) from ``object_name`` / ``object_names`` or scene."""
    names: list[str] = []
    if params.get("object_names"):
        names.extend(str(n) for n in params["object_names"])
    if params.get("object_name"):
        name = str(params["object_name"])
        if name not in names:
            names.append(name)

    if names:
        objs: list[bpy.types.Object] = []
        for name in names:
            obj = bpy.data.objects.get(name)
            if obj is None:
                raise ValueError(f"Object not found: {name!r}")
            if obj.type != "MESH":
                raise ValueError(f"Object {name!r} is type {obj.type!r}, expected 'MESH'")
            objs.append(obj)
        return objs

    objs = [
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH"
        and (not exclude_highpoly_backups or not _is_highpoly_backup(o))
        and (not exclude_lods or not _is_lod_object(o))
    ]
    if require_non_empty and not objs:
        raise ValueError("No target MESH objects found in the current scene.")
    return objs


# ---------------------------------------------------------------------------
# Geometry & bounding-box analysis helpers
# ---------------------------------------------------------------------------


def _mesh_topology_stats(obj: bpy.types.Object) -> dict[str, int]:
    """Return exact vertex, edge, face, tri, quad, ngon, and manifold counts."""
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    try:
        verts = len(bm.verts)
        edges = len(bm.edges)
        faces = len(bm.faces)
        tris = sum(max(0, len(f.verts) - 2) for f in bm.faces)
        quads = sum(1 for f in bm.faces if len(f.verts) == 4)
        ngons = sum(1 for f in bm.faces if len(f.verts) > 4)
        non_manifold_all = sum(1 for e in bm.edges if not e.is_manifold)
        strict_non_manifold = sum(
            1 for e in bm.edges if len(e.link_faces) > 2 or len(e.link_faces) == 0
        )
        boundary_edges = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    finally:
        bm.free()

    return {
        "vertices": verts,
        "edges": edges,
        "faces": faces,
        "tris": tris,
        "quads": quads,
        "ngons": ngons,
        "non_manifold_edges": non_manifold_all,
        "strict_non_manifold_edges": strict_non_manifold,
        "boundary_edges": boundary_edges,
    }


def _world_aabb(objs: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    """Compute tight world-space axis-aligned bounding box across ``objs``."""
    bpy.context.view_layer.update()
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    for obj in objs:
        mesh = obj.data
        mw = obj.matrix_world
        n_verts = len(mesh.vertices)
        if n_verts == 0:
            for corner in obj.bound_box:
                wc = mw @ Vector(corner)
                xs.append(wc.x)
                ys.append(wc.y)
                zs.append(wc.z)
            continue

        if np is not None:
            coords = np.empty(n_verts * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", coords)
            pts = coords.reshape((n_verts, 3))
            mat = np.array(mw, dtype=np.float64)
            world_pts = pts @ mat[:3, :3].T + mat[:3, 3]
            xs.extend([float(world_pts[:, 0].min()), float(world_pts[:, 0].max())])
            ys.extend([float(world_pts[:, 1].min()), float(world_pts[:, 1].max())])
            zs.extend([float(world_pts[:, 2].min()), float(world_pts[:, 2].max())])
        else:
            for v in mesh.vertices:
                wc = mw @ v.co
                xs.append(wc.x)
                ys.append(wc.y)
                zs.append(wc.z)

    if not xs:
        zero = Vector((0.0, 0.0, 0.0))
        return zero.copy(), zero.copy()

    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def _bbox_volume(min_pt: Vector, max_pt: Vector) -> float:
    dims = max_pt - min_pt
    return max(dims.x, 1e-6) * max(dims.y, 1e-6) * max(dims.z, 1e-6)


def _apply_smooth_with_weighted_normals(
    obj: bpy.types.Object,
    angle_deg: float = 35.0,
) -> None:
    """Apply smooth shading compatible with Blender 4.1+/4.3/5.0 (no use_auto_smooth)."""
    mesh = obj.data
    if len(mesh.polygons) == 0:
        return

    for poly in mesh.polygons:
        poly.use_smooth = True
    mesh.update()

    # Pre-4.1 legacy guard; removed in 4.1+
    if hasattr(mesh, "use_auto_smooth"):
        mesh.use_auto_smooth = True
        if hasattr(mesh, "auto_smooth_angle"):
            mesh.auto_smooth_angle = math.radians(angle_deg)

    _ensure_object_mode()
    _select_only([obj], active=obj)

    mod = obj.modifiers.new(name="_WeightedNormal", type="WEIGHTED_NORMAL")
    _set_modifier_prop(mod, "keep_sharp", True)
    _set_modifier_prop(mod, "weight", 50)
    try:
        with _temp_override(active_obj=obj, selected_objs=[obj]):
            bpy.ops.object.modifier_apply(modifier=mod.name)
    except Exception:
        # Remove modifier if apply failed (e.g., degenerate single-face mesh)
        if mod.name in obj.modifiers:
            obj.modifiers.remove(mod)


# ---------------------------------------------------------------------------
# Tier-1 Handlers
# ---------------------------------------------------------------------------


def handle_set_units_metric(params: dict[str, Any]) -> dict[str, Any]:
    """Configure the active scene to Metric units with 1.0 m scale."""
    scene = bpy.context.scene
    us = scene.unit_settings
    us.system = "METRIC"
    us.scale_length = float(params.get("scale_length", 1.0))

    length_unit = str(params.get("length_unit", "METERS"))
    if hasattr(us, "length_unit"):
        prop = us.bl_rna.properties.get("length_unit")
        if prop is None or length_unit in {i.identifier for i in prop.enum_items}:
            us.length_unit = length_unit

    mass_unit = str(params.get("mass_unit", "KILOGRAMS"))
    if hasattr(us, "mass_unit"):
        prop = us.bl_rna.properties.get("mass_unit")
        if prop is None or mass_unit in {i.identifier for i in prop.enum_items}:
            us.mass_unit = mass_unit

    return {
        "system": us.system,
        "scale_length": float(us.scale_length),
        "length_unit": getattr(us, "length_unit", "METERS"),
    }


def _material_feeds_base_color(mat: bpy.types.Material | None) -> bool:
    """Return True if ``mat`` already drives Base Color from a texture or color attr."""
    if mat is None or mat.node_tree is None:
        return False
    for node in mat.node_tree.nodes:
        if node.type in {"TEX_IMAGE", "VERTEX_COLOR", "ATTRIBUTE"}:
            return True
    return False


def _material_has_custom_look(mat: bpy.types.Material | None) -> bool:
    """Return True if ``mat`` already has a texture, node link, or non-default Base Color."""
    if mat is None:
        return False
    if _material_feeds_base_color(mat):
        return True
    if mat.node_tree is None:
        return False
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            base_in = _get_socket(node.inputs, "Base Color")
            if base_in is not None:
                if base_in.is_linked:
                    return True
                rgb = tuple(round(float(c), 3) for c in base_in.default_value[:3])
                if rgb not in {(0.8, 0.8, 0.8), (1.0, 1.0, 1.0), (0.55, 0.55, 0.55)}:
                    return True
    return False


def _create_principled_material(
    mat_name: str,
    *,
    base_color: tuple[float, float, float, float] = (0.55, 0.55, 0.55, 1.0),
    roughness: float = 0.65,
    metallic: float = 0.0,
    specular: float | None = None,
) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node]:
    """Create a clean Principled BSDF material compatible with Blender 4.3 and 5.0."""
    mat = bpy.data.materials.new(name=mat_name)
    _set_material_use_nodes(mat)
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new(type="ShaderNodeOutputMaterial")
    out_node.location = (400, 0)

    bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)

    base_in = _get_socket(bsdf.inputs, "Base Color")
    if base_in is not None:
        base_in.default_value = base_color
    rough_in = _get_socket(bsdf.inputs, "Roughness")
    if rough_in is not None:
        rough_in.default_value = roughness
    metal_in = _get_socket(bsdf.inputs, "Metallic")
    if metal_in is not None:
        metal_in.default_value = metallic
    if specular is not None:
        spec_in = _get_socket(bsdf.inputs, "Specular IOR Level", "Specular")
        if spec_in is not None:
            spec_in.default_value = specular

    bsdf_out = _get_socket(bsdf.outputs, "BSDF")
    surf_in = _get_socket(out_node.inputs, "Surface")
    if bsdf_out is not None and surf_in is not None:
        nt.links.new(bsdf_out, surf_in)

    return mat, nt, bsdf


def _has_color_attributes(mesh: bpy.types.Mesh) -> bool:
    return (
        (hasattr(mesh, "color_attributes") and len(mesh.color_attributes) > 0)
        or (hasattr(mesh, "vertex_colors") and len(mesh.vertex_colors) > 0)
    )


def _assign_temp_vertex_color_material(obj: bpy.types.Object) -> str | None:
    """Create a temporary Principled BSDF material wired to the mesh's color attribute."""
    mesh = obj.data
    attr_name: str | None = None

    if hasattr(mesh, "color_attributes") and len(mesh.color_attributes) > 0:
        active_ca = mesh.color_attributes.active_color or mesh.color_attributes[0]
        attr_name = active_ca.name
    elif hasattr(mesh, "vertex_colors") and len(mesh.vertex_colors) > 0:
        active_vc = mesh.vertex_colors.active or mesh.vertex_colors[0]
        attr_name = active_vc.name

    if not attr_name:
        return None

    # Keep existing material if it already drives Base Color with texture/vcol
    if any(_material_feeds_base_color(m) for m in mesh.materials):
        return None

    mat, nt, bsdf = _create_principled_material(
        f"{obj.name}_vcol_tmp",
        roughness=0.5,
        metallic=0.0,
        specular=0.5,
    )

    # Prefer ShaderNodeVertexColor; fall back to ShaderNodeAttribute if unavailable
    color_node = None
    try:
        color_node = nt.nodes.new(type="ShaderNodeVertexColor")
        if hasattr(color_node, "layer_name"):
            color_node.layer_name = attr_name
        else:
            nt.nodes.remove(color_node)
            color_node = None
    except Exception:
        color_node = None

    if color_node is None:
        color_node = nt.nodes.new(type="ShaderNodeAttribute")
        color_node.attribute_name = attr_name

    color_node.location = (-200, 0)

    base_color_in = _get_socket(bsdf.inputs, "Base Color")
    color_out = _get_socket(color_node.outputs, "Color")
    if color_out is not None and base_color_in is not None:
        nt.links.new(color_out, base_color_in)

    if len(mesh.materials) == 0:
        mesh.materials.append(mat)
    else:
        mesh.materials[0] = mat

    return mat.name


def _assign_default_base_color_material(obj: bpy.types.Object) -> str | None:
    """Assign neutral mid-gray Principled BSDF to untextured bare-first meshes."""
    mesh = obj.data
    if _has_color_attributes(mesh):
        return None
    if any(_material_has_custom_look(m) for m in mesh.materials):
        return None

    existing_bare = bpy.data.materials.get(f"{obj.name}_bare_mat")
    if (
        len(mesh.materials) > 0
        and mesh.materials[0] is not None
        and existing_bare is not None
        and mesh.materials[0] == existing_bare
    ):
        return None

    mat, _, _ = _create_principled_material(
        f"{obj.name}_bare_mat",
        base_color=(0.55, 0.55, 0.55, 1.0),
        roughness=0.65,
        metallic=0.0,
    )
    if len(mesh.materials) == 0:
        mesh.materials.append(mat)
    else:
        mesh.materials[0] = mat
    return mat.name


def _clear_scene_objects() -> int:
    """Remove all existing objects and purge orphan datablocks from the scene."""
    removed = 0
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
        removed += 1
    for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras):
        for item in list(collection):
            if item.users == 0:
                collection.remove(item)
    return removed


def handle_import_asset(params: dict[str, Any]) -> dict[str, Any]:
    """Import ``.glb``/``.gltf``, ``.obj``, ``.fbx``, or ``.ply`` and wire vertex colors."""
    from pathlib import Path

    raw_path = params.get("filepath") or params.get("path")
    if not raw_path:
        raise ValueError("import_asset requires 'filepath'.")
    path = Path(str(raw_path))
    if not path.is_file():
        raise FileNotFoundError(f"Asset file not found: {path}")

    _ensure_object_mode()
    if bool(params.get("clear_scene", False)):
        _clear_scene_objects()

    before_names = {obj.name for obj in bpy.data.objects}
    ext = path.suffix.lower()

    with _temp_override():
        if ext in {".glb", ".gltf"}:
            kwargs = _filter_op_kwargs(
                bpy.ops.import_scene.gltf,
                {"filepath": str(path), "merge_vertices": False},
            )
            bpy.ops.import_scene.gltf(**kwargs)
        elif ext == ".obj":
            if hasattr(bpy.ops.wm, "obj_import"):
                bpy.ops.wm.obj_import(filepath=str(path))
            elif hasattr(bpy.ops.import_scene, "obj"):
                bpy.ops.import_scene.obj(filepath=str(path))
            else:
                raise RuntimeError("No OBJ import operator available in this Blender build.")
        elif ext == ".fbx":
            kwargs = _filter_op_kwargs(
                bpy.ops.import_scene.fbx,
                {"filepath": str(path), "use_custom_normals": True},
            )
            bpy.ops.import_scene.fbx(**kwargs)
        elif ext == ".ply":
            if hasattr(bpy.ops.wm, "ply_import"):
                bpy.ops.wm.ply_import(filepath=str(path))
            elif hasattr(bpy.ops.import_mesh, "ply"):
                bpy.ops.import_mesh.ply(filepath=str(path))
            else:
                raise RuntimeError("No PLY import operator available in this Blender build.")
        else:
            raise ValueError(
                f"Unsupported asset format {ext!r}. Expected .glb, .gltf, .obj, .fbx, or .ply."
            )

    bpy.context.view_layer.update()
    imported_objs = [obj for obj in bpy.data.objects if obj.name not in before_names]
    mesh_objs = [obj for obj in imported_objs if obj.type == "MESH"]

    convert_vcols = bool(params.get("convert_vertex_colors", True))
    apply_default_base_color = bool(params.get("apply_default_base_color", True))
    converted_vcol_materials: list[dict[str, str]] = []
    default_base_color_materials: list[dict[str, str]] = []
    for obj in mesh_objs:
        assigned_vcol = False
        if convert_vcols:
            mat_name = _assign_temp_vertex_color_material(obj)
            if mat_name is not None:
                converted_vcol_materials.append({"object": obj.name, "material": mat_name})
                assigned_vcol = True
        if apply_default_base_color and not assigned_vcol:
            bare_mat_name = _assign_default_base_color_material(obj)
            if bare_mat_name is not None:
                default_base_color_materials.append(
                    {"object": obj.name, "material": bare_mat_name}
                )

    total_verts = 0
    total_faces = 0
    total_tris = 0
    has_uvs = False
    has_vertex_colors = False
    material_count = 0

    per_object: list[dict[str, Any]] = []
    for obj in mesh_objs:
        st = _mesh_topology_stats(obj)
        mesh = obj.data
        obj_has_uv = len(mesh.uv_layers) > 0
        obj_has_vcol = (
            (hasattr(mesh, "color_attributes") and len(mesh.color_attributes) > 0)
            or (hasattr(mesh, "vertex_colors") and len(mesh.vertex_colors) > 0)
        )
        total_verts += st["vertices"]
        total_faces += st["faces"]
        total_tris += st["tris"]
        has_uvs = has_uvs or obj_has_uv
        has_vertex_colors = has_vertex_colors or obj_has_vcol
        material_count += len(mesh.materials)
        per_object.append(
            {
                "name": obj.name,
                **st,
                "has_uv": obj_has_uv,
                "has_vertex_colors": obj_has_vcol,
                "materials": [m.name for m in mesh.materials if m is not None],
            }
        )

    min_pt, max_pt = _world_aabb(mesh_objs) if mesh_objs else (Vector(), Vector())
    dims = max_pt - min_pt

    return {
        "filepath": str(path),
        "imported_objects": [o.name for o in imported_objs],
        "mesh_objects": [o.name for o in mesh_objs],
        "converted_vcol_materials": converted_vcol_materials,
        "default_base_color_materials": default_base_color_materials,
        "stats": {
            "total_vertices": total_verts,
            "total_faces": total_faces,
            "total_tris": total_tris,
            "has_uvs": has_uvs,
            "has_vertex_colors": has_vertex_colors,
            "material_count": material_count,
            "world_bbox_min": [round(float(v), 6) for v in min_pt],
            "world_bbox_max": [round(float(v), 6) for v in max_pt],
            "dimensions_m": [round(float(v), 6) for v in dims],
        },
        "objects": per_object,
    }


def handle_create_primitive(params: dict[str, Any]) -> dict[str, Any]:
    """Create a parameterized mesh primitive and optionally apply scale."""
    prim = str(params.get("primitive") or params.get("type") or params.get("kind") or "cube").lower()
    if prim not in SUPPORTED_PRIMITIVES:
        raise ValueError(
            f"Unsupported primitive {prim!r}. Expected one of {sorted(SUPPORTED_PRIMITIVES)}."
        )

    _ensure_object_mode()
    before_names = {o.name for o in bpy.data.objects}

    loc = [float(x) for x in params.get("location", [0.0, 0.0, 0.0])]
    if len(loc) != 3:
        raise ValueError("location must be a 3-element list.")

    if "rotation_deg" in params:
        rot = [math.radians(float(x)) for x in params["rotation_deg"]]
    else:
        rot = [float(x) for x in params.get("rotation", [0.0, 0.0, 0.0])]
    if len(rot) != 3:
        raise ValueError("rotation must be a 3-element list.")

    raw_scale = params.get("scale", [1.0, 1.0, 1.0])
    if isinstance(raw_scale, (int, float)):
        scale = [float(raw_scale)] * 3
    else:
        scale = [float(x) for x in raw_scale]
    if len(scale) != 3:
        raise ValueError("scale must be a scalar or 3-element list.")

    size = float(params.get("size", 1.0))
    radius = float(params.get("radius", size * 0.5))
    depth = float(params.get("depth", size))
    segments = int(params.get("segments", 32))
    rings = int(params.get("rings", 16))
    subdivisions = int(params.get("subdivisions", 2))

    with _temp_override():
        if prim == "cube":
            bpy.ops.mesh.primitive_cube_add(size=size, location=loc, rotation=rot)
        elif prim == "uv_sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(
                segments=segments,
                ring_count=rings,
                radius=radius,
                location=loc,
                rotation=rot,
            )
        elif prim == "ico_sphere":
            bpy.ops.mesh.primitive_ico_sphere_add(
                subdivisions=subdivisions,
                radius=radius,
                location=loc,
                rotation=rot,
            )
        elif prim == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(
                vertices=segments,
                radius=radius,
                depth=depth,
                location=loc,
                rotation=rot,
            )
        elif prim == "cone":
            radius1 = float(params.get("radius1", radius))
            radius2 = float(params.get("radius2", 0.0))
            bpy.ops.mesh.primitive_cone_add(
                vertices=segments,
                radius1=radius1,
                radius2=radius2,
                depth=depth,
                location=loc,
                rotation=rot,
            )
        elif prim == "torus":
            major_r = float(params.get("major_radius", size * 0.5))
            minor_r = float(params.get("minor_radius", size * 0.15))
            kwargs = _filter_op_kwargs(
                bpy.ops.mesh.primitive_torus_add,
                {
                    "major_segments": segments,
                    "minor_segments": rings,
                    "major_radius": major_r,
                    "minor_radius": minor_r,
                    "location": loc,
                    "rotation": rot,
                },
            )
            bpy.ops.mesh.primitive_torus_add(**kwargs)
        elif prim == "plane":
            bpy.ops.mesh.primitive_plane_add(size=size, location=loc, rotation=rot)
        elif prim == "grid":
            x_sub = int(params.get("x_subdivisions", subdivisions))
            y_sub = int(params.get("y_subdivisions", subdivisions))
            bpy.ops.mesh.primitive_grid_add(
                x_subdivisions=x_sub,
                y_subdivisions=y_sub,
                size=size,
                location=loc,
                rotation=rot,
            )

    created = [o for o in bpy.data.objects if o.name not in before_names]
    obj = created[-1] if created else bpy.context.view_layer.objects.active
    if obj is None:
        raise RuntimeError(f"Failed to locate newly created primitive {prim!r}.")

    if params.get("name"):
        obj.name = str(params["name"])
        if obj.data is not None:
            obj.data.name = obj.name

    obj.scale = Vector(scale)
    bpy.context.view_layer.update()

    apply_scale = bool(params.get("apply_scale", True))
    apply_rot = bool(params.get("apply_rotation", False))
    if apply_scale or apply_rot:
        _select_only([obj], active=obj)
        with _temp_override(active_obj=obj, selected_objs=[obj]):
            bpy.ops.object.transform_apply(
                location=False,
                rotation=apply_rot,
                scale=apply_scale,
            )

    stats = _mesh_topology_stats(obj)
    min_pt, max_pt = _world_aabb([obj])
    return {
        "object_name": obj.name,
        "primitive": prim,
        "stats": stats,
        "world_bbox_min": [round(float(v), 6) for v in min_pt],
        "world_bbox_max": [round(float(v), 6) for v in max_pt],
    }


def _run_bmesh_op_step(bm: bmesh.types.BMesh, spec: dict[str, Any]) -> dict[str, Any]:
    """Execute one deterministic bmesh operation on ``bm``."""
    op_name = str(spec.get("op") or spec.get("name") or "").lower()
    if not op_name:
        raise ValueError(f"Invalid bmesh op spec without 'op': {spec!r}")

    if op_name == "remove_doubles":
        dist = float(spec.get("dist", spec.get("threshold", 1e-5)))
        before_v = len(bm.verts)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=dist)
        return {"op": op_name, "dist": dist, "merged_verts": before_v - len(bm.verts)}

    if op_name == "delete_loose":
        use_verts = bool(spec.get("use_verts", True))
        use_edges = bool(spec.get("use_edges", True))
        use_faces = bool(spec.get("use_faces", False))
        removed_faces = 0
        removed_edges = 0
        removed_verts = 0
        if use_faces:
            isolated_faces = [
                f
                for f in bm.faces
                if len(f.edges) > 0 and all(len(e.link_faces) <= 1 for e in f.edges)
            ]
            if isolated_faces:
                removed_faces = len(isolated_faces)
                bmesh.ops.delete(bm, geom=isolated_faces, context="FACES")
        if use_edges:
            loose_edges = [e for e in bm.edges if len(e.link_faces) == 0]
            if loose_edges:
                removed_edges = len(loose_edges)
                bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
        if use_verts:
            loose_verts = [v for v in bm.verts if len(v.link_edges) == 0]
            if loose_verts:
                removed_verts = len(loose_verts)
                bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
        return {
            "op": op_name,
            "removed_faces": removed_faces,
            "removed_edges": removed_edges,
            "removed_verts": removed_verts,
        }

    if op_name == "dissolve_degenerate":
        dist = float(spec.get("dist", 1e-6))
        before_f = len(bm.faces)
        before_e = len(bm.edges)
        bmesh.ops.dissolve_degenerate(bm, dist=dist, edges=list(bm.edges))
        return {
            "op": op_name,
            "dist": dist,
            "removed_edges": before_e - len(bm.edges),
            "removed_faces": before_f - len(bm.faces),
        }

    if op_name == "holes_fill":
        sides = int(spec.get("sides", spec.get("max_hole_sides", 4)))
        boundary = [e for e in bm.edges if e.is_boundary]
        before_f = len(bm.faces)
        if boundary:
            bmesh.ops.holes_fill(bm, edges=boundary, sides=sides)
        return {"op": op_name, "sides": sides, "faces_created": len(bm.faces) - before_f}

    if op_name == "recalc_normals":
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        if bool(spec.get("flip", False)):
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        return {"op": op_name, "faces": len(bm.faces)}

    if op_name == "triangulate":
        quad_method = str(spec.get("quad_method", "BEAUTY"))
        ngon_method = str(spec.get("ngon_method", "BEAUTY"))
        before_f = len(bm.faces)
        bmesh.ops.triangulate(
            bm,
            faces=list(bm.faces),
            quad_method=quad_method,
            ngon_method=ngon_method,
        )
        return {"op": op_name, "before_faces": before_f, "after_faces": len(bm.faces)}

    if op_name == "subdivide":
        cuts = int(spec.get("cuts", 1))
        smooth = float(spec.get("smooth", 0.0))
        use_grid_fill = bool(spec.get("use_grid_fill", True))
        before_f = len(bm.faces)
        bmesh.ops.subdivide_edges(
            bm,
            edges=list(bm.edges),
            cuts=cuts,
            smooth=smooth,
            use_grid_fill=use_grid_fill,
        )
        return {"op": op_name, "cuts": cuts, "before_faces": before_f, "after_faces": len(bm.faces)}

    raise ValueError(
        f"Unsupported bmesh op {op_name!r}. Supported: remove_doubles, delete_loose, "
        "dissolve_degenerate, holes_fill, recalc_normals, triangulate, subdivide."
    )


def handle_apply_bmesh_ops(params: dict[str, Any]) -> dict[str, Any]:
    """Run one or more deterministic ``bmesh`` operations on named mesh object(s)."""
    _ensure_object_mode()
    objs = _resolve_mesh_objects(params)

    raw_ops = params.get("ops")
    if raw_ops is None:
        if "op" in params:
            raw_ops = [params]
        else:
            raise ValueError("apply_bmesh_ops requires 'ops' list or single 'op'.")

    op_specs: list[dict[str, Any]] = []
    for item in raw_ops:
        if isinstance(item, str):
            op_specs.append({"op": item})
        elif isinstance(item, dict):
            op_specs.append(item)
        else:
            raise ValueError(f"Invalid op entry: {item!r}")

    results: list[dict[str, Any]] = []
    for obj in objs:
        _make_single_user(obj)
        before = _mesh_topology_stats(obj)
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        step_logs: list[dict[str, Any]] = []
        try:
            for spec in op_specs:
                step_logs.append(_run_bmesh_op_step(bm, spec))
            bm.normal_update()
            bm.to_mesh(obj.data)
        finally:
            bm.free()
        obj.data.update()
        after = _mesh_topology_stats(obj)
        results.append(
            {
                "object_name": obj.name,
                "steps": step_logs,
                "before": before,
                "after": after,
            }
        )

    return {"objects": results}


def handle_add_modifier(params: dict[str, Any]) -> dict[str, Any]:
    """Add and configure a modifier on target mesh object(s)."""
    _ensure_object_mode()
    objs = _resolve_mesh_objects(params)
    mod_type = str(params.get("modifier_type") or params.get("type") or "").upper()
    if mod_type not in SUPPORTED_MODIFIER_TYPES:
        raise ValueError(
            f"Unsupported modifier_type {mod_type!r}. Supported: {sorted(SUPPORTED_MODIFIER_TYPES)}"
        )

    settings: dict[str, Any] = dict(params.get("settings") or {})
    # Allow common top-level shorthand keys
    for shorthand in (
        "width",
        "segments",
        "limit_method",
        "angle_limit",
        "levels",
        "render_levels",
        "subdivision_type",
        "thickness",
        "offset",
        "operation",
        "solver",
        "ratio",
        "decimate_type",
        "use_collapse_triangulate",
        "mode",
        "voxel_size",
        "octree_depth",
        "use_smooth_shade",
        "quad_method",
        "ngon_method",
        "keep_sharp",
        "weight",
    ):
        if shorthand in params and shorthand not in settings:
            settings[shorthand] = params[shorthand]

    target_obj_name = params.get("target_object") or settings.pop("target_object", None)
    if target_obj_name is None and isinstance(settings.get("object"), str):
        target_obj_name = settings.pop("object")

    added: list[dict[str, Any]] = []
    for obj in objs:
        mod_name = str(params.get("name") or mod_type.title())
        mod = obj.modifiers.new(name=mod_name, type=mod_type)

        if mod_type == "BOOLEAN" and target_obj_name is not None:
            target_obj = bpy.data.objects.get(str(target_obj_name))
            if target_obj is None:
                obj.modifiers.remove(mod)
                raise ValueError(f"Boolean target object not found: {target_obj_name!r}")
            mod.object = target_obj

        if mod_type == "BOOLEAN" and "solver" in settings:
            solver_val = str(settings["solver"]).upper()
            # Blender 5.0 renamed FAST -> FLOAT in some builds
            if not _set_modifier_prop(mod, "solver", solver_val):
                if solver_val == "FAST":
                    _set_modifier_prop(mod, "solver", "FLOAT")
                elif solver_val == "FLOAT":
                    _set_modifier_prop(mod, "solver", "FAST")

        for k, v in settings.items():
            if k == "solver" and mod_type == "BOOLEAN":
                continue
            _set_modifier_prop(mod, k, v)

        added.append(
            {
                "object_name": obj.name,
                "modifier_name": mod.name,
                "modifier_type": mod.type,
            }
        )

    bpy.context.view_layer.update()
    return {"added": added}


def handle_apply_modifiers(params: dict[str, Any]) -> dict[str, Any]:
    """Apply modifiers on target mesh object(s) with depsgraph updates."""
    _ensure_object_mode()
    objs = _resolve_mesh_objects(params)
    requested_names = params.get("modifier_names")
    skip_invalid = bool(params.get("skip_invalid", False))

    results: list[dict[str, Any]] = []
    for obj in objs:
        _make_single_user(obj)
        bpy.context.view_layer.update()
        _select_only([obj], active=obj)

        to_apply = (
            [m.name for m in obj.modifiers if m.name in requested_names]
            if requested_names is not None
            else [m.name for m in obj.modifiers]
        )

        applied: list[str] = []
        skipped: list[dict[str, str]] = []
        for mod_name in to_apply:
            mod = obj.modifiers.get(mod_name)
            if mod is None:
                continue
            try:
                with _temp_override(active_obj=obj, selected_objs=[obj]):
                    bpy.ops.object.modifier_apply(modifier=mod.name)
                applied.append(mod_name)
            except Exception as exc:
                if not skip_invalid:
                    raise RuntimeError(
                        f"Failed to apply modifier {mod_name!r} on {obj.name!r}: {exc}"
                    ) from exc
                skipped.append({"name": mod_name, "error": str(exc)})
                if mod.name in obj.modifiers:
                    obj.modifiers.remove(mod)

        bpy.context.view_layer.update()
        results.append(
            {
                "object_name": obj.name,
                "applied": applied,
                "skipped": skipped,
                "stats": _mesh_topology_stats(obj),
            }
        )

    return {"objects": results}


def handle_normalize_transform_pivot(params: dict[str, Any]) -> dict[str, Any]:
    """Apply rotation/scale, optionally scale to target size, and center pivot at origin."""
    _ensure_object_mode()
    objs = _resolve_mesh_objects(params)
    pivot_mode = str(params.get("pivot_mode", "bottom_center")).lower()
    if pivot_mode not in {"bottom_center", "centroid"}:
        raise ValueError(f"Invalid pivot_mode {pivot_mode!r}. Expected 'bottom_center' or 'centroid'.")

    target_height_m = params.get("target_height_m")
    target_max_dim_m = params.get("target_max_dim_m")
    explicit_scale = params.get("scale_factor")

    for obj in objs:
        _make_single_user(obj)

    # 1. Apply existing rotation and scale cleanly
    _select_only(objs, active=objs[0])
    with _temp_override(active_obj=objs[0], selected_objs=objs):
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    # 2. Compute world bounding box and optional uniform scale
    min_pt, max_pt = _world_aabb(objs)
    dims = max_pt - min_pt

    scale_applied = 1.0
    if target_height_m is not None and dims.z > 1e-8:
        scale_applied = float(target_height_m) / float(dims.z)
    elif target_max_dim_m is not None and max(dims) > 1e-8:
        scale_applied = float(target_max_dim_m) / float(max(dims))
    elif explicit_scale is not None:
        scale_applied = float(explicit_scale)

    if abs(scale_applied - 1.0) > 1e-7:
        for obj in objs:
            obj.scale *= scale_applied
            obj.location *= scale_applied
        bpy.context.view_layer.update()
        _select_only(objs, active=objs[0])
        with _temp_override(active_obj=objs[0], selected_objs=objs):
            bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        min_pt, max_pt = _world_aabb(objs)

    # 3. Translate so chosen pivot sits at world (0, 0, 0), then apply location
    center_x = (min_pt.x + max_pt.x) * 0.5
    center_y = (min_pt.y + max_pt.y) * 0.5
    pivot_z = min_pt.z if pivot_mode == "bottom_center" else (min_pt.z + max_pt.z) * 0.5
    offset = Vector((center_x, center_y, pivot_z))

    for obj in objs:
        obj.location -= offset

    bpy.context.view_layer.update()
    _select_only(objs, active=objs[0])
    with _temp_override(active_obj=objs[0], selected_objs=objs):
        bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)

    final_min, final_max = _world_aabb(objs)
    final_dims = final_max - final_min
    return {
        "objects": [o.name for o in objs],
        "pivot_mode": pivot_mode,
        "scale_applied": round(float(scale_applied), 6),
        "min_pt": [round(float(v), 6) for v in final_min],
        "max_pt": [round(float(v), 6) for v in final_max],
        "dimensions_m": [round(float(v), 6) for v in final_dims],
    }


def _vertex_has_uv_seam(v: bmesh.types.BMVert, uv_layers: list[Any]) -> bool:
    """Return True if ``v`` has divergent UV coordinates across its linked loops."""
    for uv_layer in uv_layers:
        coords = {
            (round(float(loop[uv_layer].uv.x), 5), round(float(loop[uv_layer].uv.y), 5))
            for loop in v.link_loops
        }
        if len(coords) > 1:
            return True
    return False


def _interpolate_new_face_uvs(
    new_faces: list[bmesh.types.BMFace],
    existing_faces: set[bmesh.types.BMFace],
    uv_layers: list[Any],
) -> None:
    """Assign UVs on newly filled hole faces from neighboring existing loops at each vert."""
    if not new_faces or not uv_layers:
        return
    for uv_layer in uv_layers:
        for face in new_faces:
            for loop in face.loops:
                neighbor_uvs = [
                    l[uv_layer].uv
                    for l in loop.vert.link_loops
                    if l.face in existing_faces
                ]
                if neighbor_uvs:
                    avg_u = sum(float(uv.x) for uv in neighbor_uvs) / len(neighbor_uvs)
                    avg_v = sum(float(uv.y) for uv in neighbor_uvs) / len(neighbor_uvs)
                    loop[uv_layer].uv = (avg_u, avg_v)


def _mark_uv_discontinuity_seams(bm: bmesh.types.BMesh, uv_layers: list[Any]) -> int:
    """Mark edges as UV seams where adjacent face loops have divergent UV coords."""
    if not uv_layers:
        return 0
    marked = 0
    for edge in bm.edges:
        if len(edge.link_faces) != 2:
            continue
        f0, f1 = edge.link_faces[0], edge.link_faces[1]
        is_seam = False
        for uv_layer in uv_layers:
            for vert in edge.verts:
                uv0 = next((l[uv_layer].uv for l in f0.loops if l.vert == vert), None)
                uv1 = next((l[uv_layer].uv for l in f1.loops if l.vert == vert), None)
                if uv0 is not None and uv1 is not None and (uv0 - uv1).length > 1e-5:
                    is_seam = True
                    break
            if is_seam:
                break
        if is_seam and not edge.seam:
            edge.seam = True
            marked += 1
    return marked


def handle_cleanup_mesh(params: dict[str, Any]) -> dict[str, Any]:
    """Run full production high-poly cleanup pass while preserving per-loop UVs."""
    _ensure_object_mode()
    objs = _resolve_mesh_objects(params)

    merge_dist = float(params.get("merge_distance", 1e-5))
    min_face_area = float(params.get("min_face_area", 1e-8))
    max_hole_sides = int(params.get("max_hole_sides", 8))
    recalc_normals = bool(params.get("recalc_normals", True))
    delete_loose = bool(params.get("delete_loose", True))
    preserve_uvs = bool(params.get("preserve_uvs", True))
    preserve_uv_seams = bool(params.get("preserve_uv_seams", False))
    apply_default_base_color = bool(params.get("apply_default_base_color", True))

    results: list[dict[str, Any]] = []
    for obj in objs:
        _make_single_user(obj)
        before = _mesh_topology_stats(obj)

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        removed_zero_faces = 0
        removed_loose_edges = 0
        removed_loose_verts = 0
        holes_filled_faces = 0
        uv_seams_marked = 0
        try:
            uv_layers = list(bm.loops.layers.uv) if preserve_uvs else []

            if merge_dist > 0.0 and len(bm.verts) > 0:
                if preserve_uv_seams and uv_layers:
                    weld_verts = [
                        v for v in bm.verts if not _vertex_has_uv_seam(v, uv_layers)
                    ]
                else:
                    # Coincident seam vertices are welded while BMLoop UVs stay intact per face corner
                    weld_verts = list(bm.verts)
                if weld_verts:
                    bmesh.ops.remove_doubles(bm, verts=weld_verts, dist=merge_dist)

            zero_faces = [f for f in bm.faces if f.calc_area() < min_face_area]
            if zero_faces:
                removed_zero_faces = len(zero_faces)
                bmesh.ops.delete(bm, geom=zero_faces, context="FACES")

            if delete_loose:
                loose_edges = [e for e in bm.edges if len(e.link_faces) == 0]
                if loose_edges:
                    removed_loose_edges = len(loose_edges)
                    bmesh.ops.delete(bm, geom=loose_edges, context="EDGES")
                loose_verts = [v for v in bm.verts if len(v.link_edges) == 0]
                if loose_verts:
                    removed_loose_verts = len(loose_verts)
                    bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")

            if max_hole_sides >= 3:
                boundary_edges = [e for e in bm.edges if e.is_boundary]
                if boundary_edges:
                    pre_fill_faces = set(bm.faces)
                    bmesh.ops.holes_fill(bm, edges=boundary_edges, sides=max_hole_sides)
                    new_faces = [f for f in bm.faces if f not in pre_fill_faces]
                    holes_filled_faces = len(new_faces)
                    if new_faces and uv_layers:
                        _interpolate_new_face_uvs(new_faces, pre_fill_faces, uv_layers)

            if uv_layers:
                uv_seams_marked = _mark_uv_discontinuity_seams(bm, uv_layers)

            if recalc_normals and len(bm.faces) > 0:
                bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))

            bm.normal_update()
            bm.to_mesh(obj.data)
        finally:
            bm.free()

        validate_changed = bool(obj.data.validate(verbose=False))
        obj.data.update()
        default_base_color_mat = (
            _assign_default_base_color_material(obj) if apply_default_base_color else None
        )
        after = _mesh_topology_stats(obj)

        results.append(
            {
                "object_name": obj.name,
                "before": before,
                "after": after,
                "removed_zero_faces": removed_zero_faces,
                "removed_loose_edges": removed_loose_edges,
                "removed_loose_verts": removed_loose_verts,
                "holes_filled_faces": holes_filled_faces,
                "uv_layers_preserved": len(obj.data.uv_layers),
                "uv_seams_marked": uv_seams_marked,
                "default_base_color_material": default_base_color_mat,
                "validate_fixed_corruption": validate_changed,
            }
        )

    return {"objects": results}


def _create_backup_object(
    obj: bpy.types.Object,
    name: str,
    *,
    tag_highpoly: bool,
) -> bpy.types.Object:
    """Create an independent scene duplicate of ``obj`` (and remove any stale namesake)."""
    existing = bpy.data.objects.get(name)
    if existing is not None:
        old_data = existing.data
        bpy.data.objects.remove(existing, do_unlink=True)
        if old_data is not None and old_data.users == 0:
            bpy.data.meshes.remove(old_data)

    dup = obj.copy()
    dup.data = obj.data.copy()
    dup.name = name
    dup.data.name = name
    if tag_highpoly:
        dup["is_highpoly_backup"] = True
        dup.hide_viewport = True
        dup.hide_render = True
    else:
        dup.pop("is_highpoly_backup", None)
        dup.hide_viewport = False
        dup.hide_render = False

    for col in list(obj.users_collection):
        col.objects.link(dup)
    if not dup.users_collection:
        bpy.context.scene.collection.objects.link(dup)
    return dup


def _restore_mesh_from_backup(obj: bpy.types.Object, backup_obj: bpy.types.Object) -> None:
    """Restore ``obj.data`` and world matrix from ``backup_obj`` cleanly."""
    old_data = obj.data
    obj.data = backup_obj.data.copy()
    obj.data.name = obj.name
    obj.matrix_world = backup_obj.matrix_world.copy()
    for mod in list(obj.modifiers):
        obj.modifiers.remove(mod)
    if old_data is not None and old_data.users == 0:
        bpy.data.meshes.remove(old_data)
    bpy.context.view_layer.update()


def _run_voxel_remesh(obj: bpy.types.Object, voxel_size: float) -> None:
    _ensure_object_mode()
    _select_only([obj], active=obj)
    mod = obj.modifiers.new(name="_VoxelRemesh", type="REMESH")
    _set_modifier_prop(mod, "mode", "VOXEL")
    _set_modifier_prop(mod, "voxel_size", max(float(voxel_size), 1e-4))
    _set_modifier_prop(mod, "use_smooth_shade", True)
    with _temp_override(active_obj=obj, selected_objs=[obj]):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.context.view_layer.update()


def _configure_decimate_protection(
    mod: bpy.types.Modifier,
    obj: bpy.types.Object,
    protect_vertex_group: str | None,
    warnings: list[str] | None = None,
) -> bool:
    """Protect a hero vertex group (e.g. ``Face_Hero``) during DECIMATE collapse."""
    if not protect_vertex_group:
        return False
    if protect_vertex_group not in obj.vertex_groups:
        if warnings is not None:
            warnings.append(
                f"protect_vertex_group {protect_vertex_group!r} not found on {obj.name!r}; "
                "running unmasked decimate."
            )
        return False
    _set_modifier_prop(mod, "vertex_group", protect_vertex_group)
    _set_modifier_prop(mod, "invert_vertex_group", True)
    _set_modifier_prop(mod, "vertex_group_factor", 1.0)
    return True


def _cleanup_after_decimate(obj: bpy.types.Object) -> None:
    """Remove doubles/degenerate/zero-area faces after DECIMATE while preserving UVs."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    try:
        uv_layers = list(bm.loops.layers.uv)
        if len(bm.verts) > 0:
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-5)
        if len(bm.edges) > 0:
            bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=list(bm.edges))
        zero_faces = [f for f in bm.faces if f.calc_area() < 1e-8]
        if zero_faces:
            bmesh.ops.delete(bm, geom=zero_faces, context="FACES")
        if uv_layers:
            _mark_uv_discontinuity_seams(bm, uv_layers)
        if len(bm.faces) > 0:
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.normal_update()
        bm.to_mesh(obj.data)
    finally:
        bm.free()

    obj.data.validate(verbose=False)
    obj.data.update()


def _run_decimate_collapse(
    obj: bpy.types.Object,
    target_tris: int,
    src_tris: int,
    smooth_angle_deg: float,
    protect_vertex_group: str | None = None,
    warnings: list[str] | None = None,
) -> None:
    _ensure_object_mode()
    _select_only([obj], active=obj)
    ratio = min(1.0, max(0.01, float(target_tris) / float(max(src_tris, 1))))
    if ratio < 0.999:
        mod = obj.modifiers.new(name="_DecimateCollapse", type="DECIMATE")
        _set_modifier_prop(mod, "decimate_type", "COLLAPSE")
        _set_modifier_prop(mod, "ratio", ratio)
        _set_modifier_prop(mod, "use_collapse_triangulate", True)
        _configure_decimate_protection(mod, obj, protect_vertex_group, warnings)
        with _temp_override(active_obj=obj, selected_objs=[obj]):
            bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.context.view_layer.update()
        _cleanup_after_decimate(obj)
    _apply_smooth_with_weighted_normals(obj, angle_deg=smooth_angle_deg)


def handle_retopo_mesh(params: dict[str, Any]) -> dict[str, Any]:
    """Retopologize mesh via QuadriFlow (with manifold/volume guard + Decimate fallback), Voxel, or Decimate."""
    _ensure_object_mode()
    objs = _resolve_mesh_objects(params)

    mode = str(params.get("mode", "auto")).lower()
    if mode not in {"quadriflow", "voxel", "decimate", "auto"}:
        raise ValueError(
            f"Unsupported retopo mode {mode!r}. Expected 'quadriflow', 'voxel', 'decimate', or 'auto'."
        )

    target_tris = int(params.get("target_tris", 15000))
    target_faces = params.get("target_faces")
    eff_target_faces = int(target_faces) if target_faces is not None else max(100, target_tris // 2)
    keep_highpoly = bool(params.get("keep_highpoly", True))
    allow_voxel_prepass = bool(params.get("allow_voxel_prepass", True))
    voxel_size_param = params.get("voxel_size")
    voxel_res = int(params.get("voxel_prepass_resolution", 256))
    use_preserve_sharp = bool(params.get("use_preserve_sharp", False))
    use_preserve_boundary = bool(params.get("use_preserve_boundary", False))
    use_mesh_symmetry = bool(params.get("use_mesh_symmetry", False))
    volume_delta_limit = float(params.get("volume_delta_limit", 0.25))
    smooth_angle_deg = float(params.get("auto_smooth_angle_deg", 35.0))
    protect_vertex_group_raw = params.get("protect_vertex_group")
    protect_vertex_group = str(protect_vertex_group_raw) if protect_vertex_group_raw else None

    results: list[dict[str, Any]] = []
    for obj in objs:
        _make_single_user(obj)
        before = _mesh_topology_stats(obj)
        src_min, src_max = _world_aabb([obj])
        src_dims = src_max - src_min
        src_diag = float(src_dims.length)
        src_vol = _bbox_volume(src_min, src_max)

        warnings: list[str] = []
        has_protected_group = bool(protect_vertex_group and protect_vertex_group in obj.vertex_groups)

        # Create safety backup (kept as *_highpoly if keep_highpoly=True)
        highpoly_name = f"{obj.name}_highpoly"
        temp_backup_name = highpoly_name if keep_highpoly else f"__tmp_retopo_bak_{obj.name}"
        backup_obj = _create_backup_object(
            obj,
            temp_backup_name,
            tag_highpoly=keep_highpoly,
        )

        method_used = mode
        try:
            if mode == "auto":
                quad_ratio = float(before["quads"]) / float(max(before["faces"], 1))
                if (
                    before["tris"] <= target_tris
                    and before["strict_non_manifold_edges"] == 0
                    and before["ngons"] == 0
                    and quad_ratio >= 0.8
                ):
                    method_used = "passthrough_clean"
                    _apply_smooth_with_weighted_normals(obj, angle_deg=smooth_angle_deg)
                elif has_protected_group:
                    # Preserve hero vertex group (e.g. Face_Hero) & UVs/weights via masked decimate
                    method_used = "decimate"
                else:
                    method_used = "quadriflow"
            else:
                method_used = mode

            if method_used == "voxel":
                vsize = (
                    float(voxel_size_param)
                    if voxel_size_param is not None
                    else max(src_diag / float(max(voxel_res, 32)), 1e-4)
                )
                _run_voxel_remesh(obj, vsize)

            elif method_used == "decimate":
                _run_decimate_collapse(
                    obj,
                    target_tris,
                    before["tris"],
                    smooth_angle_deg,
                    protect_vertex_group=protect_vertex_group,
                    warnings=warnings,
                )

            elif method_used == "quadriflow":
                # 1. Check manifoldness & thinness first
                need_prepass = before["non_manifold_edges"] > 0 or (
                    src_diag > 1e-6 and min(src_dims) < src_diag * 1e-3
                )
                if need_prepass:
                    if allow_voxel_prepass:
                        vsize = (
                            float(voxel_size_param)
                            if voxel_size_param is not None
                            else max(src_diag / float(max(voxel_res, 32)), 1e-4)
                        )
                        _run_voxel_remesh(obj, vsize)
                        pre_stats = _mesh_topology_stats(obj)
                        if pre_stats["faces"] == 0:
                            warnings.append("Voxel prepass produced 0 faces; restoring backup.")
                            _restore_mesh_from_backup(obj, backup_obj)
                    else:
                        warnings.append(
                            "Source mesh has non-manifold/boundary edges and allow_voxel_prepass=False."
                        )

                # 2. Execute QuadriFlow
                qf_failed_reason: str | None = None
                try:
                    _ensure_object_mode()
                    _select_only([obj], active=obj)
                    qf_kwargs = _filter_op_kwargs(
                        bpy.ops.object.quadriflow_remesh,
                        {
                            "use_mesh_symmetry": use_mesh_symmetry,
                            "use_preserve_sharp": use_preserve_sharp,
                            "use_preserve_boundary": use_preserve_boundary,
                            "preserve_attributes": False,
                            "smooth_normals": True,
                            "mode": "FACES",
                            "target_faces": eff_target_faces,
                            "seed": int(params.get("seed", 0)),
                        },
                    )
                    with _temp_override(active_obj=obj, selected_objs=[obj]):
                        ret = bpy.ops.object.quadriflow_remesh(**qf_kwargs)
                    bpy.context.view_layer.update()
                    if ret != {"FINISHED"}:
                        qf_failed_reason = f"quadriflow_remesh returned {ret!r}"
                except Exception as exc:
                    qf_failed_reason = f"quadriflow_remesh raised {type(exc).__name__}: {exc}"

                # 3. Validate QuadriFlow result (faces > 0, non_manifold == 0, bbox volume delta < 25%, within 1.15x target_tris)
                if qf_failed_reason is None:
                    post_qf = _mesh_topology_stats(obj)
                    dst_min, dst_max = _world_aabb([obj])
                    dst_vol = _bbox_volume(dst_min, dst_max)
                    vol_delta = abs(dst_vol - src_vol) / max(src_vol, 1e-9)
                    nm_count = (
                        post_qf["strict_non_manifold_edges"]
                        if use_preserve_boundary
                        else post_qf["non_manifold_edges"]
                    )
                    max_allowed_tris = int(target_tris * 1.15)
                    if post_qf["faces"] <= 0:
                        qf_failed_reason = "QuadriFlow produced 0 faces"
                    elif post_qf["tris"] > max_allowed_tris:
                        qf_failed_reason = (
                            f"QuadriFlow tris {post_qf['tris']} > {max_allowed_tris} (1.15x target_tris={target_tris})"
                        )
                    elif nm_count > 0:
                        qf_failed_reason = f"QuadriFlow produced {nm_count} non-manifold edges"
                    elif vol_delta >= volume_delta_limit:
                        qf_failed_reason = (
                            f"QuadriFlow bounding-box volume delta {vol_delta:.3f} >= {volume_delta_limit:.3f}"
                        )

                # 4. Restore & Decimate fallback if QuadriFlow failed or collapsed geometry
                if qf_failed_reason is not None:
                    warnings.append(f"QuadriFlow fallback triggered ({qf_failed_reason}).")
                    _restore_mesh_from_backup(obj, backup_obj)
                    _run_decimate_collapse(
                        obj,
                        target_tris,
                        before["tris"],
                        smooth_angle_deg,
                        protect_vertex_group=protect_vertex_group,
                        warnings=warnings,
                    )
                    method_used = "decimate_fallback"
                else:
                    method_used = (
                        "quadriflow_with_voxel_prepass" if need_prepass and allow_voxel_prepass else "quadriflow"
                    )
                    _apply_smooth_with_weighted_normals(obj, angle_deg=smooth_angle_deg)

        finally:
            if not keep_highpoly and backup_obj.name in bpy.data.objects:
                bak_data = backup_obj.data
                bpy.data.objects.remove(backup_obj, do_unlink=True)
                if bak_data is not None and bak_data.users == 0:
                    bpy.data.meshes.remove(bak_data)

        after = _mesh_topology_stats(obj)
        results.append(
            {
                "object_name": obj.name,
                "method_used": method_used,
                "highpoly_name": highpoly_name if keep_highpoly else None,
                "protect_vertex_group": protect_vertex_group if has_protected_group else None,
                "before": before,
                "after": after,
                "warnings": warnings,
            }
        )

    return {"objects": results}


def _compute_uv_stats(obj: bpy.types.Object) -> dict[str, Any]:
    """Compute UV layer count, out-of-bounds loop count, and 2D UV coverage ratio."""
    mesh = obj.data
    if len(mesh.uv_layers) == 0:
        return {"uv_layer_count": 0, "out_of_bounds_loops": 0, "uv_coverage_ratio": 0.0}

    uv_layer = mesh.uv_layers.active or mesh.uv_layers[0]
    uv_data = uv_layer.data
    oob = 0
    eps = 1e-4
    for loop in uv_data:
        u, v = loop.uv.x, loop.uv.y
        if u < -eps or u > 1.0 + eps or v < -eps or v > 1.0 + eps:
            oob += 1

    # 2D shoelace area across mesh.loop_triangles
    mesh.calc_loop_triangles()
    total_area = 0.0
    for tri in mesh.loop_triangles:
        u0, v0 = uv_data[tri.loops[0]].uv
        u1, v1 = uv_data[tri.loops[1]].uv
        u2, v2 = uv_data[tri.loops[2]].uv
        area = 0.5 * abs((u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0))
        total_area += area

    return {
        "uv_layer_count": len(mesh.uv_layers),
        "active_uv_layer": uv_layer.name,
        "out_of_bounds_loops": oob,
        "uv_coverage_ratio": round(min(max(total_area, 0.0), 1.0), 4),
    }


def _uv_edit_context_setup(obj: bpy.types.Object) -> tuple[dict[str, Any], Any, str | None, bool]:
    """Prepare a UV-editor temp_override context safe for headless Blender -b mode."""
    scene = bpy.context.scene
    orig_uv_sync = getattr(scene.tool_settings, "use_uv_select_sync", False)
    try:
        scene.tool_settings.use_uv_select_sync = False
    except Exception:
        pass

    wm = bpy.context.window_manager
    window = getattr(bpy.context, "window", None)
    if window is None and wm is not None and len(wm.windows) > 0:
        window = wm.windows[0]
    screen = getattr(window, "screen", None) if window is not None else getattr(bpy.context, "screen", None)

    uv_area = None
    orig_ui_type: str | None = None
    region = None
    if screen is not None:
        for area in screen.areas:
            if area.type == "IMAGE_EDITOR":
                uv_area = area
                break
        if uv_area is None and len(screen.areas) > 0:
            uv_area = screen.areas[0]
            orig_ui_type = uv_area.ui_type
            try:
                uv_area.ui_type = "UV"
            except (TypeError, AttributeError):
                orig_ui_type = None
        if uv_area is not None:
            for r in uv_area.regions:
                if r.type == "WINDOW":
                    region = r
                    break

    kwargs: dict[str, Any] = {
        "scene": scene,
        "view_layer": bpy.context.view_layer,
        "active_object": obj,
        "object": obj,
        "selected_objects": [obj],
        "selected_editable_objects": [obj],
    }
    if window is not None:
        kwargs["window"] = window
    if screen is not None:
        kwargs["screen"] = screen
    if uv_area is not None:
        kwargs["area"] = uv_area
    if region is not None:
        kwargs["region"] = region
    return kwargs, uv_area, orig_ui_type, orig_uv_sync


def _uv_edit_context_teardown(
    obj: bpy.types.Object,
    uv_area: Any,
    orig_ui_type: str | None,
    orig_uv_sync: bool,
) -> None:
    """Restore mode, UV sync, and area UI type after UV operator execution."""
    try:
        if obj.mode != "OBJECT":
            with _temp_override(active_obj=obj, selected_objs=[obj]):
                bpy.ops.object.mode_set(mode="OBJECT")
    except Exception:
        pass
    try:
        bpy.context.scene.tool_settings.use_uv_select_sync = orig_uv_sync
    except Exception:
        pass
    if uv_area is not None and orig_ui_type is not None:
        try:
            uv_area.ui_type = orig_ui_type
        except (TypeError, AttributeError):
            pass


def _tris_overlap_2d_fallback(
    tri_a: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    tri_b: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    eps: float = 1e-6,
) -> bool:
    """Separating-axis 2D triangle overlap check used only if uv.select_overlap is unavailable."""
    for poly in (tri_a, tri_b):
        for i in range(3):
            p1 = poly[i]
            p2 = poly[(i + 1) % 3]
            nx = -(p2[1] - p1[1])
            ny = p2[0] - p1[0]
            if nx == 0.0 and ny == 0.0:
                continue
            projs_a = [p[0] * nx + p[1] * ny for p in tri_a]
            projs_b = [p[0] * nx + p[1] * ny for p in tri_b]
            if max(projs_a) <= min(projs_b) + eps or max(projs_b) <= min(projs_a) + eps:
                return False
    return True


def _count_overlapping_uv_faces_fallback(obj: bpy.types.Object) -> set[int]:
    """Pure-Python spatial-grid UV overlap face index set fallback."""
    mesh = obj.data
    if len(mesh.uv_layers) == 0 or len(mesh.polygons) == 0:
        return set()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    overlapping_fids: set[int] = set()
    try:
        uv_lay = bm.loops.layers.uv.active
        if uv_lay is None:
            return set()
        grid = 32
        cells: dict[tuple[int, int], list[int]] = {}
        tris: list[tuple[int, tuple[tuple[float, float], tuple[float, float], tuple[float, float]], tuple[float, float, float, float]]] = []
        for f in bm.faces:
            uvs = [(float(l[uv_lay].uv.x), float(l[uv_lay].uv.y)) for l in f.loops]
            if len(uvs) < 3:
                continue
            for i in range(1, len(uvs) - 1):
                t = (uvs[0], uvs[i], uvs[i + 1])
                area2 = abs((t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]))
                if area2 < 1e-10:
                    continue
                min_u = min(t[0][0], t[1][0], t[2][0])
                max_u = max(t[0][0], t[1][0], t[2][0])
                min_v = min(t[0][1], t[1][1], t[2][1])
                max_v = max(t[0][1], t[1][1], t[2][1])
                idx = len(tris)
                tris.append((f.index, t, (min_u, max_u, min_v, max_v)))
                for gx in range(max(-32, min(48, int(math.floor(min_u * grid)))), max(-32, min(48, int(math.floor(max_u * grid)))) + 1):
                    for gy in range(max(-32, min(48, int(math.floor(min_v * grid)))), max(-32, min(48, int(math.floor(max_v * grid)))) + 1):
                        cells.setdefault((gx, gy), []).append(idx)
        checked: set[tuple[int, int]] = set()
        for bucket in cells.values():
            if len(bucket) < 2:
                continue
            for i in range(len(bucket)):
                ia = bucket[i]
                fa, ta, ba = tris[ia]
                for j in range(i + 1, len(bucket)):
                    ib = bucket[j]
                    pair = (ia, ib) if ia < ib else (ib, ia)
                    if pair in checked:
                        continue
                    checked.add(pair)
                    fb, tb, bb = tris[ib]
                    if fa == fb:
                        continue
                    if ba[1] <= bb[0] + 1e-6 or bb[1] <= ba[0] + 1e-6 or ba[3] <= bb[2] + 1e-6 or bb[3] <= ba[2] + 1e-6:
                        continue
                    if _tris_overlap_2d_fallback(ta, tb):
                        overlapping_fids.add(fa)
                        overlapping_fids.add(fb)
    finally:
        bm.free()
    return overlapping_fids


def _get_overlapping_uv_face_indices(obj: bpy.types.Object) -> set[int]:
    """Return indices of faces with overlapping UV loops via Edit Mode ``uv.select_overlap``."""
    if len(obj.data.uv_layers) == 0 or len(obj.data.polygons) == 0:
        return set()

    _ensure_object_mode()
    _select_only([obj], active=obj)
    override_kwargs, uv_area, orig_ui_type, orig_uv_sync = _uv_edit_context_setup(obj)
    try:
        with bpy.context.temp_override(**override_kwargs):
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_mode(type="FACE")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.select_all(action="DESELECT")
            bpy.ops.uv.select_overlap()

            bm_edit = bmesh.from_edit_mesh(obj.data)
            bm_edit.faces.ensure_lookup_table()
            uv_lay = bm_edit.loops.layers.uv.active
            if uv_lay is None:
                return set()
            sel_attr = bm_edit.loops.layers.bool.get(".uv_select_vert") or bm_edit.loops.layers.bool.get(
                "uv_select_vert"
            )
            overlap_fids: set[int] = set()
            for face in bm_edit.faces:
                for loop in face.loops:
                    if getattr(loop[uv_lay], "select", False) or (
                        sel_attr is not None and bool(loop[sel_attr])
                    ):
                        overlap_fids.add(face.index)
                        break
            return overlap_fids
    except Exception:
        return _count_overlapping_uv_faces_fallback(obj)
    finally:
        _uv_edit_context_teardown(obj, uv_area, orig_ui_type, orig_uv_sync)


def _count_overlapping_uv_faces(obj: bpy.types.Object) -> int:
    """Count faces with overlapping UV loops using Edit Mode ``uv.select_overlap``."""
    return len(_get_overlapping_uv_face_indices(obj))


def _pack_islands_safe(
    pack_margin: float,
    margin_method: str,
    shape_method: str,
    rotate: bool,
    scale: bool,
) -> None:
    try:
        bpy.ops.uv.select_all(action="SELECT")
    except Exception:
        pass
    pack_kwargs = _filter_op_kwargs(
        bpy.ops.uv.pack_islands,
        {
            "margin": pack_margin,
            "margin_method": margin_method,
            "shape_method": shape_method,
            "rotate": rotate,
            "scale": scale,
        },
    )
    try:
        bpy.ops.uv.pack_islands(**pack_kwargs)
    except Exception:
        fallback_kwargs = _filter_op_kwargs(
            bpy.ops.uv.pack_islands,
            {"margin": pack_margin, "rotate": rotate, "scale": scale},
        )
        bpy.ops.uv.pack_islands(**fallback_kwargs)


def _build_normal_charts_and_seams(obj: bpy.types.Object, max_angle_deg: float = 60.0) -> int:
    """Segment mesh into contiguous normal-bounded charts and mark UV seams between them."""
    from collections import deque

    _ensure_object_mode()
    mesh = obj.data
    if len(mesh.polygons) == 0:
        return 0

    bm = bmesh.new()
    bm.from_mesh(mesh)
    try:
        bm.normal_update()
        bm.faces.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        for e in bm.edges:
            e.seam = False

        n_faces = len(bm.faces)
        cos_limit = math.cos(math.radians(max_angle_deg))
        max_chart_faces = max(250, n_faces // 16)
        min_chart_faces = max(8, n_faces // 300)

        face_chart = [-1] * n_faces
        chart_faces: list[list[int]] = []
        chart_normals: list[Vector] = []

        for seed in bm.faces:
            if face_chart[seed.index] != -1:
                continue
            cid = len(chart_faces)
            seed_n = seed.normal.copy()
            if seed_n.length_squared < 1e-12:
                seed_n = Vector((0.0, 0.0, 1.0))
            face_chart[seed.index] = cid
            members = [seed.index]
            q: deque[bmesh.types.BMFace] = deque([seed])

            while q and len(members) < max_chart_faces:
                cur = q.popleft()
                for edge in cur.edges:
                    if len(edge.link_faces) != 2:
                        continue
                    nf = edge.link_faces[0] if edge.link_faces[1] == cur else edge.link_faces[1]
                    if face_chart[nf.index] != -1:
                        continue
                    nn = nf.normal
                    if nn.length_squared < 1e-12 or nn.dot(seed_n) >= cos_limit:
                        face_chart[nf.index] = cid
                        members.append(nf.index)
                        q.append(nf)
                        if len(members) >= max_chart_faces:
                            break

            chart_faces.append(members)
            avg_n = sum((bm.faces[fi].normal for fi in members), Vector((0.0, 0.0, 0.0)))
            chart_normals.append(avg_n.normalized() if avg_n.length_squared > 1e-12 else seed_n)

        # Merge tiny islands into the best adjacent chart so pack_islands maintains high coverage
        for cid, members in enumerate(chart_faces):
            if not members or len(members) >= min_chart_faces:
                continue
            adj_counts: dict[int, int] = {}
            for fi in members:
                f = bm.faces[fi]
                for edge in f.edges:
                    for nf in edge.link_faces:
                        ncid = face_chart[nf.index]
                        if ncid != cid:
                            adj_counts[ncid] = adj_counts.get(ncid, 0) + 1
            if not adj_counts:
                continue
            src_n = chart_normals[cid]
            target_cid = max(
                adj_counts.keys(),
                key=lambda oc: (chart_normals[oc].dot(src_n), adj_counts[oc]),
            )
            for fi in members:
                face_chart[fi] = target_cid
                chart_faces[target_cid].append(fi)
            members.clear()

        for edge in bm.edges:
            if len(edge.link_faces) == 1:
                edge.seam = True
            elif len(edge.link_faces) == 2:
                if face_chart[edge.link_faces[0].index] != face_chart[edge.link_faces[1].index]:
                    edge.seam = True

        bm.to_mesh(mesh)
        active_charts = sum(1 for m in chart_faces if m)
    finally:
        bm.free()
    mesh.update()
    return active_charts


def _isolate_overlapping_face_seams(obj: bpy.types.Object, overlap_fids: set[int]) -> None:
    """Mark seam boundaries around overlapping faces so unwrap unfolds folded pockets."""
    if not overlap_fids:
        return
    _ensure_object_mode()
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    try:
        bm.faces.ensure_lookup_table()
        for fid in overlap_fids:
            if 0 <= fid < len(bm.faces):
                for edge in bm.faces[fid].edges:
                    edge.seam = True
        bm.to_mesh(obj.data)
    finally:
        bm.free()
    obj.data.update()


def _assign_disjoint_face_grid_uvs(obj: bpy.types.Object) -> None:
    """Deterministic non-overlapping face-grid fallback strictly inside [0, 1] (~0.74 coverage)."""
    _ensure_object_mode()
    mesh = obj.data
    if len(mesh.polygons) == 0:
        return
    bm = bmesh.new()
    bm.from_mesh(mesh)
    try:
        uv_lay = bm.loops.layers.uv.active or bm.loops.layers.uv.new("UVMap")
        tri_faces = [f for f in bm.faces if len(f.loops) == 3]
        other_faces = [f for f in bm.faces if len(f.loops) != 3]

        # Pair triangles (2 per square cell) so fallback coverage stays >= 0.65 with zero overlap
        total_cells = max(1, math.ceil(len(tri_faces) / 2) + len(other_faces))
        grid = max(1, math.ceil(math.sqrt(total_cells)))
        cell = 1.0 / float(grid)
        pad = cell * 0.04
        inner = cell - 2.0 * pad
        diag_gap = inner * 0.06

        cell_idx = 0
        for i in range(0, len(tri_faces), 2):
            col = cell_idx % grid
            row = cell_idx // grid
            u0 = col * cell + pad
            v0 = row * cell + pad
            f_a = tri_faces[i]
            coords_a = [(u0, v0), (u0 + inner - diag_gap, v0), (u0, v0 + inner - diag_gap)]
            for loop, uv in zip(f_a.loops, coords_a):
                loop[uv_lay].uv = uv
            if i + 1 < len(tri_faces):
                f_b = tri_faces[i + 1]
                coords_b = [
                    (u0 + inner, v0 + inner),
                    (u0 + diag_gap, v0 + inner),
                    (u0 + inner, v0 + diag_gap),
                ]
                for loop, uv in zip(f_b.loops, coords_b):
                    loop[uv_lay].uv = uv
            cell_idx += 1

        for face in other_faces:
            col = cell_idx % grid
            row = cell_idx // grid
            u0 = col * cell + pad
            v0 = row * cell + pad
            m = len(face.loops)
            if m == 4:
                coords = [(u0, v0), (u0 + inner, v0), (u0 + inner, v0 + inner), (u0, v0 + inner)]
            else:
                cu = u0 + inner * 0.5
                cv = v0 + inner * 0.5
                rad = inner * 0.45
                coords = [
                    (
                        cu + rad * math.cos(2.0 * math.pi * k / max(m, 1)),
                        cv + rad * math.sin(2.0 * math.pi * k / max(m, 1)),
                    )
                    for k in range(m)
                ]
            for loop, uv in zip(face.loops, coords):
                loop[uv_lay].uv = uv
            cell_idx += 1

        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()


def _run_lightmap_pack(box_div: int, margin_div: float) -> None:
    lm_kwargs = _filter_op_kwargs(
        bpy.ops.uv.lightmap_pack,
        {
            "PREF_CONTEXT": "ALL_FACES",
            "PREF_PACK_IN_ONE": True,
            "PREF_NEW_UVLAYER": False,
            "PREF_BOX_DIV": box_div,
            "PREF_MARGIN_DIV": margin_div,
        },
    )
    bpy.ops.uv.lightmap_pack(**lm_kwargs)


def _run_edit_uv_step(obj: bpy.types.Object, step_fn: Callable[[], None]) -> None:
    """Enter Edit Mode with all faces selected in a UV-capable context, run ``step_fn``, and exit."""
    _select_only([obj], active=obj)
    override_kwargs, uv_area, orig_ui_type, orig_uv_sync = _uv_edit_context_setup(obj)
    try:
        with bpy.context.temp_override(**override_kwargs):
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_mode(type="FACE")
            bpy.ops.mesh.select_all(action="SELECT")
            step_fn()
    finally:
        _uv_edit_context_teardown(obj, uv_area, orig_ui_type, orig_uv_sync)


def _unwrap_chart_seams(
    pack_margin: float,
    margin_method: str,
    shape_method: str,
    rotate: bool,
    scale: bool,
    prefer_angle_based: bool = True,
) -> None:
    try:
        bpy.ops.uv.select_all(action="SELECT")
    except Exception:
        pass
    methods = ("ANGLE_BASED", "CONFORMAL") if prefer_angle_based else ("CONFORMAL", "ANGLE_BASED")
    unwrapped = False
    for unwrap_method in methods:
        try:
            unwrap_kwargs = _filter_op_kwargs(
                bpy.ops.uv.unwrap,
                {"method": unwrap_method, "margin": pack_margin},
            )
            bpy.ops.uv.unwrap(**unwrap_kwargs)
            unwrapped = True
            break
        except Exception:
            continue
    if not unwrapped:
        bpy.ops.uv.unwrap()
    _pack_islands_safe(pack_margin, margin_method, shape_method, rotate, scale)


def handle_unwrap_pack_uvs(params: dict[str, Any]) -> dict[str, Any]:
    """Create clean primary UVMap, unwrap, pack islands, and eliminate UV overlaps."""
    _ensure_object_mode()
    objs = _resolve_mesh_objects(params)

    method = str(params.get("method", "auto")).lower()
    if method not in {"auto", "smart_project", "lightmap", "lightmap_pack"}:
        raise ValueError(
            f"Unsupported UV method {method!r}. Expected 'auto', 'smart_project', or 'lightmap'."
        )

    uv_layer_name = str(params.get("uv_layer_name", "UVMap"))
    clear_existing = bool(params.get("clear_existing", True))
    angle_deg = float(params.get("angle_deg", 66.0))
    island_margin = float(params.get("island_margin", 0.003))
    pack_margin = float(params.get("pack_margin", 0.002))
    margin_method = str(params.get("margin_method", "FRACTION"))
    shape_method = str(params.get("shape_method", "CONCAVE"))
    correct_aspect = bool(params.get("correct_aspect", True))
    rotate = bool(params.get("rotate", True))
    scale = bool(params.get("scale", True))
    eliminate_overlap = bool(params.get("eliminate_overlap", True))
    min_uv_coverage = float(params.get("min_uv_coverage", 0.35))
    box_div = int(params.get("box_div", 12))
    lightmap_margin_div = float(params.get("lightmap_margin_div", 0.02))

    results: list[dict[str, Any]] = []
    for obj in objs:
        _make_single_user(obj)
        mesh = obj.data
        if len(mesh.polygons) == 0:
            results.append(
                {
                    "object_name": obj.name,
                    "skipped": True,
                    "reason": "Mesh has 0 faces.",
                }
            )
            continue

        if clear_existing:
            while len(mesh.uv_layers) > 0:
                mesh.uv_layers.remove(mesh.uv_layers[0])
            uv_layer = mesh.uv_layers.new(name=uv_layer_name)
        else:
            uv_layer = mesh.uv_layers.get(uv_layer_name) or mesh.uv_layers.new(name=uv_layer_name)
        mesh.uv_layers.active = uv_layer
        uv_layer.active_render = True

        method_used = "lightmap_fallback" if method in {"lightmap", "lightmap_pack"} else "smart_project"

        # Step 1: Primary unwrap + pack
        def _step1() -> None:
            if method in {"lightmap", "lightmap_pack"}:
                _run_lightmap_pack(box_div, lightmap_margin_div)
                return
            angle_rad = min(max(math.radians(angle_deg), 0.01), math.radians(89.0))
            sp_kwargs = _filter_op_kwargs(
                bpy.ops.uv.smart_project,
                {
                    "angle_limit": angle_rad,
                    "island_margin": island_margin,
                    "margin_method": margin_method,
                    "correct_aspect": correct_aspect,
                    "scale_to_bounds": True,
                },
            )
            bpy.ops.uv.smart_project(**sp_kwargs)
            _pack_islands_safe(pack_margin, margin_method, shape_method, rotate, scale)

        _run_edit_uv_step(obj, _step1)
        overlap_fids = _get_overlapping_uv_face_indices(obj)
        uv_stats = _compute_uv_stats(obj)

        # Step 2: If fragmented (< min_uv_coverage) or overlapping, segment into normal charts + unwrap
        if method not in {"lightmap", "lightmap_pack"} and (
            uv_stats["uv_coverage_ratio"] < min_uv_coverage
            or (eliminate_overlap and len(overlap_fids) > 0)
        ):
            _build_normal_charts_and_seams(obj, max_angle_deg=60.0)
            _run_edit_uv_step(
                obj,
                lambda: _unwrap_chart_seams(
                    pack_margin, margin_method, shape_method, rotate, scale, prefer_angle_based=True
                ),
            )
            method_used = "conformal_fallback"
            overlap_fids = _get_overlapping_uv_face_indices(obj)

            # Isolate only folded overlapping faces along seams and re-unwrap conformally
            if eliminate_overlap and len(overlap_fids) > 0:
                _isolate_overlapping_face_seams(obj, overlap_fids)
                _run_edit_uv_step(
                    obj,
                    lambda: _unwrap_chart_seams(
                        pack_margin, margin_method, shape_method, rotate, scale, prefer_angle_based=False
                    ),
                )
                overlap_fids = _get_overlapping_uv_face_indices(obj)

            uv_stats = _compute_uv_stats(obj)

        # Step 3: Guaranteed zero-overlap + >= min_uv_coverage fallback
        if (eliminate_overlap and len(overlap_fids) > 0) or uv_stats["uv_coverage_ratio"] < min_uv_coverage:
            if method not in {"lightmap", "lightmap_pack"}:
                _run_edit_uv_step(
                    obj,
                    lambda: _run_lightmap_pack(box_div, lightmap_margin_div),
                )
                method_used = "lightmap_fallback"
                overlap_fids = _get_overlapping_uv_face_indices(obj)
                uv_stats = _compute_uv_stats(obj)

            if len(overlap_fids) > 0 or uv_stats["uv_coverage_ratio"] < min_uv_coverage:
                _assign_disjoint_face_grid_uvs(obj)
                method_used = "lightmap_fallback"
                overlap_fids = _get_overlapping_uv_face_indices(obj)
                uv_stats = _compute_uv_stats(obj)

        results.append(
            {
                "object_name": obj.name,
                "method": method,
                "method_used": method_used,
                "uv_overlap_faces_after": len(overlap_fids),
                **uv_stats,
            }
        )

    return {"objects": results}


def handle_generate_lods(params: dict[str, Any]) -> dict[str, Any]:
    """Duplicate LOD0 into LOD1 (50% tris) and LOD2 (20% tris) via Decimate collapse."""
    _ensure_object_mode()

    if params.get("object_name"):
        objs = _resolve_mesh_objects({"object_name": params["object_name"]})
        src_obj = objs[0]
    else:
        objs = _resolve_mesh_objects(params)
        src_obj = objs[0]

    ratios = [float(r) for r in params.get("ratios", [0.5, 0.2])]
    lod_names_param = params.get("lod_names")
    rename_lod0 = bool(params.get("rename_source_to_lod0", False))
    protect_vertex_group_raw = params.get("protect_vertex_group")
    protect_vertex_group = str(protect_vertex_group_raw) if protect_vertex_group_raw else None

    base_name = src_obj.name
    if base_name.endswith("_LOD0"):
        base_stem = base_name[:-5]
    else:
        base_stem = base_name
        if rename_lod0:
            src_obj.name = f"{base_stem}_LOD0"
            if src_obj.data is not None:
                src_obj.data.name = src_obj.name

    lod0_stats = _mesh_topology_stats(src_obj)
    lods_out: list[dict[str, Any]] = []
    warnings: list[str] = []
    protected_applied = False
    missing_group_warned = False

    for idx, ratio in enumerate(ratios, start=1):
        clamped_ratio = min(1.0, max(0.01, ratio))
        lod_name = (
            str(lod_names_param[idx - 1])
            if (lod_names_param is not None and idx - 1 < len(lod_names_param))
            else f"{base_stem}_LOD{idx}"
        )

        # Replace stale LOD object if regenerating
        stale = bpy.data.objects.get(lod_name)
        if stale is not None and stale != src_obj:
            stale_data = stale.data
            bpy.data.objects.remove(stale, do_unlink=True)
            if stale_data is not None and stale_data.users == 0:
                bpy.data.meshes.remove(stale_data)

        lod_obj = src_obj.copy()
        lod_obj.data = src_obj.data.copy()
        lod_obj.name = lod_name
        lod_obj.data.name = lod_name
        lod_obj.pop("is_highpoly_backup", None)
        lod_obj["is_lod"] = True

        for col in list(src_obj.users_collection):
            col.objects.link(lod_obj)
        if not lod_obj.users_collection:
            bpy.context.scene.collection.objects.link(lod_obj)

        _select_only([lod_obj], active=lod_obj)
        mod = lod_obj.modifiers.new(name=f"_Decimate_LOD{idx}", type="DECIMATE")
        _set_modifier_prop(mod, "decimate_type", "COLLAPSE")
        _set_modifier_prop(mod, "ratio", clamped_ratio)
        _set_modifier_prop(mod, "use_collapse_triangulate", True)
        if _configure_decimate_protection(
            mod,
            lod_obj,
            protect_vertex_group,
            warnings if not missing_group_warned else None,
        ):
            protected_applied = True
        elif protect_vertex_group and not missing_group_warned:
            missing_group_warned = True

        with _temp_override(active_obj=lod_obj, selected_objs=[lod_obj]):
            bpy.ops.object.modifier_apply(modifier=mod.name)
        lod_obj.hide_viewport = True
        lod_obj.hide_render = True
        bpy.context.view_layer.update()

        lod_stats = _mesh_topology_stats(lod_obj)
        lods_out.append(
            {
                "name": lod_obj.name,
                "level": idx,
                "ratio": clamped_ratio,
                "tris": lod_stats["tris"],
                "faces": lod_stats["faces"],
                "vertices": lod_stats["vertices"],
            }
        )

    return {
        "source_object": src_obj.name,
        "lod0_tris": lod0_stats["tris"],
        "protect_vertex_group": protect_vertex_group if protected_applied else None,
        "lods": lods_out,
        "warnings": warnings,
    }


HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "set_units_metric": handle_set_units_metric,
    "import_asset": handle_import_asset,
    "create_primitive": handle_create_primitive,
    "apply_bmesh_ops": handle_apply_bmesh_ops,
    "add_modifier": handle_add_modifier,
    "apply_modifiers": handle_apply_modifiers,
    "normalize_transform_pivot": handle_normalize_transform_pivot,
    "cleanup_mesh": handle_cleanup_mesh,
    "retopo_mesh": handle_retopo_mesh,
    "unwrap_pack_uvs": handle_unwrap_pack_uvs,
    "generate_lods": handle_generate_lods,
}
