"""Deterministic geometric, UV, material, and rigging QA validator for Blender 4.3+ / 5.0."""

from __future__ import annotations

import math
import os
import re
from collections import deque
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Vector


_EPS_AREA = 1e-8
_EPS_UV_OOB = 1e-4
_EPS_DUP = 1e-5
_EPS_WEIGHT = 1e-6
_LOD_SUFFIX_RE = re.compile(r"_LOD[1-9]\d*$")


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


def _ensure_object_mode() -> tuple[bpy.types.Object | None, str | None]:
    active = bpy.context.view_layer.objects.active
    prev_mode = active.mode if active is not None else None
    if active is not None and active.mode != "OBJECT":
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError:
            pass
    return active, prev_mode


def _restore_mode(prev_active: bpy.types.Object | None, prev_mode: str | None) -> None:
    if prev_active is None or prev_mode is None or prev_mode == "OBJECT":
        return
    try:
        bpy.context.view_layer.objects.active = prev_active
        if prev_active.mode != prev_mode:
            bpy.ops.object.mode_set(mode=prev_mode)
    except (RuntimeError, ReferenceError):
        pass


def _rotation_is_identity(obj: bpy.types.Object, tol: float = 1e-4) -> bool:
    mode = obj.rotation_mode
    if mode == "QUATERNION":
        q = obj.rotation_quaternion.normalized()
        return q.angle <= tol
    if mode == "AXIS_ANGLE":
        return abs(obj.rotation_axis_angle[0]) <= tol
    return all(abs(c) <= tol for c in obj.rotation_euler)


def _has_unapplied_transform(obj: bpy.types.Object, tol: float = 1e-4) -> bool:
    if any(abs(c) > tol for c in obj.location):
        return True
    if not _rotation_is_identity(obj, tol=tol):
        return True
    if any(abs(s - 1.0) > tol for s in obj.scale):
        return True
    return False


def _segments_intersect_2d(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
    eps: float = 1e-6,
) -> bool:
    """Strict interior 2D segment-segment intersection test."""
    def cross(ax: float, ay: float, bx: float, by: float) -> float:
        return ax * by - ay * bx

    r_x, r_y = p2[0] - p1[0], p2[1] - p1[1]
    s_x, s_y = p4[0] - p3[0], p4[1] - p3[1]
    denom = cross(r_x, r_y, s_x, s_y)
    if abs(denom) < 1e-12:
        return False
    qp_x, qp_y = p3[0] - p1[0], p3[1] - p1[1]
    t = cross(qp_x, qp_y, s_x, s_y) / denom
    u = cross(qp_x, qp_y, r_x, r_y) / denom
    return eps < t < 1.0 - eps and eps < u < 1.0 - eps


def _point_in_tri_2d(
    pt: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    eps: float = 1e-5,
) -> bool:
    px, py = pt
    d1 = (px - b[0]) * (a[1] - b[1]) - (a[0] - b[0]) * (py - b[1])
    d2 = (px - c[0]) * (b[1] - c[1]) - (b[0] - c[0]) * (py - c[1])
    d3 = (px - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (py - a[1])
    return (d1 > eps and d2 > eps and d3 > eps) or (d1 < -eps and d2 < -eps and d3 < -eps)


def _tris_overlap_2d(
    t1: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    t2: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> bool:
    edges1 = ((t1[0], t1[1]), (t1[1], t1[2]), (t1[2], t1[0]))
    edges2 = ((t2[0], t2[1]), (t2[1], t2[2]), (t2[2], t2[0]))
    for e1a, e1b in edges1:
        for e2a, e2b in edges2:
            if _segments_intersect_2d(e1a, e1b, e2a, e2b):
                return True
    c1 = ((t1[0][0] + t1[1][0] + t1[2][0]) / 3.0, (t1[0][1] + t1[1][1] + t1[2][1]) / 3.0)
    if _point_in_tri_2d(c1, t2[0], t2[1], t2[2]):
        return True
    c2 = ((t2[0][0] + t2[1][0] + t2[2][0]) / 3.0, (t2[0][1] + t2[1][1] + t2[2][1]) / 3.0)
    if _point_in_tri_2d(c2, t1[0], t1[1], t1[2]):
        return True
    return False


def _fallback_uv_overlap_check(objs: list[bpy.types.Object]) -> bool:
    """Pure-Python spatial-grid 2D UV triangle overlap detector."""
    grid_size = 16
    cells: dict[tuple[int, int], list[int]] = {}
    tris: list[
        tuple[
            int,
            tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
            tuple[float, float, float, float],
        ]
    ] = []

    for obj_idx, obj in enumerate(objs):
        bm = bmesh.new()
        try:
            bm.from_mesh(obj.data)
            uv_layer = bm.loops.layers.uv.active
            if uv_layer is None:
                continue
            for face in bm.faces:
                uvs = [(loop[uv_layer].uv.x, loop[uv_layer].uv.y) for loop in face.loops]
                if len(uvs) < 3:
                    continue
                for i in range(1, len(uvs) - 1):
                    t = (uvs[0], uvs[i], uvs[i + 1])
                    area2 = abs(
                        (t[1][0] - t[0][0]) * (t[2][1] - t[0][1])
                        - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])
                    )
                    if area2 < 1e-10:
                        continue
                    min_u = min(t[0][0], t[1][0], t[2][0])
                    max_u = max(t[0][0], t[1][0], t[2][0])
                    min_v = min(t[0][1], t[1][1], t[2][1])
                    max_v = max(t[0][1], t[1][1], t[2][1])
                    tri_idx = len(tris)
                    tris.append((face.index + obj_idx * 1_000_000, t, (min_u, max_u, min_v, max_v)))
                    gx0 = max(-32, min(48, int(math.floor(min_u * grid_size))))
                    gx1 = max(-32, min(48, int(math.floor(max_u * grid_size))))
                    gy0 = max(-32, min(48, int(math.floor(min_v * grid_size))))
                    gy1 = max(-32, min(48, int(math.floor(max_v * grid_size))))
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            cells.setdefault((gx, gy), []).append(tri_idx)
        finally:
            bm.free()

    checked: set[tuple[int, int]] = set()
    for bucket in cells.values():
        n = len(bucket)
        if n < 2:
            continue
        for i in range(n):
            idx_a = bucket[i]
            fid_a, tri_a, box_a = tris[idx_a]
            for j in range(i + 1, n):
                idx_b = bucket[j]
                if idx_a == idx_b:
                    continue
                pair = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
                if pair in checked:
                    continue
                checked.add(pair)
                fid_b, tri_b, box_b = tris[idx_b]
                if fid_a == fid_b:
                    continue
                if (
                    box_a[1] <= box_b[0] + 1e-6
                    or box_b[1] <= box_a[0] + 1e-6
                    or box_a[3] <= box_b[2] + 1e-6
                    or box_b[3] <= box_a[2] + 1e-6
                ):
                    continue
                if _tris_overlap_2d(tri_a, tri_b):
                    return True
    return False


def _detect_uv_overlap_edit_mode(obj: bpy.types.Object) -> tuple[bool, bool]:
    """Run bpy.ops.uv.select_overlap() safely with temp_override.

    Returns (has_overlap, operator_succeeded).
    """
    if len(obj.data.uv_layers) == 0 or len(obj.data.polygons) == 0:
        return False, True

    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    prev_selected = [o for o in view_layer.objects if o.select_get()]
    prev_active = view_layer.objects.active
    orig_uv_sync = getattr(scene.tool_settings, "use_uv_select_sync", False)

    screen = getattr(bpy.context, "screen", None)
    uv_area = None
    orig_ui_type = None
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

    try:
        for o in prev_selected:
            o.select_set(False)
        obj.select_set(True)
        view_layer.objects.active = obj

        override_kwargs: dict[str, Any] = {
            "scene": scene,
            "view_layer": view_layer,
            "active_object": obj,
            "object": obj,
            "selected_objects": [obj],
            "selected_editable_objects": [obj],
        }
        window = getattr(bpy.context, "window", None)
        if window is not None:
            override_kwargs["window"] = window
        if uv_area is not None:
            override_kwargs["area"] = uv_area
        if region is not None:
            override_kwargs["region"] = region

        with bpy.context.temp_override(**override_kwargs):
            scene.tool_settings.use_uv_select_sync = False
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_mode(type="FACE")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.uv.select_all(action="DESELECT")
            bpy.ops.uv.select_overlap()

            bm_edit = bmesh.from_edit_mesh(obj.data)
            uv_lay = bm_edit.loops.layers.uv.active
            overlap = False
            if uv_lay is not None:
                sel_attr = bm_edit.loops.layers.bool.get(".uv_select_vert") or bm_edit.loops.layers.bool.get(
                    "uv_select_vert"
                )
                for face in bm_edit.faces:
                    for loop in face.loops:
                        uv_data = loop[uv_lay]
                        if getattr(uv_data, "select", False):
                            overlap = True
                            break
                        if sel_attr is not None and bool(loop[sel_attr]):
                            overlap = True
                            break
                    if overlap:
                        break
            bpy.ops.object.mode_set(mode="OBJECT")
            return overlap, True
    except Exception:
        try:
            if obj.mode != "OBJECT":
                bpy.ops.object.mode_set(mode="OBJECT")
        except Exception:
            pass
        return False, False
    finally:
        try:
            scene.tool_settings.use_uv_select_sync = orig_uv_sync
        except Exception:
            pass
        if uv_area is not None and orig_ui_type is not None:
            try:
                uv_area.ui_type = orig_ui_type
            except (TypeError, AttributeError):
                pass
        try:
            for o in view_layer.objects:
                o.select_set(o in prev_selected)
            view_layer.objects.active = prev_active
        except Exception:
            pass


def _check_uv_overlap(objs: list[bpy.types.Object]) -> bool:
    for obj in objs:
        overlap, ok = _detect_uv_overlap_edit_mode(obj)
        if not ok:
            return _fallback_uv_overlap_check(objs)
        if overlap:
            return True
    return False


def _trace_non_color_targets(mat: bpy.types.Material) -> list[str]:
    """Verify texture nodes feeding Normal/Roughness/Metallic/AO/Bump use Non-Color."""
    errors: list[str] = []
    nt = getattr(mat, "node_tree", None)
    if nt is None:
        return errors

    non_color_inputs = {
        "Normal",
        "Roughness",
        "Metallic",
        "Specular IOR Level",
        "Specular",
        "Coat Roughness",
        "Coat Normal",
        "Anisotropic",
        "Anisotropic Rotation",
        "Alpha",
        "Occlusion",
        "Height",
        "Distance",
        "Displacement",
        "Scale",
    }
    color_inputs = {"Base Color", "Emission Color", "Emission", "Subsurface Color", "Coat Tint"}

    for node in nt.nodes:
        if node.type != "TEX_IMAGE":
            continue
        img = getattr(node, "image", None)
        if img is None:
            continue

        # BFS downstream from this TEX_IMAGE node to shader/output sinks
        visited: set[Any] = set()
        queue: deque[Any] = deque()
        for out_sock in node.outputs:
            for link in out_sock.links:
                queue.append((link.to_node, link.to_socket))

        feeds_non_color = False
        feeds_color = False
        while queue:
            cur_node, cur_sock = queue.popleft()
            key = (cur_node.as_pointer(), cur_sock.name)
            if key in visited:
                continue
            visited.add(key)

            if cur_node.type in ("NORMAL_MAP", "BUMP", "DISPLACEMENT"):
                feeds_non_color = True
                continue
            if cur_node.type == "BSDF_PRINCIPLED" or "glTF" in cur_node.bl_idname:
                if cur_sock.name in non_color_inputs:
                    feeds_non_color = True
                elif cur_sock.name in color_inputs:
                    feeds_color = True
                continue

            for out_sock in cur_node.outputs:
                for link in out_sock.links:
                    queue.append((link.to_node, link.to_socket))

        if feeds_non_color and not feeds_color:
            cs_name = getattr(getattr(img, "colorspace_settings", None), "name", "")
            if cs_name not in {"Non-Color", "Raw", "Generic Data"}:
                errors.append(
                    f"{mat.name}:{img.name} (expected Non-Color, got '{cs_name}')"
                )
    return errors


def _inspect_materials(objs: list[bpy.types.Object]) -> dict[str, Any]:
    material_slot_count = 0
    empty_material_slots = 0
    unassigned_faces = 0
    used_materials: dict[str, bpy.types.Material] = {}

    for obj in objs:
        slots = obj.material_slots
        material_slot_count += len(slots)
        for slot in slots:
            if slot.material is None:
                empty_material_slots += 1
            else:
                used_materials[slot.material.name] = slot.material

        polys = obj.data.polygons
        if len(slots) == 0:
            unassigned_faces += len(polys)
        else:
            for poly in polys:
                idx = poly.material_index
                if idx < 0 or idx >= len(slots) or slots[idx].material is None:
                    unassigned_faces += 1

    uses_principled = len(used_materials) > 0
    missing_images: list[str] = []
    colorspace_errors: list[str] = []

    for mat in used_materials.values():
        use_nodes = getattr(mat, "use_nodes", True)
        nt = getattr(mat, "node_tree", None)
        if not use_nodes or nt is None:
            uses_principled = False
            continue

        if not any(n.type == "BSDF_PRINCIPLED" for n in nt.nodes):
            uses_principled = False

        for node in nt.nodes:
            if node.type != "TEX_IMAGE":
                continue
            img = getattr(node, "image", None)
            if img is None:
                missing_images.append(f"{mat.name}:{node.name}:<none>")
                continue
            if img.packed_file is None and img.source == "FILE":
                abs_path = bpy.path.abspath(img.filepath) if img.filepath else ""
                has_pixels = img.size[0] > 0 and img.size[1] > 0
                if not has_pixels or (abs_path and not os.path.exists(abs_path)):
                    missing_images.append(f"{mat.name}:{img.name}")

        colorspace_errors.extend(_trace_non_color_targets(mat))

    return {
        "material_slot_count": material_slot_count,
        "empty_material_slots": empty_material_slots,
        "unassigned_faces": unassigned_faces,
        "uses_principled_bsdf": uses_principled,
        "missing_image_textures": len(missing_images),
        "non_color_colorspace_errors": len(colorspace_errors),
        "_missing_image_details": missing_images,
        "_colorspace_error_details": colorspace_errors,
    }


def _find_armatures(objs: list[bpy.types.Object]) -> list[bpy.types.Object]:
    found: dict[str, bpy.types.Object] = {}
    for obj in objs:
        if obj.parent is not None and obj.parent.type == "ARMATURE":
            found[obj.parent.name] = obj.parent
        for mod in obj.modifiers:
            if mod.type == "ARMATURE" and mod.object is not None and mod.object.type == "ARMATURE":
                found[mod.object.name] = mod.object
    if not found:
        for obj in bpy.context.scene.objects:
            if obj.type == "ARMATURE":
                found[obj.name] = obj
    return list(found.values())


def _inspect_rigging(objs: list[bpy.types.Object], check_rigging: bool) -> dict[str, Any] | None:
    armatures = _find_armatures(objs)
    if not armatures and not check_rigging:
        return None

    has_armature = len(armatures) > 0
    bone_names: set[str] = set()
    bone_count = 0
    for arm in armatures:
        bone_count += len(arm.data.bones)
        for bone in arm.data.bones:
            bone_names.add(bone.name)

    unweighted_verts = 0
    verts_exceeding_4 = 0

    for obj in objs:
        # Map vertex group index -> whether it corresponds to a bone (or all groups if no bone names)
        vgroups = obj.vertex_groups
        relevant_indices = {
            vg.index for vg in vgroups if not bone_names or vg.name in bone_names
        }
        for vert in obj.data.vertices:
            active_weights = 0
            total_w = 0.0
            for g in vert.groups:
                if g.group in relevant_indices and g.weight > _EPS_WEIGHT:
                    active_weights += 1
                    total_w += g.weight
            if total_w <= _EPS_WEIGHT:
                unweighted_verts += 1
            if active_weights > 4:
                verts_exceeding_4 += 1

    return {
        "has_armature": has_armature,
        "bone_count": bone_count,
        "unweighted_vertex_count": unweighted_verts,
        "verts_exceeding_4_bones": verts_exceeding_4,
    }


def _compute_score(
    *,
    poly_budget_tris: int,
    require_watertight: bool,
    topology: dict[str, Any],
    normals: dict[str, Any],
    transform: dict[str, Any],
    uvs: dict[str, Any],
    materials: dict[str, Any],
    rigging: dict[str, Any] | None,
    pivot_ok: bool,
    dims_ok: bool,
    violations: list[str],
) -> float:
    face_count = max(1, topology["face_count"])
    edge_count = max(1, topology["edge_count"])
    vert_count = max(1, topology["vertex_count"])

    # 1. Topology (35 pts)
    topo_score = 35.0
    if topology["non_manifold_edge_count"] > 0:
        ratio = min(1.0, topology["non_manifold_edge_count"] / max(5.0, edge_count * 0.05))
        topo_score -= 2.0 + 10.0 * ratio
    if require_watertight and topology["boundary_edge_count"] > 0:
        ratio = min(1.0, topology["boundary_edge_count"] / max(5.0, edge_count * 0.05))
        topo_score -= 1.5 + 6.5 * ratio
    if topology["triangle_count"] > poly_budget_tris:
        over = (topology["triangle_count"] - poly_budget_tris) / max(1.0, float(poly_budget_tris))
        topo_score -= 2.0 + 6.0 * min(1.0, over)
    if topology["ngon_count"] > 0:
        topo_score -= 1.0 + 3.0 * min(1.0, topology["ngon_count"] / max(1.0, face_count * 0.1))
    degen_count = (
        topology["wire_edge_count"]
        + topology["loose_vertex_count"]
        + topology["loose_face_count"]
        + topology["zero_area_face_count"]
        + topology["duplicate_vertex_clusters"]
    )
    if degen_count > 0:
        topo_score -= min(6.0, 0.5 + 5.5 * min(1.0, degen_count / max(10.0, vert_count * 0.02)))
    topo_score = max(0.0, topo_score)

    # 2. Normals (15 pts)
    norm_score = 15.0
    if normals["flipped_or_inconsistent_faces"] > 0:
        ratio = min(1.0, normals["flipped_or_inconsistent_faces"] / face_count)
        norm_score -= 3.0 + 12.0 * ratio
    if (
        require_watertight
        and topology["boundary_edge_count"] == 0
        and topology["non_manifold_edge_count"] == 0
        and normals["winding_volume_sign"] < 0.0
    ):
        norm_score -= 5.0
    norm_score = max(0.0, norm_score)

    # 3. Transform & Scale (15 pts)
    if transform["has_nan_or_inf_coords"]:
        xform_score = 0.0
    else:
        xform_score = 15.0
        if transform["unapplied_transforms"]:
            xform_score -= 5.0
        if not pivot_ok:
            xform_score -= 5.0
        if not dims_ok:
            xform_score -= 5.0

    # 4. UVs (20 pts)
    if not uvs["has_uv_map"]:
        uv_score = 0.0
    else:
        uv_score = 20.0
        if uvs["missing_uv_faces"] > 0:
            uv_score -= 1.5 + 4.5 * min(1.0, uvs["missing_uv_faces"] / face_count)
        if uvs["out_of_bounds_loops"] > 0:
            uv_score -= 1.5 + 4.5 * min(1.0, uvs["out_of_bounds_loops"] / max(1.0, face_count * 3.0))
        if uvs["has_uv_overlap"]:
            uv_score -= 4.0
        if uvs["uv_coverage_ratio"] < 0.35:
            uv_score -= 4.0 * max(0.0, (0.35 - uvs["uv_coverage_ratio"]) / 0.35)
        uv_score = max(0.0, uv_score)

    # 5. Materials (15 pts)
    if materials["material_slot_count"] == 0:
        mat_score = 0.0
    else:
        mat_score = 15.0
        if materials["empty_material_slots"] > 0:
            mat_score -= 3.0
        if materials["unassigned_faces"] > 0:
            mat_score -= 4.0 * min(1.0, 0.25 + materials["unassigned_faces"] / face_count)
        if not materials["uses_principled_bsdf"]:
            mat_score -= 3.0
        if materials["missing_image_textures"]:
            mat_score -= 3.0
        if materials["non_color_colorspace_errors"]:
            mat_score -= 2.0
        mat_score = max(0.0, mat_score)

    # 6. Rigging deduction if active
    rig_penalty = 0.0
    if rigging is not None:
        if not rigging["has_armature"]:
            rig_penalty += 10.0
        else:
            if rigging["bone_count"] == 0:
                rig_penalty += 5.0
            if rigging["unweighted_vertex_count"] > 0:
                rig_penalty += 1.0 + 4.0 * min(1.0, rigging["unweighted_vertex_count"] / vert_count)
            if rigging["verts_exceeding_4_bones"] > 0:
                rig_penalty += 1.0 + 4.0 * min(1.0, rigging["verts_exceeding_4_bones"] / vert_count)

    total = max(0.0, min(100.0, topo_score + norm_score + xform_score + uv_score + mat_score - rig_penalty))
    if violations and total >= 100.0:
        total = 99.9
    return round(total, 2)


def handle_validate_qa(params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run deterministic geometric, UV, material, and rigging QA checks."""
    opts = params or {}
    object_names: list[str] | None = opts.get("object_names")
    poly_budget_tris = int(opts.get("poly_budget_tris", 15000))
    require_watertight = bool(opts.get("require_watertight", True))
    expected_dimensions_m: list[float] | None = opts.get("expected_dimensions_m")
    dim_tolerance_ratio = float(opts.get("dim_tolerance_ratio", 0.25))
    check_primary_dim_only = bool(opts.get("check_primary_dim_only", False))
    raw_primary_axis = opts.get("primary_dim_axis")
    primary_dim_axis: int | None = int(raw_primary_axis) if raw_primary_axis is not None else None
    pivot_mode = str(opts.get("pivot_mode", "bottom_center"))
    check_rigging = bool(opts.get("check_rigging", False))
    allow_ngons = bool(opts.get("allow_ngons", False))
    require_uvs = bool(opts.get("require_uvs", True))
    require_materials = bool(opts.get("require_materials", True))
    asset_name_override = opts.get("asset_name")

    if primary_dim_axis is not None and primary_dim_axis not in (0, 1, 2):
        raise ValueError(f"Unsupported primary_dim_axis: {primary_dim_axis} (expected 0, 1, 2, or None)")
    if pivot_mode not in {"bottom_center", "centroid"}:
        raise ValueError(f"Unsupported pivot_mode: {pivot_mode}")

    prev_active, prev_mode = _ensure_object_mode()
    try:
        bpy.context.view_layer.update()
        objs = _collect_target_meshes(object_names)

        if not objs:
            return {
                "passed": False,
                "asset_name": str(asset_name_override or "empty_scene"),
                "object_count": 0,
                "topology": {
                    "vertex_count": 0,
                    "edge_count": 0,
                    "face_count": 0,
                    "triangle_count": 0,
                    "quad_count": 0,
                    "ngon_count": 0,
                    "non_manifold_edge_count": 0,
                    "boundary_edge_count": 0,
                    "wire_edge_count": 0,
                    "loose_vertex_count": 0,
                    "loose_face_count": 0,
                    "zero_area_face_count": 0,
                    "duplicate_vertex_clusters": 0,
                },
                "normals": {
                    "flipped_or_inconsistent_faces": 0,
                    "winding_volume_sign": 0.0,
                },
                "transform_and_scale": {
                    "unapplied_transforms": False,
                    "dimensions_meters": [0.0, 0.0, 0.0],
                    "min_z_meters": 0.0,
                    "pivot_at_bottom_center": False,
                    "has_nan_or_inf_coords": False,
                },
                "uvs": {
                    "has_uv_map": False,
                    "uv_layer_count": 0,
                    "missing_uv_faces": 0,
                    "out_of_bounds_loops": 0,
                    "has_uv_overlap": False,
                    "uv_coverage_ratio": 0.0,
                },
                "materials": {
                    "material_slot_count": 0,
                    "empty_material_slots": 0,
                    "unassigned_faces": 0,
                    "uses_principled_bsdf": False,
                    "missing_image_textures": 0,
                    "non_color_colorspace_errors": 0,
                },
                "rigging": None,
                "violations": ["No target mesh objects found in scene"],
                "score": 0.0,
            }

        asset_name = str(asset_name_override or objs[0].name)

        # Accumulators
        vertex_count = 0
        edge_count = 0
        face_count = 0
        triangle_count = 0
        quad_count = 0
        ngon_count = 0
        non_manifold_edge_count = 0
        boundary_edge_count = 0
        wire_edge_count = 0
        loose_vertex_count = 0
        loose_face_count = 0
        zero_area_face_count = 0
        duplicate_vertex_clusters = 0

        flipped_faces = 0
        total_signed_volume = 0.0

        unapplied_transforms = False
        has_nan_or_inf = False
        world_mins = Vector((float("inf"), float("inf"), float("inf")))
        world_maxs = Vector((float("-inf"), float("-inf"), float("-inf")))

        has_uv_map = True
        uv_layer_counts: list[int] = []
        missing_uv_faces = 0
        out_of_bounds_loops = 0
        total_uv_area = 0.0

        for obj in objs:
            if _has_unapplied_transform(obj):
                unapplied_transforms = True

            mw = obj.matrix_world
            for r in range(4):
                for c in range(4):
                    if not math.isfinite(mw[r][c]):
                        has_nan_or_inf = True

            uv_layer_counts.append(len(obj.data.uv_layers))
            if len(obj.data.uv_layers) == 0:
                has_uv_map = False

            bm = bmesh.new()
            bm_copy = None
            try:
                bm.from_mesh(obj.data)
                bm.verts.ensure_lookup_table()
                bm.edges.ensure_lookup_table()
                bm.faces.ensure_lookup_table()
                bm.normal_update()

                vertex_count += len(bm.verts)
                edge_count += len(bm.edges)
                face_count += len(bm.faces)

                for v in bm.verts:
                    if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z)):
                        has_nan_or_inf = True
                    else:
                        wp = mw @ v.co
                        if math.isfinite(wp.x) and math.isfinite(wp.y) and math.isfinite(wp.z):
                            world_mins.x = min(world_mins.x, wp.x)
                            world_mins.y = min(world_mins.y, wp.y)
                            world_mins.z = min(world_mins.z, wp.z)
                            world_maxs.x = max(world_maxs.x, wp.x)
                            world_maxs.y = max(world_maxs.y, wp.y)
                            world_maxs.z = max(world_maxs.z, wp.z)
                        else:
                            has_nan_or_inf = True

                    if len(v.link_edges) == 0:
                        loose_vertex_count += 1

                for e in bm.edges:
                    lf_count = len(e.link_faces)
                    if lf_count == 0:
                        wire_edge_count += 1
                    elif lf_count == 1:
                        boundary_edge_count += 1
                    elif lf_count > 2:
                        non_manifold_edge_count += 1

                uv_layer = bm.loops.layers.uv.active
                for f in bm.faces:
                    nv = len(f.verts)
                    if nv >= 3:
                        triangle_count += nv - 2
                    if nv == 4:
                        quad_count += 1
                    elif nv > 4:
                        ngon_count += 1

                    if len(f.edges) > 0 and all(e.is_boundary for e in f.edges):
                        loose_face_count += 1

                    area = f.calc_area()
                    if not math.isfinite(area) or area < _EPS_AREA:
                        zero_area_face_count += 1

                    if uv_layer is None:
                        missing_uv_faces += 1
                    else:
                        uvs = []
                        for loop in f.loops:
                            uv = loop[uv_layer].uv
                            u, v = uv.x, uv.y
                            uvs.append((u, v))
                            if not (math.isfinite(u) and math.isfinite(v)):
                                out_of_bounds_loops += 1
                            elif (
                                u < -_EPS_UV_OOB
                                or u > 1.0 + _EPS_UV_OOB
                                or v < -_EPS_UV_OOB
                                or v > 1.0 + _EPS_UV_OOB
                            ):
                                out_of_bounds_loops += 1

                        if uvs:
                            us = [p[0] for p in uvs]
                            vs = [p[1] for p in uvs]
                            if (
                                (max(us) - min(us) < 1e-7 and max(vs) - min(vs) < 1e-7)
                                and area >= _EPS_AREA
                            ):
                                missing_uv_faces += 1
                            for i in range(1, len(uvs) - 1):
                                tri_area = 0.5 * abs(
                                    (uvs[i][0] - uvs[0][0]) * (uvs[i + 1][1] - uvs[0][1])
                                    - (uvs[i + 1][0] - uvs[0][0]) * (uvs[i][1] - uvs[0][1])
                                )
                                if math.isfinite(tri_area):
                                    total_uv_area += tri_area

                # Read-only duplicate vertex cluster query
                if len(bm.verts) > 0:
                    dup_res = bmesh.ops.find_doubles(bm, verts=list(bm.verts), dist=_EPS_DUP)
                    targetmap = dup_res.get("targetmap", {})
                    if targetmap:
                        duplicate_vertex_clusters += len(set(targetmap.values()))

                # Normals consistency via cloned bmesh
                if len(bm.faces) > 0:
                    bm_copy = bm.copy()
                    bm_copy.faces.ensure_lookup_table()
                    bmesh.ops.recalc_face_normals(bm_copy, faces=list(bm_copy.faces))
                    for f_orig, f_fixed in zip(bm.faces, bm_copy.faces):
                        if (
                            f_orig.normal.length > 1e-8
                            and f_fixed.normal.length > 1e-8
                            and f_orig.normal.dot(f_fixed.normal) < 0.0
                        ):
                            flipped_faces += 1

                if not has_nan_or_inf and len(bm.faces) > 0:
                    # Include scale determinant sign in case of unapplied negative scale
                    det_sign = 1.0 if mw.to_3x3().determinant() >= 0.0 else -1.0
                    vol = bm.calc_volume(signed=True) * det_sign
                    if math.isfinite(vol):
                        total_signed_volume += vol
            finally:
                if bm_copy is not None:
                    bm_copy.free()
                bm.free()

        if not math.isfinite(world_mins.x):
            world_mins = Vector((0.0, 0.0, 0.0))
            world_maxs = Vector((0.0, 0.0, 0.0))

        dims = [
            round(max(0.0, world_maxs.x - world_mins.x), 6),
            round(max(0.0, world_maxs.y - world_mins.y), 6),
            round(max(0.0, world_maxs.z - world_mins.z), 6),
        ]
        min_z = round(world_mins.z, 6)
        center_x = (world_mins.x + world_maxs.x) * 0.5
        center_y = (world_mins.y + world_maxs.y) * 0.5
        center_z = (world_mins.z + world_maxs.z) * 0.5

        max_dim = max(dims) if dims else 0.0
        pivot_tol = max(0.01, max_dim * 0.01)
        pivot_at_bottom_center = (
            abs(min_z) <= pivot_tol
            and abs(center_x) <= pivot_tol
            and abs(center_y) <= pivot_tol
        )
        pivot_at_centroid = (
            abs(center_x) <= pivot_tol
            and abs(center_y) <= pivot_tol
            and abs(center_z) <= pivot_tol
        )
        pivot_ok = pivot_at_bottom_center if pivot_mode == "bottom_center" else pivot_at_centroid

        dims_ok = True
        dim_errors: list[str] = []
        if expected_dimensions_m is not None:
            if len(expected_dimensions_m) != 3:
                raise ValueError("expected_dimensions_m must be a 3-element [x, y, z] list")
            if check_primary_dim_only:
                if primary_dim_axis is not None:
                    axis_name = ("X", "Y", "Z")[primary_dim_axis]
                    actual = dims[primary_dim_axis]
                    expected = float(expected_dimensions_m[primary_dim_axis])
                else:
                    axis_name = "max_dim"
                    actual = max(dims) if dims else 0.0
                    expected = max(float(v) for v in expected_dimensions_m)
                if expected > 1e-6:
                    rel_err = abs(actual - expected) / expected
                    if rel_err > dim_tolerance_ratio:
                        dims_ok = False
                        dim_errors.append(
                            f"{axis_name}={actual:.3f}m vs expected {expected:.3f}m (+-{dim_tolerance_ratio * 100:.0f}%)"
                        )
            else:
                for axis_name, actual, expected in zip(("X", "Y", "Z"), dims, expected_dimensions_m):
                    if expected > 1e-6:
                        rel_err = abs(actual - float(expected)) / float(expected)
                        if rel_err > dim_tolerance_ratio:
                            dims_ok = False
                            dim_errors.append(
                                f"{axis_name}={actual:.3f}m vs expected {float(expected):.3f}m (+-{dim_tolerance_ratio * 100:.0f}%)"
                            )

        winding_sign = (
            1.0 if total_signed_volume > 1e-9 else (-1.0 if total_signed_volume < -1e-9 else 0.0)
        )

        has_uv_overlap = _check_uv_overlap(objs) if has_uv_map else False
        uv_coverage_ratio = round(min(1.0, max(0.0, total_uv_area)), 4)
        uv_layer_count = max(uv_layer_counts, default=0)

        materials_raw = _inspect_materials(objs)
        missing_image_details = materials_raw.pop("_missing_image_details", [])
        colorspace_error_details = materials_raw.pop("_colorspace_error_details", [])
        materials = materials_raw
        rigging = _inspect_rigging(objs, check_rigging=check_rigging)

        topology = {
            "vertex_count": vertex_count,
            "edge_count": edge_count,
            "face_count": face_count,
            "triangle_count": triangle_count,
            "quad_count": quad_count,
            "ngon_count": ngon_count,
            "non_manifold_edge_count": non_manifold_edge_count,
            "boundary_edge_count": boundary_edge_count,
            "wire_edge_count": wire_edge_count,
            "loose_vertex_count": loose_vertex_count,
            "loose_face_count": loose_face_count,
            "zero_area_face_count": zero_area_face_count,
            "duplicate_vertex_clusters": duplicate_vertex_clusters,
        }
        normals = {
            "flipped_or_inconsistent_faces": flipped_faces,
            "winding_volume_sign": winding_sign,
        }
        transform_and_scale = {
            "unapplied_transforms": unapplied_transforms,
            "dimensions_meters": dims,
            "min_z_meters": min_z,
            "pivot_at_bottom_center": pivot_at_bottom_center,
            "has_nan_or_inf_coords": has_nan_or_inf,
        }
        uvs = {
            "has_uv_map": has_uv_map,
            "uv_layer_count": uv_layer_count,
            "missing_uv_faces": missing_uv_faces,
            "out_of_bounds_loops": out_of_bounds_loops,
            "has_uv_overlap": has_uv_overlap,
            "uv_coverage_ratio": uv_coverage_ratio,
        }

        violations: list[str] = []
        if face_count == 0 or vertex_count == 0:
            violations.append("Mesh contains no geometry (0 faces or 0 vertices)")
        if has_nan_or_inf:
            violations.append("Mesh contains NaN or Inf vertex coordinates or transform values")
        if triangle_count > poly_budget_tris:
            violations.append(
                f"Triangle count {triangle_count} exceeds poly budget {poly_budget_tris}"
            )
        if not allow_ngons and ngon_count > 0:
            violations.append(f"Found {ngon_count} n-gon faces (>4 vertices)")
        if non_manifold_edge_count > 0:
            violations.append(
                f"Found {non_manifold_edge_count} non-manifold edges (>2 linked faces)"
            )
        if require_watertight and boundary_edge_count > 0:
            violations.append(
                f"Mesh is not watertight: {boundary_edge_count} open boundary edges"
            )
        if wire_edge_count > 0:
            violations.append(f"Found {wire_edge_count} wire edges (0 linked faces)")
        if loose_vertex_count > 0:
            violations.append(f"Found {loose_vertex_count} loose vertices")
        if loose_face_count > 0 and (require_watertight or face_count > loose_face_count):
            violations.append(f"Found {loose_face_count} isolated loose faces")
        if zero_area_face_count > 0:
            violations.append(f"Found {zero_area_face_count} zero-area degenerate faces")
        if duplicate_vertex_clusters > 0:
            violations.append(
                f"Found {duplicate_vertex_clusters} duplicate/unwelded vertex clusters"
            )
        if flipped_faces > 0:
            violations.append(f"Found {flipped_faces} flipped or inconsistent face normals")
        if (
            require_watertight
            and boundary_edge_count == 0
            and non_manifold_edge_count == 0
            and face_count > 0
            and winding_sign < 0.0
        ):
            violations.append("Closed mesh has negative signed volume (inside-out winding)")

        scene = bpy.context.scene
        if scene.unit_settings.system != "METRIC" or abs(scene.unit_settings.scale_length - 1.0) > 1e-4:
            violations.append(
                f"Scene units not Metric 1.0 (system={scene.unit_settings.system}, scale={scene.unit_settings.scale_length})"
            )
        if unapplied_transforms:
            violations.append("Object(s) have unapplied location, rotation, or scale transforms")
        if not pivot_ok:
            violations.append(
                f"Pivot is not aligned to {pivot_mode} (min_z={min_z:.4f}m, center_xy=({center_x:.4f}, {center_y:.4f}))"
            )
        if not dims_ok:
            violations.append("Dimensions out of tolerance: " + "; ".join(dim_errors))

        if require_uvs:
            if not has_uv_map:
                violations.append("Missing UV map on one or more target mesh objects")
            if missing_uv_faces > 0:
                violations.append(f"Found {missing_uv_faces} faces with missing or collapsed UVs")
            if out_of_bounds_loops > 0:
                violations.append(
                    f"Found {out_of_bounds_loops} UV loops outside normalized [0, 1] bounds"
                )
            if has_uv_overlap:
                violations.append("Detected overlapping UV islands")

        if require_materials:
            if materials["material_slot_count"] == 0:
                violations.append("No material slots assigned")
            if materials["empty_material_slots"] > 0:
                violations.append(f"Found {materials['empty_material_slots']} empty material slots")
            if materials["unassigned_faces"] > 0:
                violations.append(f"Found {materials['unassigned_faces']} faces without a valid material")
            if materials["material_slot_count"] > 0 and not materials["uses_principled_bsdf"]:
                violations.append("One or more materials do not use a Principled BSDF node")
            if missing_image_details:
                violations.append(
                    "Missing/unloaded image textures: "
                    + ", ".join(missing_image_details)
                )
            if colorspace_error_details:
                violations.append(
                    "Non-Color colorspace errors: "
                    + "; ".join(colorspace_error_details)
                )

        if rigging is not None:
            if check_rigging and not rigging["has_armature"]:
                violations.append("Rigging check enabled but no armature found")
            if rigging["has_armature"] and rigging["bone_count"] == 0:
                violations.append("Armature contains 0 bones")
            if rigging["has_armature"] and rigging["unweighted_vertex_count"] > 0:
                violations.append(
                    f"Found {rigging['unweighted_vertex_count']} unweighted vertices on rigged mesh"
                )
            if rigging["has_armature"] and rigging["verts_exceeding_4_bones"] > 0:
                violations.append(
                    f"Found {rigging['verts_exceeding_4_bones']} vertices influenced by >4 bones"
                )

        score = _compute_score(
            poly_budget_tris=poly_budget_tris,
            require_watertight=require_watertight,
            topology=topology,
            normals=normals,
            transform=transform_and_scale,
            uvs=uvs,
            materials=materials,
            rigging=rigging,
            pivot_ok=pivot_ok,
            dims_ok=dims_ok,
            violations=violations,
        )

        return {
            "passed": len(violations) == 0,
            "asset_name": asset_name,
            "object_count": len(objs),
            "topology": topology,
            "normals": normals,
            "transform_and_scale": transform_and_scale,
            "uvs": uvs,
            "materials": materials,
            "rigging": rigging,
            "violations": violations,
            "score": score,
        }
    finally:
        _restore_mode(prev_active, prev_mode)


HANDLERS = {
    "validate_qa": handle_validate_qa,
}
