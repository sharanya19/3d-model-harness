"""Blender PBR baking, CPU albedo de-lighting, material wiring, rigging, and export.

Compatible with Blender 4.3.2 LTS and Blender 5.0+ via ``bpy.app.version`` shims
and RNA property inspection. Designed for 6 GB VRAM safety by baking maps
sequentially, freeing temporary ``FLOAT32`` image buffers after every pass, and
restricting CPU OIDN denoising strictly to Albedo and AO maps.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any, Callable

import bpy
import numpy as np
from mathutils import Vector

# ---------------------------------------------------------------------------
# Version & RNA compatibility helpers
# ---------------------------------------------------------------------------


def _blender_version() -> tuple[int, int, int]:
    """Return ``bpy.app.version`` as a 3-tuple."""
    ver = getattr(bpy.app, "version", (4, 3, 0))
    return (int(ver[0]), int(ver[1]), int(ver[2]))


def _ensure_node_tree(mat: bpy.types.Material) -> bpy.types.NodeTree:
    """Enable and return a material's node tree across Blender 4.x and 5.0+."""
    if hasattr(mat, "use_nodes"):
        try:
            if not mat.use_nodes:
                mat.use_nodes = True
        except Exception:
            pass
    if mat.node_tree is None and hasattr(mat, "use_nodes"):
        mat.use_nodes = True
    if mat.node_tree is None:
        raise RuntimeError(f"Material '{mat.name}' has no node_tree.")
    return mat.node_tree


def _find_principled_bsdf(node_tree: bpy.types.NodeTree | None) -> bpy.types.Node | None:
    """Locate the first Principled BSDF node in ``node_tree``."""
    if node_tree is None:
        return None
    for node in node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def _get_socket(
    sockets: Any,
    candidates: tuple[str, ...],
) -> Any | None:
    """Look up a node socket by candidate names (Blender 4.x vs 5.0 compatible)."""
    for name in candidates:
        if name in sockets:
            return sockets[name]
    return None


def _filter_op_kwargs(op_callable: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter operator kwargs against ``op_callable.get_rna_type().properties``."""
    try:
        rna = op_callable.get_rna_type()
        valid_props = {prop.identifier for prop in rna.properties}
        return {k: v for k, v in kwargs.items() if k in valid_props}
    except Exception:
        return kwargs


def _purge_orphans() -> None:
    """Aggressively purge orphan data-blocks to keep RAM/VRAM minimal."""
    try:
        bpy.data.orphans_purge(
            do_local_ids=True,
            do_linked_ids=True,
            do_recursive=True,
        )
    except TypeError:
        try:
            bpy.data.orphans_purge()
        except Exception:
            pass
    except Exception:
        pass
    gc.collect()


def _ensure_object_mode() -> None:
    """Switch active object to OBJECT mode if currently in another mode."""
    obj = bpy.context.view_layer.objects.active
    if obj is not None and obj.mode != "OBJECT":
        with bpy.context.temp_override(object=obj, active_object=obj):
            bpy.ops.object.mode_set(mode="OBJECT")


def _select_only(objects: list[bpy.types.Object], active: bpy.types.Object | None = None) -> None:
    """Set selection to exactly ``objects`` and set ``active`` object."""
    _ensure_object_mode()
    for obj in bpy.context.view_layer.objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    if active is not None:
        bpy.context.view_layer.objects.active = active
    elif objects:
        bpy.context.view_layer.objects.active = objects[0]


def _resolve_mesh_objects(
    object_names: list[str] | None,
    *,
    exclude_suffixes: tuple[str, ...] = ("_highpoly",),
) -> list[bpy.types.Object]:
    """Resolve explicit object names or fall back to scene MESH objects."""
    if object_names:
        resolved: list[bpy.types.Object] = []
        for name in object_names:
            obj = bpy.data.objects.get(name)
            if obj is None:
                raise ValueError(f"Object '{name}' not found in scene.")
            if obj.type != "MESH":
                raise ValueError(f"Object '{name}' is type '{obj.type}', expected 'MESH'.")
            resolved.append(obj)
        return resolved

    meshes = [
        obj
        for obj in bpy.context.scene.objects
        if obj.type == "MESH" and not any(obj.name.endswith(sfx) for sfx in exclude_suffixes)
    ]
    if not meshes:
        raise ValueError("No target MESH objects found in scene.")
    return meshes


def _world_bbox(objects: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    """Compute combined world-space AABB ``(bb_min, bb_max)`` for ``objects``."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for obj in objects:
        eval_obj = obj.evaluated_get(depsgraph)
        mw = eval_obj.matrix_world
        for corner in eval_obj.bound_box:
            wc = mw @ Vector(corner)
            xs.append(wc.x)
            ys.append(wc.y)
            zs.append(wc.z)
    if not xs:
        return Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 0.0))
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


# ---------------------------------------------------------------------------
# Cycles & image save helpers
# ---------------------------------------------------------------------------


def _configure_cycles_device(scene: bpy.types.Scene, use_gpu: bool) -> tuple[str, list[str]]:
    """Configure Cycles compute device safely for 6 GB VRAM, with CPU fallback."""
    warnings: list[str] = []
    scene.render.engine = "CYCLES"
    if not use_gpu:
        scene.cycles.device = "CPU"
        return "CPU", warnings

    try:
        addon_prefs = bpy.context.preferences.addons.get("cycles")
        if addon_prefs is None:
            scene.cycles.device = "CPU"
            warnings.append("Cycles addon preferences unavailable; using CPU.")
            return "CPU", warnings

        cprefs = addon_prefs.preferences
        for backend in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
            try:
                cprefs.compute_device_type = backend
                if hasattr(cprefs, "refresh_devices"):
                    cprefs.refresh_devices()
                else:
                    cprefs.get_devices()
            except Exception:
                continue

            gpu_devices = [d for d in cprefs.devices if d.type == backend]
            if gpu_devices:
                for dev in cprefs.devices:
                    dev.use = dev.type == backend
                scene.cycles.device = "GPU"
                return backend, warnings

        cprefs.compute_device_type = "NONE"
        scene.cycles.device = "CPU"
        warnings.append("No GPU Cycles backend available; falling back to CPU.")
        return "CPU", warnings
    except Exception as exc:
        scene.cycles.device = "CPU"
        warnings.append(f"GPU setup failed ({exc}); falling back to CPU.")
        return "CPU", warnings


def _configure_oidn(scene: bpy.types.Scene, enabled: bool) -> None:
    """Enable/disable CPU OpenImageDenoise without allocating GPU denoiser VRAM."""
    scene.cycles.use_denoising = bool(enabled)
    if not enabled:
        return
    if hasattr(scene.cycles, "denoiser"):
        try:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
        except Exception:
            pass
    if hasattr(scene.cycles, "denoising_use_gpu"):
        try:
            scene.cycles.denoising_use_gpu = False
        except Exception:
            pass
    if hasattr(scene.cycles, "denoising_input_passes"):
        try:
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        except Exception:
            pass


def _create_bake_image(name: str, resolution: int, colorspace: str) -> bpy.types.Image:
    """Create a temporary ``FLOAT32`` image buffer for Cycles baking."""
    existing = bpy.data.images.get(name)
    if existing is not None:
        bpy.data.images.remove(existing, do_unlink=True)
    img = bpy.data.images.new(
        name=name,
        width=resolution,
        height=resolution,
        alpha=False,
        float_buffer=True,
    )
    img.colorspace_settings.name = colorspace
    return img


def _save_baked_image(img: bpy.types.Image, out_path: Path) -> None:
    """Save a Blender image as 8-bit RGB PNG cleanly without scene tone-mapping."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()


def _save_numpy_png(rgb_u8: np.ndarray, out_path: Path, colorspace: str = "Non-Color") -> None:
    """Write a ``(H, W, 3)`` ``uint8`` array to PNG (PIL if present, else bpy/zlib)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(np.clip(rgb_u8, 0, 255).astype(np.uint8))

    try:
        from PIL import Image as PilImage

        PilImage.fromarray(arr, mode="RGB").save(str(out_path), format="PNG")
        return
    except ImportError:
        pass

    h, w, _ = arr.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = arr.astype(np.float32) / 255.0
    # Blender image buffers are bottom-up whereas PIL/PNG arrays are top-down.
    rgba = np.flipud(rgba)
    tmp_name = f"__tmp_save_{out_path.stem}"
    img = bpy.data.images.new(tmp_name, width=w, height=h, alpha=False, float_buffer=False)
    try:
        img.colorspace_settings.name = colorspace
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(out_path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img, do_unlink=True)


def _load_png_rgb_u8(path: Path) -> np.ndarray:
    """Load an image file as top-down ``(H, W, 3)`` ``uint8`` RGB array."""
    try:
        from PIL import Image as PilImage

        with PilImage.open(str(path)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except ImportError:
        pass

    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        img.colorspace_settings.name = "Non-Color"
        w, h = int(img.size[0]), int(img.size[1])
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        rgb = buf.reshape((h, w, 4))[:, :, :3]
        rgb = np.flipud(rgb)
        return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    finally:
        bpy.data.images.remove(img, do_unlink=True)


# ---------------------------------------------------------------------------
# Color math & NumPy PBR / de-lighting utilities
# ---------------------------------------------------------------------------


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """Convert sRGB ``[0, 1]`` float array to linear light."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    """Convert linear light ``[0, 1]`` float array to sRGB."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def _resize_gray_bilinear(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Pure-NumPy bilinear resize for a 2D array ``(H, W)``."""
    src_h, src_w = arr.shape
    if src_h == target_h and src_w == target_w:
        return arr
    y = np.linspace(0, src_h - 1, target_h, dtype=np.float32)
    x = np.linspace(0, src_w - 1, target_w, dtype=np.float32)
    y0 = np.floor(y).astype(np.int32)
    x0 = np.floor(x).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    wy = (y - y0)[:, None]
    wx = (x - x0)[None, :]

    top = arr[y0[:, None], x0[None, :]] * (1.0 - wx) + arr[y0[:, None], x1[None, :]] * wx
    bot = arr[y1[:, None], x0[None, :]] * (1.0 - wx) + arr[y1[:, None], x1[None, :]] * wx
    return (top * (1.0 - wy) + bot * wy).astype(np.float32)


def _box_blur_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Fast O(H*W) integral-image 2D box blur with edge padding."""
    if radius <= 0:
        return arr
    h, w = arr.shape
    r = min(radius, max(1, min(h, w) // 2))
    padded = np.pad(arr.astype(np.float64), ((r, r), (r, r)), mode="edge")
    cs = np.pad(padded, ((1, 0), (1, 0)), mode="constant", constant_values=0.0)
    cs = cs.cumsum(axis=0).cumsum(axis=1)
    win = (2 * r + 1) ** 2
    out = (
        cs[2 * r + 1 :, 2 * r + 1 :]
        - cs[: -(2 * r + 1), 2 * r + 1 :]
        - cs[2 * r + 1 :, : -(2 * r + 1)]
        + cs[: -(2 * r + 1), : -(2 * r + 1)]
    ) / float(win)
    return out.astype(np.float32)


def _compute_curvature_from_normal(normal_u8: np.ndarray) -> np.ndarray:
    """Estimate normalized surface curvature ``[0, 1]`` from a tangent normal map."""
    n = normal_u8.astype(np.float32) / 255.0 * 2.0 - 1.0
    nx = n[:, :, 0]
    ny = n[:, :, 1]
    dnx = np.gradient(nx, axis=1)
    dny = np.gradient(ny, axis=0)
    div = _box_blur_2d((dnx + dny).astype(np.float32), radius=2)
    return np.clip(0.5 + 1.5 * div, 0.0, 1.0).astype(np.float32)


def _synthesize_pbr_maps(
    *,
    resolution: int,
    ao_path: Path | None,
    normal_path: Path | None,
    albedo_path: Path | None,
    roughness_base: float,
    metallic_base: float,
    ao_roughness_influence: float,
    curvature_roughness_influence: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize non-flat heuristic AO/Roughness/Metallic ``uint8`` maps."""
    if ao_path is not None and ao_path.exists():
        ao_u8 = _load_png_rgb_u8(ao_path)
        ao = ao_u8.mean(axis=2).astype(np.float32) / 255.0
        if ao.shape != (resolution, resolution):
            ao = _resize_gray_bilinear(ao, resolution, resolution)
    else:
        ao = np.ones((resolution, resolution), dtype=np.float32)

    if normal_path is not None and normal_path.exists():
        normal_u8 = _load_png_rgb_u8(normal_path)
        curv = _compute_curvature_from_normal(normal_u8)
        if curv.shape != (resolution, resolution):
            curv = _resize_gray_bilinear(curv, resolution, resolution)
    else:
        curv = np.full((resolution, resolution), 0.5, dtype=np.float32)

    if albedo_path is not None and albedo_path.exists():
        alb = _load_png_rgb_u8(albedo_path).astype(np.float32) / 255.0
        lum = 0.2126 * alb[:, :, 0] + 0.7152 * alb[:, :, 1] + 0.0722 * alb[:, :, 2]
        if lum.shape != (resolution, resolution):
            lum = _resize_gray_bilinear(lum, resolution, resolution)
        lum_smooth = _box_blur_2d(lum, radius=max(2, resolution // 128))
        micro_var = np.clip((lum - lum_smooth) * 0.25, -0.08, 0.08)
    else:
        micro_var = np.zeros((resolution, resolution), dtype=np.float32)

    roughness = (
        float(roughness_base)
        + float(ao_roughness_influence) * (1.0 - ao)
        - float(curvature_roughness_influence) * (curv - 0.5)
        + micro_var
    )
    roughness = np.clip(roughness, 0.04, 0.98)

    if float(metallic_base) <= 1e-4:
        metallic = np.zeros((resolution, resolution), dtype=np.float32)
    else:
        # Slightly reduce metallic response in heavily occluded dirt/crevices.
        metallic = np.clip(float(metallic_base) * (0.85 + 0.15 * ao), 0.0, 1.0)

    ao_gray = np.clip(np.rint(ao * 255.0), 0, 255).astype(np.uint8)
    rough_gray = np.clip(np.rint(roughness * 255.0), 0, 255).astype(np.uint8)
    metal_gray = np.clip(np.rint(metallic * 255.0), 0, 255).astype(np.uint8)
    return ao_gray, rough_gray, metal_gray


# ---------------------------------------------------------------------------
# High-poly material inspection & temporary overrides for clean Cycles bakes
# ---------------------------------------------------------------------------


def _inspect_highpoly_pbr(highpoly: bpy.types.Object) -> dict[str, bool]:
    """Inspect whether ``highpoly`` already carries explicit roughness/metallic data."""
    has_roughness_map = False
    has_metallic_map = False

    for slot in highpoly.material_slots:
        mat = slot.material
        if mat is None or mat.node_tree is None:
            continue
        bsdf = _find_principled_bsdf(mat.node_tree)
        if bsdf is None:
            continue
        r_sock = _get_socket(bsdf.inputs, ("Roughness",))
        if r_sock is not None and r_sock.is_linked:
            has_roughness_map = True
        m_sock = _get_socket(bsdf.inputs, ("Metallic",))
        if m_sock is not None and (m_sock.is_linked or float(m_sock.default_value) > 1e-3):
            has_metallic_map = True

    return {
        "has_roughness_map": has_roughness_map,
        "has_metallic_map": has_metallic_map,
    }


class _TemporaryHighpolyAlbedoSetup:
    """Context manager ensuring vertex colors bake cleanly & Metallic=0 during albedo bake."""

    def __init__(self, highpoly: bpy.types.Object) -> None:
        self.highpoly = highpoly
        self._added_temp_mat: bpy.types.Material | None = None
        self._orig_mats: list[bpy.types.Material | None] = []
        self._saved_metallic: list[tuple[Any, float, list[tuple[Any, Any]]]] = []

    def __enter__(self) -> "_TemporaryHighpolyAlbedoSetup":
        has_any_mat = any(slot.material is not None for slot in self.highpoly.material_slots)
        color_attrs = getattr(self.highpoly.data, "color_attributes", None)
        if not has_any_mat and color_attrs and len(color_attrs) > 0:
            self._orig_mats = [s.material for s in self.highpoly.material_slots]
            attr_name = (
                color_attrs.active_color.name
                if getattr(color_attrs, "active_color", None) is not None
                else color_attrs[0].name
            )
            mat = bpy.data.materials.new(name="__tmp_vcol_bake_mat")
            nt = _ensure_node_tree(mat)
            nt.nodes.clear()
            out = nt.nodes.new("ShaderNodeOutputMaterial")
            bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
            attr = nt.nodes.new("ShaderNodeAttribute")
            attr.attribute_name = attr_name
            nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
            nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
            self.highpoly.data.materials.clear()
            self.highpoly.data.materials.append(mat)
            self._added_temp_mat = mat

        # In Cycles DIFFUSE (COLOR) bake, Metallic=1.0 outputs black diffuse albedo.
        # Temporarily zero Metallic so metallic base colors transfer cleanly.
        for slot in self.highpoly.material_slots:
            mat = slot.material
            if mat is None or mat.node_tree is None:
                continue
            bsdf = _find_principled_bsdf(mat.node_tree)
            if bsdf is None:
                continue
            m_sock = _get_socket(bsdf.inputs, ("Metallic",))
            if m_sock is None:
                continue
            links_backup = [(lnk.from_socket, lnk.to_socket) for lnk in list(m_sock.links)]
            if links_backup or float(m_sock.default_value) > 0.0:
                self._saved_metallic.append((m_sock, float(m_sock.default_value), links_backup))
                for lnk in list(m_sock.links):
                    mat.node_tree.links.remove(lnk)
                m_sock.default_value = 0.0
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for m_sock, orig_val, links_backup in self._saved_metallic:
            m_sock.default_value = orig_val
            nt = m_sock.node.id_data
            for from_s, to_s in links_backup:
                nt.links.new(from_s, to_s)
        if self._added_temp_mat is not None:
            self.highpoly.data.materials.clear()
            for mat in self._orig_mats:
                self.highpoly.data.materials.append(mat)
            bpy.data.materials.remove(self._added_temp_mat, do_unlink=True)


class _TemporaryMetallicEmitSetup:
    """Temporarily routes each highpoly material's Metallic channel to Emission for EMIT bake."""

    def __init__(self, highpoly: bpy.types.Object) -> None:
        self.highpoly = highpoly
        self._restores: list[tuple[bpy.types.NodeTree, list[tuple[Any, Any]], list[bpy.types.Node]]] = []

    def __enter__(self) -> "_TemporaryMetallicEmitSetup":
        for slot in self.highpoly.material_slots:
            mat = slot.material
            if mat is None or mat.node_tree is None:
                continue
            nt = mat.node_tree
            out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
            if out_node is None:
                out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            bsdf = _find_principled_bsdf(nt)
            if out_node is None or bsdf is None:
                continue

            surf_in = out_node.inputs["Surface"]
            orig_links = [(lnk.from_socket, lnk.to_socket) for lnk in list(surf_in.links)]
            for lnk in list(surf_in.links):
                nt.links.remove(lnk)

            emit = nt.nodes.new("ShaderNodeEmission")
            emit.inputs["Strength"].default_value = 1.0
            m_sock = _get_socket(bsdf.inputs, ("Metallic",))
            if m_sock is not None and m_sock.is_linked:
                nt.links.new(m_sock.links[0].from_socket, emit.inputs["Color"])
            else:
                val = float(m_sock.default_value) if m_sock is not None else 0.0
                emit.inputs["Color"].default_value = (val, val, val, 1.0)
            nt.links.new(emit.outputs["Emission"], surf_in)
            self._restores.append((nt, orig_links, [emit]))
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for nt, orig_links, temp_nodes in self._restores:
            out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if out_node is not None:
                surf_in = out_node.inputs["Surface"]
                for lnk in list(surf_in.links):
                    nt.links.remove(lnk)
                for from_s, to_s in orig_links:
                    nt.links.new(from_s, to_s)
            for node in temp_nodes:
                if node.name in nt.nodes:
                    nt.nodes.remove(node)


# ---------------------------------------------------------------------------
# Handler 1: bake_pbr_maps
# ---------------------------------------------------------------------------


def _apply_triangulate_parity(lowpoly: bpy.types.Object) -> None:
    """Apply Triangulate modifier (FIXED/BEAUTY) so MikkTSpace tangents match export."""
    _select_only([lowpoly], active=lowpoly)
    mod = lowpoly.modifiers.new(name="__BakeTriangulate", type="TRIANGULATE")
    mod.quad_method = "FIXED"
    mod.ngon_method = "BEAUTY"
    if hasattr(mod, "keep_custom_normals"):
        mod.keep_custom_normals = True
    with bpy.context.temp_override(object=lowpoly, active_object=lowpoly):
        bpy.ops.object.modifier_apply(modifier=mod.name)


def _execute_bake_with_oom_fallback(
    scene: bpy.types.Scene,
    bake_type: str,
    pass_filter: set[str] | None,
    warnings: list[str],
    bake_objects: list[bpy.types.Object] | None = None,
    active_object: bpy.types.Object | None = None,
) -> None:
    """Run ``bpy.ops.object.bake`` and retry on CPU if GPU Cycles hits VRAM OOM."""
    kwargs: dict[str, Any] = {"type": bake_type}
    if pass_filter is not None:
        kwargs["pass_filter"] = pass_filter
    filtered = _filter_op_kwargs(bpy.ops.object.bake, kwargs)

    def _invoke() -> None:
        if active_object is not None and bake_objects:
            _select_only(bake_objects, active=active_object)
            with bpy.context.temp_override(
                object=active_object,
                active_object=active_object,
                selected_objects=bake_objects,
            ):
                bpy.ops.object.bake(**filtered)
        else:
            bpy.ops.object.bake(**filtered)

    try:
        _invoke()
    except RuntimeError as exc:
        msg = str(exc).lower()
        if scene.cycles.device == "GPU" and any(
            tok in msg for tok in ("cuda", "optix", "hip", "out of memory", "memory")
        ):
            warnings.append(f"Cycles GPU bake '{bake_type}' fell back to CPU: {exc}")
            scene.cycles.device = "CPU"
            _invoke()
        else:
            raise


def handle_bake_pbr_maps(params: dict[str, Any]) -> dict[str, Any]:
    """Bake sequential PBR maps from highpoly to triangulated lowpoly with 6 GB VRAM safety."""
    lowpoly_name = params.get("lowpoly_name")
    if not lowpoly_name:
        raise ValueError("'lowpoly_name' is required.")
    highpoly_name = params.get("highpoly_name")
    out_dir = Path(params.get("out_dir") or ".")
    out_dir.mkdir(parents=True, exist_ok=True)

    resolution = int(params.get("resolution", 1024))
    target_engine = str(params.get("target_engine", "gltf_opengl"))
    if target_engine not in {"gltf_opengl", "unreal_dx", "unity", "godot"}:
        raise ValueError(f"Unsupported target_engine '{target_engine}'.")

    cage_extrusion_ratio = float(params.get("cage_extrusion_ratio", 0.015))
    max_ray_distance_ratio = float(params.get("max_ray_distance_ratio", 0.03))
    margin_px = int(params.get("margin_px", 16))
    requested_maps = list(params.get("maps", ["albedo", "normal", "ao", "roughness", "metallic"]))
    use_gpu = bool(params.get("use_gpu", True))
    samples_ao = int(params.get("samples_ao", 16))
    samples_diffuse = int(params.get("samples_diffuse", 16))

    roughness_base = float(params.get("roughness_base", 0.55))
    metallic_base = float(params.get("metallic_base", 0.0))
    ao_roughness_influence = float(params.get("ao_roughness_influence", 0.25))
    curvature_roughness_influence = float(params.get("curvature_roughness_influence", 0.15))
    pack_orm = bool(params.get("pack_orm", True))

    lowpoly = bpy.data.objects.get(lowpoly_name)
    if lowpoly is None or lowpoly.type != "MESH":
        raise ValueError(f"Low-poly mesh '{lowpoly_name}' not found.")
    if not lowpoly.data.uv_layers:
        raise ValueError(f"Low-poly mesh '{lowpoly_name}' has no UV layer for baking.")

    highpoly: bpy.types.Object | None = None
    if highpoly_name and highpoly_name != lowpoly_name:
        highpoly = bpy.data.objects.get(highpoly_name)
        if highpoly is None or highpoly.type != "MESH":
            raise ValueError(f"High-poly mesh '{highpoly_name}' not found.")

    scene = bpy.context.scene
    warnings: list[str] = []

    # Save scene & object state for spotless restoration.
    orig_engine = scene.render.engine
    orig_device = scene.cycles.device
    orig_samples = scene.cycles.samples
    orig_denoising = scene.cycles.use_denoising
    orig_materials = [slot.material for slot in lowpoly.material_slots]
    orig_mat_indices = [poly.material_index for poly in lowpoly.data.polygons]

    vis_objects = [o for o in (lowpoly, highpoly) if o is not None]
    orig_vis = {
        o.name: (o.hide_viewport, o.hide_render, o.hide_select, o.hide_get())
        for o in vis_objects
    }
    for o in vis_objects:
        o.hide_viewport = False
        o.hide_render = False
        o.hide_select = False
        o.hide_set(False)
    bpy.context.view_layer.update()

    temp_bake_mat = bpy.data.materials.new(name="__TempBakeTargetMat")
    nt = _ensure_node_tree(temp_bake_mat)
    nt.nodes.clear()
    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf_node = nt.nodes.new("ShaderNodeBsdfPrincipled")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    nt.links.new(bsdf_node.outputs["BSDF"], out_node.inputs["Surface"])
    nt.nodes.active = tex_node
    tex_node.select = True

    baked_paths: dict[str, str] = {}

    try:
        # 1. Triangulation parity before normal baking.
        _apply_triangulate_parity(lowpoly)
        # Re-capture polygon material indices count after triangulation.
        if len(orig_mat_indices) != len(lowpoly.data.polygons):
            orig_mat_indices = [0] * len(lowpoly.data.polygons)

        # Assign clean single temporary bake material slot to prevent circular dependencies.
        lowpoly.data.materials.clear()
        lowpoly.data.materials.append(temp_bake_mat)

        # 2. Compute ray / cage distances from world bbox diagonal.
        bb_objs = [highpoly, lowpoly] if highpoly is not None else [lowpoly]
        bb_min, bb_max = _world_bbox(bb_objs)
        diag = max((bb_max - bb_min).length, 1e-4)
        cage_extrusion = diag * cage_extrusion_ratio
        max_ray_distance = diag * max_ray_distance_ratio

        device_backend, dev_warnings = _configure_cycles_device(scene, use_gpu=use_gpu)
        warnings.extend(dev_warnings)

        bake = scene.render.bake
        bake.use_selected_to_active = highpoly is not None
        bake.cage_extrusion = cage_extrusion
        bake.max_ray_distance = max_ray_distance
        bake.margin = margin_px
        if hasattr(bake, "margin_type"):
            bake.margin_type = "ADJACENT_FACES"
        bake.use_clear = True

        # Select highpoly + active lowpoly (or lowpoly only for self-bake).
        bake_selection = [highpoly, lowpoly] if highpoly is not None else [lowpoly]
        _select_only(bake_selection, active=lowpoly)

        hp_pbr = _inspect_highpoly_pbr(highpoly) if highpoly is not None else {
            "has_roughness_map": False,
            "has_metallic_map": False,
        }

        def _bake_single_map(
            map_key: str,
            bake_type: str,
            colorspace: str,
            samples: int,
            denoise: bool,
            pass_filter: set[str] | None = None,
        ) -> Path:
            scene.cycles.samples = samples
            _configure_oidn(scene, enabled=denoise)
            img = _create_bake_image(f"__bake_{map_key}", resolution, colorspace)
            tex_node.image = img
            nt.nodes.active = tex_node
            tex_node.select = True
            try:
                _execute_bake_with_oom_fallback(
                    scene,
                    bake_type,
                    pass_filter,
                    warnings,
                    bake_objects=bake_selection,
                    active_object=lowpoly,
                )
                out_file = out_dir / f"{map_key}.png"
                _save_baked_image(img, out_file)
                return out_file
            finally:
                tex_node.image = None
                if img.name in bpy.data.images:
                    bpy.data.images.remove(img, do_unlink=True)
                _purge_orphans()

        # 3. Bake requested maps sequentially (1 buffer alive at a time).
        if "albedo" in requested_maps:
            bake.use_pass_direct = False
            bake.use_pass_indirect = False
            bake.use_pass_color = True
            if highpoly is not None:
                with _TemporaryHighpolyAlbedoSetup(highpoly):
                    p = _bake_single_map(
                        "albedo",
                        "DIFFUSE",
                        "sRGB",
                        samples_diffuse,
                        denoise=True,
                        pass_filter={"COLOR"},
                    )
            else:
                with _TemporaryHighpolyAlbedoSetup(lowpoly):
                    p = _bake_single_map(
                        "albedo",
                        "DIFFUSE",
                        "sRGB",
                        samples_diffuse,
                        denoise=True,
                        pass_filter={"COLOR"},
                    )
            baked_paths["albedo"] = str(p)

        if "normal" in requested_maps:
            bake.normal_space = "TANGENT"
            bake.normal_r = "POS_X"
            bake.normal_b = "POS_Z"
            bake.normal_g = "NEG_Y" if target_engine == "unreal_dx" else "POS_Y"
            p = _bake_single_map(
                "normal",
                "NORMAL",
                "Non-Color",
                samples=4,
                denoise=False,
            )
            baked_paths["normal"] = str(p)

        if "ao" in requested_maps:
            p = _bake_single_map(
                "ao",
                "AO",
                "Non-Color",
                samples=samples_ao,
                denoise=True,
            )
            baked_paths["ao"] = str(p)

        need_rough = "roughness" in requested_maps or "orm" in requested_maps
        need_metal = "metallic" in requested_maps or "orm" in requested_maps

        if need_rough and highpoly is not None and hp_pbr["has_roughness_map"]:
            p = _bake_single_map(
                "roughness",
                "ROUGHNESS",
                "Non-Color",
                samples=4,
                denoise=False,
            )
            baked_paths["roughness"] = str(p)

        if need_metal and highpoly is not None and hp_pbr["has_metallic_map"]:
            with _TemporaryMetallicEmitSetup(highpoly):
                p = _bake_single_map(
                    "metallic",
                    "EMIT",
                    "Non-Color",
                    samples=4,
                    denoise=False,
                )
            baked_paths["metallic"] = str(p)

        # Heuristic synthesis for missing roughness/metallic when source is RGB-only.
        if (need_rough and "roughness" not in baked_paths) or (
            need_metal and "metallic" not in baked_paths
        ):
            ao_p = Path(baked_paths["ao"]) if "ao" in baked_paths else None
            norm_p = Path(baked_paths["normal"]) if "normal" in baked_paths else None
            alb_p = Path(baked_paths["albedo"]) if "albedo" in baked_paths else None
            ao_gray, rough_gray, metal_gray = _synthesize_pbr_maps(
                resolution=resolution,
                ao_path=ao_p,
                normal_path=norm_p,
                albedo_path=alb_p,
                roughness_base=roughness_base,
                metallic_base=metallic_base,
                ao_roughness_influence=ao_roughness_influence,
                curvature_roughness_influence=curvature_roughness_influence,
            )
            if need_rough and "roughness" not in baked_paths:
                r_path = out_dir / "roughness.png"
                _save_numpy_png(np.repeat(rough_gray[:, :, None], 3, axis=2), r_path, "Non-Color")
                baked_paths["roughness"] = str(r_path)
            if need_metal and "metallic" not in baked_paths:
                m_path = out_dir / "metallic.png"
                _save_numpy_png(np.repeat(metal_gray[:, :, None], 3, axis=2), m_path, "Non-Color")
                baked_paths["metallic"] = str(m_path)
            if "ao" in requested_maps and "ao" not in baked_paths:
                a_path = out_dir / "ao.png"
                _save_numpy_png(np.repeat(ao_gray[:, :, None], 3, axis=2), a_path, "Non-Color")
                baked_paths["ao"] = str(a_path)

        # Pack ORM (R=AO, G=Roughness, B=Metallic) when available.
        if (pack_orm or "orm" in requested_maps) and all(
            k in baked_paths for k in ("ao", "roughness", "metallic")
        ):
            r_ch = _load_png_rgb_u8(Path(baked_paths["ao"])).mean(axis=2).astype(np.uint8)
            g_ch = _load_png_rgb_u8(Path(baked_paths["roughness"])).mean(axis=2).astype(np.uint8)
            b_ch = _load_png_rgb_u8(Path(baked_paths["metallic"])).mean(axis=2).astype(np.uint8)
            orm = np.stack([r_ch, g_ch, b_ch], axis=2)
            orm_path = out_dir / "orm.png"
            _save_numpy_png(orm, orm_path, "Non-Color")
            baked_paths["orm"] = str(orm_path)

        return {
            "ok": True,
            "lowpoly_name": lowpoly.name,
            "highpoly_name": highpoly.name if highpoly is not None else None,
            "resolution": resolution,
            "target_engine": target_engine,
            "normal_convention": "directx_neg_y" if target_engine == "unreal_dx" else "opengl_pos_y",
            "device_used": f"{scene.cycles.device}:{device_backend}",
            "cage_extrusion_m": round(cage_extrusion, 6),
            "max_ray_distance_m": round(max_ray_distance, 6),
            "synthesized_pbr": not (hp_pbr["has_roughness_map"] and hp_pbr["has_metallic_map"]),
            "maps": baked_paths,
            "warnings": warnings,
        }
    finally:
        lowpoly.data.materials.clear()
        for mat in orig_materials:
            lowpoly.data.materials.append(mat)
        for poly, idx in zip(lowpoly.data.polygons, orig_mat_indices):
            if idx < len(lowpoly.data.materials):
                poly.material_index = idx
        if temp_bake_mat.name in bpy.data.materials:
            bpy.data.materials.remove(temp_bake_mat, do_unlink=True)

        for name, (hv, hr, hs, hg) in orig_vis.items():
            obj = bpy.data.objects.get(name)
            if obj is not None:
                obj.hide_viewport = hv
                obj.hide_render = hr
                obj.hide_select = hs
                obj.hide_set(hg)
        bpy.context.view_layer.update()

        scene.render.engine = orig_engine
        scene.cycles.device = orig_device
        scene.cycles.samples = orig_samples
        scene.cycles.use_denoising = orig_denoising
        _purge_orphans()


# ---------------------------------------------------------------------------
# Handler 2: delight_albedo_cpu
# ---------------------------------------------------------------------------


def handle_delight_albedo_cpu(params: dict[str, Any]) -> dict[str, Any]:
    """0-VRAM pure NumPy pass lifting dark baked shadows and soft-clamping highlights."""
    albedo_path_str = params.get("albedo_path")
    if not albedo_path_str:
        raise ValueError("'albedo_path' is required.")
    albedo_path = Path(albedo_path_str)
    if not albedo_path.exists():
        raise FileNotFoundError(f"Albedo image not found: {albedo_path}")

    ao_path_str = params.get("ao_path")
    ao_path = Path(ao_path_str) if ao_path_str else None
    if ao_path is not None and not ao_path.exists():
        raise FileNotFoundError(f"AO image not found: {ao_path}")

    out_path = (
        Path(params["out_path"])
        if params.get("out_path")
        else albedo_path.with_name("albedo_delighted.png")
    )
    shadow_lift = float(params.get("shadow_lift", 0.55))
    highlight_soft_clamp = float(params.get("highlight_soft_clamp", 0.92))
    ao_threshold = float(params.get("ao_threshold", 0.78))

    srgb_u8 = _load_png_rgb_u8(albedo_path)
    srgb = srgb_u8.astype(np.float32) / 255.0
    lin = _srgb_to_linear(srgb)

    h, w, _ = lin.shape
    lum = (0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]).astype(np.float32)
    mean_lum_before = float(lum.mean())

    blur_radius = max(8, min(h, w) // 28)
    lum_local = _box_blur_2d(lum, radius=blur_radius)
    darkness_rel = np.clip(1.0 - lum / np.maximum(lum_local, 1e-4), 0.0, 1.0)

    if ao_path is not None:
        ao_u8 = _load_png_rgb_u8(ao_path)
        ao = ao_u8.mean(axis=2).astype(np.float32) / 255.0
        if ao.shape != (h, w):
            ao = _resize_gray_bilinear(ao, h, w)
        ao_clamped = np.clip(ao, 0.18, 1.0)
        shadow_mask = np.clip((ao_threshold - ao) / max(ao_threshold, 1e-4), 0.0, 1.0)
        lift_weight = shadow_lift * shadow_mask * (0.4 + 0.6 * darkness_rel)
        gain = np.clip(1.0 + lift_weight * ((1.0 / ao_clamped) - 1.0), 1.0, 2.4)
    else:
        # Un-guided local shadow recovery for heavily directional baked lighting.
        shadow_mask = np.clip((0.55 - lum / np.maximum(lum_local, 1e-4)) / 0.55, 0.0, 1.0)
        gain = np.clip(1.0 + shadow_lift * 0.85 * shadow_mask * darkness_rel, 1.0, 1.85)

    lum_lifted = lum * gain

    # Soft-clamp specular highlight spikes in perceptual sRGB luminance, preserving hue.
    knee = float(np.clip(highlight_soft_clamp, 0.5, 0.99))
    srgb_lum_lifted = _linear_to_srgb(np.clip(lum_lifted, 0.0, 4.0))
    over = np.maximum(srgb_lum_lifted - knee, 0.0)
    span = max(1.0 - knee, 1e-3)
    srgb_lum_clamped = np.where(
        srgb_lum_lifted > knee,
        knee + span * np.tanh(over / span),
        srgb_lum_lifted,
    )
    lum_target = _srgb_to_linear(srgb_lum_clamped)

    scale = np.where(lum > 1e-5, lum_target / np.maximum(lum, 1e-5), 1.0)[:, :, None]
    lin_out = lin * scale

    # Soft gamut rolloff when bright saturated pixels exceed 1.0 so hue stays intact.
    max_ch = np.max(lin_out, axis=2, keepdims=True)
    exceed = max_ch > 1.0
    lin_out = np.where(
        exceed,
        lum_target[:, :, None]
        + (lin_out - lum_target[:, :, None])
        * np.clip((1.0 - lum_target[:, :, None]) / np.maximum(max_ch - lum_target[:, :, None], 1e-5), 0.0, 1.0),
        lin_out,
    )
    lin_out = np.clip(lin_out, 0.0, 1.0)

    srgb_out = _linear_to_srgb(lin_out)
    out_u8 = np.clip(np.rint(srgb_out * 255.0), 0, 255).astype(np.uint8)
    _save_numpy_png(out_u8, out_path, colorspace="sRGB")

    mean_lum_after = float(
        (0.2126 * lin_out[:, :, 0] + 0.7152 * lin_out[:, :, 1] + 0.0722 * lin_out[:, :, 2]).mean()
    )

    return {
        "ok": True,
        "albedo_delighted_path": str(out_path),
        "ao_guided": ao_path is not None,
        "resolution": [w, h],
        "mean_luminance_before": round(mean_lum_before, 4),
        "mean_luminance_after": round(mean_lum_after, 4),
    }


# ---------------------------------------------------------------------------
# Handler 3: build_pbr_material
# ---------------------------------------------------------------------------


def _get_or_create_gltf_occlusion_group() -> bpy.types.NodeTree:
    """Return or create the ``glTF Material Output`` node group for glTF 2.0 AO export."""
    group_name = "glTF Material Output"
    ng = bpy.data.node_groups.get(group_name)
    if ng is not None:
        return ng

    ng = bpy.data.node_groups.new(name=group_name, type="ShaderNodeTree")
    if hasattr(ng, "interface"):
        ng.interface.new_socket(
            name="Occlusion",
            in_out="INPUT",
            socket_type="NodeSocketFloat",
        )
    else:
        ng.inputs.new("NodeSocketFloat", "Occlusion")
    ng.nodes.new("NodeGroupInput")
    return ng


def _add_image_tex_node(
    nt: bpy.types.NodeTree,
    *,
    label: str,
    image_path: Path,
    colorspace: str,
    uv_socket: Any,
    location: tuple[float, float],
) -> bpy.types.Node:
    """Load an image with explicit colorspace and create an Image Texture node."""
    if not image_path.exists():
        raise FileNotFoundError(f"Texture file for '{label}' not found: {image_path}")
    img = bpy.data.images.load(str(image_path), check_existing=True)
    img.colorspace_settings.name = colorspace
    node = nt.nodes.new("ShaderNodeTexImage")
    node.label = label
    node.image = img
    node.location = location
    if uv_socket is not None:
        nt.links.new(uv_socket, node.inputs["Vector"])
    return node


def _lock_agx_color_management(scene: bpy.types.Scene) -> dict[str, Any]:
    """Lock Blender scene color management to AgX - Medium High Contrast."""
    applied: dict[str, Any] = {"view_transform": None, "look": None}
    try:
        scene.display_settings.display_device = "sRGB"
    except Exception:
        pass
    vs = scene.view_settings
    for vt in ("AgX", "Standard"):
        try:
            vs.view_transform = vt
            applied["view_transform"] = vt
            break
        except Exception:
            continue
    for look in ("AgX - Medium High Contrast", "Medium High Contrast", "None"):
        try:
            vs.look = look
            applied["look"] = look
            break
        except Exception:
            continue
    try:
        vs.exposure = 0.0
        vs.gamma = 1.0
    except Exception:
        pass
    return applied


def _clamp_linked_socket(
    nt: bpy.types.NodeTree,
    sock: Any,
    min_val: float,
    max_val: float,
) -> None:
    """Clamp a scalar BSDF input socket whether linked or unlinked."""
    if not sock.is_linked:
        sock.default_value = max(min_val, min(max_val, float(sock.default_value)))
        return
    src_socket = sock.links[0].from_socket
    for lnk in list(sock.links):
        nt.links.remove(lnk)
    clamp = nt.nodes.new("ShaderNodeClamp")
    clamp.clamp_type = "MINMAX"
    clamp.inputs["Min"].default_value = min_val
    clamp.inputs["Max"].default_value = max_val
    clamp.location = (sock.node.location.x - 140, sock.node.location.y - 60)
    nt.links.new(src_socket, clamp.inputs["Value"])
    nt.links.new(clamp.outputs["Result"], sock)


def handle_build_pbr_material(params: dict[str, Any]) -> dict[str, Any]:
    """Create and wire a Blender 4.3/5.0 Principled BSDF PBR material with optional ORM & glTF AO."""
    obj_names = params.get("object_names")
    if obj_names is None and params.get("object_name"):
        obj_names = [params["object_name"]]
    targets = _resolve_mesh_objects(obj_names)

    material_name = str(params.get("material_name", "M_PBR"))
    replace_existing = bool(params.get("replace_existing", True))
    normal_strength = float(params.get("normal_strength", 1.0))
    material_preset = params.get("material_preset")
    lock_agx = bool(params.get("lock_agx", False))

    albedo_path = Path(params["albedo_path"]) if params.get("albedo_path") else None
    normal_path = Path(params["normal_path"]) if params.get("normal_path") else None
    roughness_path = Path(params["roughness_path"]) if params.get("roughness_path") else None
    metallic_path = Path(params["metallic_path"]) if params.get("metallic_path") else None
    ao_path = Path(params["ao_path"]) if params.get("ao_path") else None
    orm_path = Path(params["orm_path"]) if params.get("orm_path") else None

    mat = bpy.data.materials.get(material_name)
    if mat is None:
        mat = bpy.data.materials.new(name=material_name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (420, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (100, 0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    # Set clean default Blender 4.x/5.0 PBR baseline values.
    spec_sock = _get_socket(bsdf.inputs, ("Specular IOR Level", "Specular"))
    if spec_sock is not None:
        spec_sock.default_value = 0.5
    coat_sock = _get_socket(bsdf.inputs, ("Coat Weight", "Clearcoat"))
    if coat_sock is not None:
        coat_sock.default_value = 0.0
    sss_sock = _get_socket(bsdf.inputs, ("Subsurface Weight", "Subsurface"))
    if sss_sock is not None:
        sss_sock.default_value = 0.0

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    tex_coord.location = (-780, 0)
    uv_socket = tex_coord.outputs["UV"]

    wired_maps: list[str] = []

    if albedo_path is not None:
        tex_alb = _add_image_tex_node(
            nt,
            label="Albedo",
            image_path=albedo_path,
            colorspace="sRGB",
            uv_socket=uv_socket,
            location=(-450, 320),
        )
        nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])
        wired_maps.append("albedo")

    if normal_path is not None:
        tex_nrm = _add_image_tex_node(
            nt,
            label="Normal",
            image_path=normal_path,
            colorspace="Non-Color",
            uv_socket=uv_socket,
            location=(-450, -320),
        )
        nrm_map = nt.nodes.new("ShaderNodeNormalMap")
        nrm_map.location = (-160, -320)
        nrm_map.space = "TANGENT"
        nrm_map.inputs["Strength"].default_value = normal_strength
        nt.links.new(tex_nrm.outputs["Color"], nrm_map.inputs["Color"])
        nt.links.new(nrm_map.outputs["Normal"], bsdf.inputs["Normal"])
        wired_maps.append("normal")

    uses_orm = False
    if orm_path is not None and not (roughness_path and metallic_path and ao_path):
        uses_orm = True
        tex_orm = _add_image_tex_node(
            nt,
            label="ORM",
            image_path=orm_path,
            colorspace="Non-Color",
            uv_socket=uv_socket,
            location=(-520, 0),
        )
        try:
            sep = nt.nodes.new("ShaderNodeSeparateColor")
            sep.mode = "RGB"
        except Exception:
            sep = nt.nodes.new("ShaderNodeSeparateRGB")
        sep.location = (-220, 0)
        nt.links.new(tex_orm.outputs["Color"], sep.inputs[0])

        r_out = sep.outputs[0]
        g_out = sep.outputs[1]
        b_out = sep.outputs[2]

        nt.links.new(g_out, bsdf.inputs["Roughness"])
        nt.links.new(b_out, bsdf.inputs["Metallic"])

        gltf_ng = _get_or_create_gltf_occlusion_group()
        gltf_node = nt.nodes.new("ShaderNodeGroup")
        gltf_node.node_tree = gltf_ng
        gltf_node.location = (100, -240)
        nt.links.new(r_out, gltf_node.inputs["Occlusion"])
        wired_maps.append("orm")
    else:
        if roughness_path is not None:
            tex_rough = _add_image_tex_node(
                nt,
                label="Roughness",
                image_path=roughness_path,
                colorspace="Non-Color",
                uv_socket=uv_socket,
                location=(-450, 80),
            )
            nt.links.new(tex_rough.outputs["Color"], bsdf.inputs["Roughness"])
            wired_maps.append("roughness")

        if metallic_path is not None:
            tex_metal = _add_image_tex_node(
                nt,
                label="Metallic",
                image_path=metallic_path,
                colorspace="Non-Color",
                uv_socket=uv_socket,
                location=(-450, -110),
            )
            nt.links.new(tex_metal.outputs["Color"], bsdf.inputs["Metallic"])
            wired_maps.append("metallic")

        if ao_path is not None:
            tex_ao = _add_image_tex_node(
                nt,
                label="AO",
                image_path=ao_path,
                colorspace="Non-Color",
                uv_socket=uv_socket,
                location=(-450, -540),
            )
            gltf_ng = _get_or_create_gltf_occlusion_group()
            gltf_node = nt.nodes.new("ShaderNodeGroup")
            gltf_node.node_tree = gltf_ng
            gltf_node.location = (100, -240)
            nt.links.new(tex_ao.outputs["Color"], gltf_node.inputs["Occlusion"])
            wired_maps.append("ao")

    # Apply material preset guardrails (Lesson #4 from 6e5f1cf8).
    shadow_disabled_objects: list[str] = []
    if material_preset == "matte_fabric":
        metal_sock = _get_socket(bsdf.inputs, ("Metallic",))
        if metal_sock is not None:
            for lnk in list(metal_sock.links):
                nt.links.remove(lnk)
            metal_sock.default_value = 0.0
        rough_sock = _get_socket(bsdf.inputs, ("Roughness",))
        if rough_sock is not None:
            if not rough_sock.is_linked:
                rough_sock.default_value = max(0.75, float(rough_sock.default_value))
            _clamp_linked_socket(nt, rough_sock, 0.70, 1.0)
        if spec_sock is not None:
            if not spec_sock.is_linked:
                spec_sock.default_value = min(0.23, float(spec_sock.default_value))
            else:
                _clamp_linked_socket(nt, spec_sock, 0.0, 0.25)
    elif material_preset == "cornea_glass":
        trans_sock = _get_socket(bsdf.inputs, ("Transmission Weight", "Transmission"))
        if trans_sock is not None:
            trans_sock.default_value = 1.0
        ior_sock = _get_socket(bsdf.inputs, ("IOR",))
        if ior_sock is not None:
            ior_sock.default_value = 1.38
        rough_sock = _get_socket(bsdf.inputs, ("Roughness",))
        if rough_sock is not None:
            for lnk in list(rough_sock.links):
                nt.links.remove(lnk)
            rough_sock.default_value = 0.01
        if coat_sock is not None:
            coat_sock.default_value = 1.0
        alpha_sock = _get_socket(bsdf.inputs, ("Alpha",))
        if alpha_sock is not None:
            alpha_sock.default_value = 0.03
        if hasattr(mat, "surface_render_method"):
            try:
                mat.surface_render_method = "BLENDED"
            except Exception:
                pass
        elif hasattr(mat, "blend_method"):
            try:
                mat.blend_method = "BLEND"
            except Exception:
                pass

    assigned: list[str] = []
    for obj in targets:
        if replace_existing:
            obj.data.materials.clear()
        obj.data.materials.append(mat)
        for poly in obj.data.polygons:
            poly.material_index = len(obj.data.materials) - 1
        if material_preset == "cornea_glass" and hasattr(obj, "visible_shadow"):
            obj.visible_shadow = False
            shadow_disabled_objects.append(obj.name)
        assigned.append(obj.name)

    agx_info: dict[str, Any] | None = None
    if lock_agx:
        agx_info = _lock_agx_color_management(bpy.context.scene)

    return {
        "ok": True,
        "material_name": mat.name,
        "material_preset": material_preset,
        "assigned_objects": assigned,
        "shadow_disabled_objects": shadow_disabled_objects,
        "agx_locked": lock_agx,
        "color_management": agx_info,
        "wired_maps": wired_maps,
        "uses_orm": uses_orm,
    }


# ---------------------------------------------------------------------------
# Handler 4: auto_rig_humanoid
# ---------------------------------------------------------------------------


def _build_fallback_humanoid_armature(
    name: str,
    bb_min: Vector,
    bb_max: Vector,
) -> bpy.types.Object:
    """Create a clean proportional game-ready humanoid skeleton from mesh bounds."""
    cx = 0.5 * (bb_min.x + bb_max.x)
    cy = 0.5 * (bb_min.y + bb_max.y)
    z0 = bb_min.z
    h = max(bb_max.z - bb_min.z, 0.1)
    span_x = max(bb_max.x - bb_min.x, h * 0.25)

    def pt(nx: float, ny: float, nz: float) -> Vector:
        return Vector((cx + nx * span_x, cy + ny * h, z0 + nz * h))

    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    _select_only([arm_obj], active=arm_obj)

    with bpy.context.temp_override(object=arm_obj, active_object=arm_obj):
        bpy.ops.object.mode_set(mode="EDIT")
        eb = arm_data.edit_bones

        def add_bone(
            bname: str,
            head: Vector,
            tail: Vector,
            parent: bpy.types.EditBone | None = None,
            connected: bool = False,
        ) -> bpy.types.EditBone:
            b = eb.new(bname)
            b.head = head
            b.tail = tail
            b.use_deform = True
            if parent is not None:
                b.parent = parent
                b.use_connect = connected
            return b

        hips = add_bone("hips", pt(0.0, 0.0, 0.50), pt(0.0, 0.0, 0.58))
        spine = add_bone("spine", hips.tail, pt(0.0, 0.0, 0.68), hips, True)
        chest = add_bone("chest", spine.tail, pt(0.0, 0.0, 0.80), spine, True)
        neck = add_bone("neck", chest.tail, pt(0.0, 0.0, 0.86), chest, True)
        add_bone("head", neck.tail, pt(0.0, 0.0, 0.99), neck, True)

        for side, sign in (("L", 1.0), ("R", -1.0)):
            shoulder = add_bone(
                f"shoulder.{side}",
                pt(0.04 * sign, 0.0, 0.78),
                pt(0.14 * sign, 0.0, 0.79),
                chest,
                False,
            )
            upper_arm = add_bone(
                f"upper_arm.{side}",
                shoulder.tail,
                pt(0.28 * sign, 0.0, 0.65),
                shoulder,
                True,
            )
            forearm = add_bone(
                f"forearm.{side}",
                upper_arm.tail,
                pt(0.42 * sign, 0.0, 0.52),
                upper_arm,
                True,
            )
            add_bone(
                f"hand.{side}",
                forearm.tail,
                pt(0.49 * sign, 0.0, 0.45),
                forearm,
                True,
            )

            thigh = add_bone(
                f"thigh.{side}",
                pt(0.10 * sign, 0.0, 0.50),
                pt(0.10 * sign, 0.0, 0.28),
                hips,
                False,
            )
            shin = add_bone(
                f"shin.{side}",
                thigh.tail,
                pt(0.10 * sign, 0.0, 0.06),
                thigh,
                True,
            )
            foot = add_bone(
                f"foot.{side}",
                shin.tail,
                pt(0.10 * sign, -0.06, 0.02),
                shin,
                True,
            )
            add_bone(
                f"toe.{side}",
                foot.tail,
                pt(0.10 * sign, -0.10, 0.01),
                foot,
                True,
            )

        bpy.ops.object.mode_set(mode="OBJECT")

    return arm_obj


def _point_to_segment_dist(p: Vector, a: Vector, b: Vector) -> float:
    """Euclidean distance from point ``p`` to line segment ``ab``."""
    ab = b - a
    denom = ab.dot(ab)
    if denom < 1e-10:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    proj = a + t * ab
    return (p - proj).length


def _assign_distance_fallback_weights(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    max_influences: int,
) -> None:
    """Assign smooth inverse-distance skin weights when heat weighting fails."""
    deform_bones = [b for b in arm_obj.data.bones if b.use_deform]
    if not deform_bones:
        deform_bones = list(arm_obj.data.bones)
    if not deform_bones:
        return

    arm_mw = arm_obj.matrix_world
    segments = [
        (b.name, arm_mw @ b.head_local, arm_mw @ b.tail_local)
        for b in deform_bones
    ]

    vgroups = {
        b.name: (mesh_obj.vertex_groups.get(b.name) or mesh_obj.vertex_groups.new(name=b.name))
        for b in deform_bones
    }
    mesh_mw = mesh_obj.matrix_world
    for v in mesh_obj.data.vertices:
        wp = mesh_mw @ v.co
        dists = sorted(
            ((_point_to_segment_dist(wp, a, b), bname) for bname, a, b in segments),
            key=lambda item: item[0],
        )[:max_influences]
        inv = [(1.0 / max(d * d, 1e-6), bname) for d, bname in dists]
        total = sum(w for w, _ in inv) or 1.0
        for w, bname in inv:
            vgroups[bname].add([v.index], w / total, "REPLACE")


def handle_auto_rig_humanoid(params: dict[str, Any]) -> dict[str, Any]:
    """Fit a Rigify or fallback humanoid rig, bind with 4-bone limit, and report stats."""
    obj_names = params.get("object_names")
    if obj_names is None and params.get("mesh_name"):
        obj_names = [params["mesh_name"]]
    meshes = _resolve_mesh_objects(obj_names)

    armature_name = str(params.get("armature_name", "Armature"))
    use_rigify = bool(params.get("use_rigify", True))
    max_influences = int(params.get("max_influences", 4))
    zero_thresh = float(params.get("zero_weight_threshold", 1e-4))

    warnings: list[str] = []
    bb_min, bb_max = _world_bbox(meshes)
    target_height = max(bb_max.z - bb_min.z, 0.1)
    cx = 0.5 * (bb_min.x + bb_max.x)
    cy = 0.5 * (bb_min.y + bb_max.y)

    arm_obj: bpy.types.Object | None = None
    rig_method = "humanoid_fk_fallback"

    if use_rigify:
        try:
            bpy.ops.preferences.addon_enable(module="rigify")
        except Exception as exc:
            warnings.append(f"Could not enable rigify addon ({exc}); using fallback rig.")

        if hasattr(bpy.ops.object, "armature_human_metarig_add"):
            try:
                _ensure_object_mode()
                bpy.ops.object.armature_human_metarig_add()
                metarig = bpy.context.view_layer.objects.active
                if metarig is not None and metarig.type == "ARMATURE":
                    m_min, m_max = _world_bbox([metarig])
                    m_height = max(m_max.z - m_min.z, 1e-3)
                    m_cx = 0.5 * (m_min.x + m_max.x)
                    m_cy = 0.5 * (m_min.y + m_max.y)
                    scale_factor = target_height / m_height
                    metarig.scale = (scale_factor, scale_factor, scale_factor)
                    metarig.location = Vector(
                        (
                            cx - m_cx * scale_factor,
                            cy - m_cy * scale_factor,
                            bb_min.z - m_min.z * scale_factor,
                        )
                    )
                    _select_only([metarig], active=metarig)
                    with bpy.context.temp_override(object=metarig, active_object=metarig):
                        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

                    if hasattr(bpy.ops.pose, "rigify_generate"):
                        try:
                            with bpy.context.temp_override(
                                object=metarig,
                                active_object=metarig,
                                selected_objects=[metarig],
                            ):
                                bpy.ops.pose.rigify_generate()
                            generated = bpy.context.view_layer.objects.active
                            if generated is not None and generated != metarig and generated.type == "ARMATURE":
                                arm_obj = generated
                                arm_obj.name = armature_name
                                bpy.data.objects.remove(metarig, do_unlink=True)
                                rig_method = "rigify"
                        except Exception as exc:
                            warnings.append(f"rigify_generate failed ({exc}); using fitted metarig.")
                    if arm_obj is None:
                        arm_obj = metarig
                        arm_obj.name = armature_name
                        rig_method = "rigify_metarig"
            except Exception as exc:
                warnings.append(f"Rigify metarig creation failed ({exc}); using fallback rig.")

    if arm_obj is None:
        arm_obj = _build_fallback_humanoid_armature(armature_name, bb_min, bb_max)
        rig_method = "humanoid_fk_fallback"

    # Bind meshes with automatic weights and fall back to distance weighting if heat fails.
    for mesh_obj in meshes:
        _select_only([mesh_obj, arm_obj], active=arm_obj)
        heat_failed = False
        try:
            with bpy.context.temp_override(
                object=arm_obj,
                active_object=arm_obj,
                selected_objects=[mesh_obj, arm_obj],
            ):
                bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        except Exception as exc:
            heat_failed = True
            warnings.append(f"ARMATURE_AUTO failed on '{mesh_obj.name}' ({exc}); using distance weights.")

        # Check whether heat weighting left vertices unweighted.
        unweighted_after_auto = sum(
            1
            for v in mesh_obj.data.vertices
            if sum(g.weight for g in v.groups) <= zero_thresh
        )
        if heat_failed or (len(mesh_obj.data.vertices) > 0 and unweighted_after_auto > 0.25 * len(mesh_obj.data.vertices)):
            if not heat_failed:
                warnings.append(
                    f"ARMATURE_AUTO left {unweighted_after_auto} unweighted verts on '{mesh_obj.name}'; "
                    "applying distance fallback weights."
                )
            with bpy.context.temp_override(
                object=arm_obj,
                active_object=arm_obj,
                selected_objects=[mesh_obj, arm_obj],
            ):
                bpy.ops.object.parent_set(type="ARMATURE_NAME")
            _assign_distance_fallback_weights(mesh_obj, arm_obj, max_influences=max_influences)

        # Enforce game-engine 4-bone limit, clean zero weights, and normalize.
        if mesh_obj.vertex_groups:
            _select_only([mesh_obj], active=mesh_obj)
            with bpy.context.temp_override(
                object=mesh_obj,
                active_object=mesh_obj,
                selected_objects=[mesh_obj],
            ):
                bpy.ops.object.vertex_group_limit_total(
                    group_select_mode="ALL",
                    limit=max_influences,
                )
                bpy.ops.object.vertex_group_clean(
                    group_select_mode="ALL",
                    limit=zero_thresh,
                    keep_single=False,
                )
                bpy.ops.object.vertex_group_normalize_all(
                    group_select_mode="ALL",
                    lock_active=False,
                )

    # Aggregate rigging verification metrics.
    unweighted_count = 0
    exceeding_4_count = 0
    for mesh_obj in meshes:
        for v in mesh_obj.data.vertices:
            active_groups = [g for g in v.groups if g.weight > 1e-6]
            if not active_groups:
                unweighted_count += 1
            if len(active_groups) > max_influences:
                exceeding_4_count += 1

    bones = list(arm_obj.data.bones)
    deform_bones = [b for b in bones if b.use_deform]

    return {
        "ok": True,
        "armature_name": arm_obj.name,
        "rig_method": rig_method,
        "bone_count": len(bones),
        "deform_bone_count": len(deform_bones),
        "bound_meshes": [m.name for m in meshes],
        "unweighted_vertex_count": unweighted_count,
        "verts_exceeding_4_bones": exceeding_4_count,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Handler 5: export_asset
# ---------------------------------------------------------------------------


def handle_export_asset(params: dict[str, Any]) -> dict[str, Any]:
    """Export target objects (plus optional armature/LODs) to GLB/GLTF, FBX, or USD."""
    out_path_str = params.get("out_path")
    if not out_path_str:
        raise ValueError("'out_path' is required.")
    out_path = Path(out_path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fmt = str(params.get("format") or out_path.suffix.lstrip(".") or "glb").lower()
    if fmt not in {"glb", "gltf", "fbx", "usd", "usda", "usdc"}:
        raise ValueError(f"Unsupported export format '{fmt}'.")

    include_armature = bool(params.get("include_armature", True))
    include_lods = bool(params.get("include_lods", True))
    draco_compression = bool(params.get("draco_compression", False))
    draco_level = int(params.get("draco_compression_level", 6))
    export_tangents = bool(params.get("export_tangents", True))
    export_animations = bool(params.get("export_animations", True))

    obj_names = params.get("object_names")
    exclude_sfx = ("_highpoly",) if include_lods else ("_highpoly", "_LOD1", "_LOD2", "_LOD3")
    meshes = _resolve_mesh_objects(obj_names, exclude_suffixes=exclude_sfx)

    export_objs: list[bpy.types.Object] = list(meshes)
    if include_armature:
        seen_names = {o.name for o in export_objs}
        for m in meshes:
            if m.parent is not None and m.parent.type == "ARMATURE" and m.parent.name not in seen_names:
                export_objs.append(m.parent)
                seen_names.add(m.parent.name)
            for mod in m.modifiers:
                if mod.type == "ARMATURE" and mod.object is not None and mod.object.name not in seen_names:
                    export_objs.append(mod.object)
                    seen_names.add(mod.object.name)

    orig_active = bpy.context.view_layer.objects.active
    orig_selected = [o for o in bpy.context.view_layer.objects if o.select_get()]

    try:
        _select_only(export_objs, active=export_objs[0])

        if fmt in {"glb", "gltf"}:
            try:
                bpy.ops.preferences.addon_enable(module="io_scene_gltf2")
            except Exception:
                pass
            raw_kwargs: dict[str, Any] = {
                "filepath": str(out_path),
                "use_selection": True,
                "export_format": "GLB" if fmt == "glb" else "GLTF_SEPARATE",
                "export_apply": True,
                "export_normals": True,
                "export_tangents": export_tangents,
                "export_yup": True,
                "export_materials": "EXPORT",
                "export_texcoords": True,
                "export_animations": export_animations,
                "export_skins": include_armature,
            }
            if draco_compression:
                raw_kwargs["export_draco_mesh_compression_enable"] = True
                raw_kwargs["export_draco_mesh_compression_level"] = draco_level
            filtered = _filter_op_kwargs(bpy.ops.export_scene.gltf, raw_kwargs)
            bpy.ops.export_scene.gltf(**filtered)

        elif fmt == "fbx":
            try:
                bpy.ops.preferences.addon_enable(module="io_scene_fbx")
            except Exception:
                pass
            raw_kwargs = {
                "filepath": str(out_path),
                "use_selection": True,
                "global_scale": 1.0,
                "apply_unit_scale": True,
                "axis_forward": "-Z",
                "axis_up": "Y",
                "path_mode": "COPY",
                "embed_textures": True,
                "use_mesh_modifiers": True,
                "mesh_smooth_type": "FACE",
                "use_tspace": export_tangents,
                "add_leaf_bones": False,
            }
            filtered = _filter_op_kwargs(bpy.ops.export_scene.fbx, raw_kwargs)
            bpy.ops.export_scene.fbx(**filtered)

        else:  # usd / usda / usdc
            op = bpy.ops.wm.usd_export
            try:
                valid_props = {p.identifier for p in op.get_rna_type().properties}
            except Exception:
                valid_props = set()

            raw_kwargs = {
                "filepath": str(out_path),
                "selected_objects_only": True,
                "export_uvmaps": True,
                "export_normals": True,
                "export_materials": True,
                "relative_paths": True,
            }
            # Blender 4.x vs 5.0 texture export kwarg shim.
            if "export_textures_mode" in valid_props:
                raw_kwargs["export_textures_mode"] = "NEW"
            elif "export_textures" in valid_props:
                raw_kwargs["export_textures"] = True

            filtered = _filter_op_kwargs(op, raw_kwargs)
            op(**filtered)

        if not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError(f"Export completed but output file is missing or empty: {out_path}")

        size_bytes = int(out_path.stat().st_size)
        return {
            "ok": True,
            "format": fmt,
            "export_path": str(out_path),
            "size_bytes": size_bytes,
            "exported_objects": [o.name for o in export_objs],
            "blender_version": list(_blender_version()),
        }
    finally:
        _select_only(orig_selected, active=orig_active)


# ---------------------------------------------------------------------------
# Exported Tier-1 handler registry
# ---------------------------------------------------------------------------

HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "bake_pbr_maps": handle_bake_pbr_maps,
    "delight_albedo_cpu": handle_delight_albedo_cpu,
    "build_pbr_material": handle_build_pbr_material,
    "auto_rig_humanoid": handle_auto_rig_humanoid,
    "export_asset": handle_export_asset,
}
