"""One-shot standalone Image-to-3D CLI worker for 6 GB RTX 4050 VRAM isolation.

Executed under ``F:\\byte-dev-img2-3d\\.venv\\Scripts\\python.exe`` as a single-shot
subprocess so OS process exit guarantees 100% CUDA context & VRAM teardown.

Supports backends:
  - ``triposr``: TripoSR fp16 fast mesh + vertex colors
  - ``hunyuan2mini``: Hunyuan3D-2mini via Hunyuan3D-2GP + mmgp low-VRAM profile 4
  - ``hunyuan2mini_paint``: Hunyuan3D-2mini shape + Hunyuan3D-Paint texture synthesis
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-shot Image-to-3D worker with strict cache/VRAM isolation."
    )
    parser.add_argument("--image", type=Path, required=True, help="Input image path")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument(
        "--backend",
        choices=["triposr", "hunyuan2mini", "hunyuan2mini_paint"],
        default="hunyuan2mini_paint",
        help="Image-to-3D generation backend",
    )
    parser.add_argument(
        "--remove-bg",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove background using cached bria-rmbg.onnx / rembg (default: True)",
    )
    parser.add_argument(
        "--delight",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run hunyuan3d-delight-v2-0 de-lighting pass for harshly lit photos",
    )
    parser.add_argument(
        "--bare-first",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate bare base geometry first before attaching accessories/details",
    )
    parser.add_argument(
        "--stylize-input",
        choices=["none", "clean_studio", "pixar"],
        default="none",
        help="Optional pre-3D stylization/cleanup mode (none, clean_studio, or pixar)",
    )
    parser.add_argument(
        "--stylize-only",
        action="store_true",
        default=False,
        help="Run input stylization only and emit STYLIZER_RESULT JSON without 3D generation",
    )
    parser.add_argument(
        "--stylize-model-dir",
        type=Path,
        default=None,
        help="Optional local diffusers checkpoint directory for --stylize-input pixar",
    )
    parser.add_argument(
        "--paint-only",
        action="store_true",
        default=False,
        help="Run Hunyuan3D-Paint texture synthesis only on --base-mesh and emit IMG23D_RESULT JSON",
    )
    parser.add_argument(
        "--base-mesh",
        type=Path,
        default=None,
        help="Existing base mesh (.glb/.obj) for --paint-only mode",
    )
    parser.add_argument(
        "--gpu-delight",
        action="store_true",
        default=False,
        help="Load hunyuan3d-delight-v2-0 on GPU inside Hunyuan3D-Paint instead of _PassthroughDelight",
    )
    parser.add_argument(
        "--octree-res",
        type=int,
        choices=[256, 384],
        default=256,
        help="Octree / marching-cubes resolution (256 or 384)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(r"F:\byte-dev-img2-3d"),
        help="Root containing repos/ and .cache/",
    )
    parser.add_argument("--profile", type=int, default=4, help="mmgp offload profile")
    parser.add_argument("--steps", type=int, default=20, help="Diffusion steps")
    parser.add_argument(
        "--guidance-scale", type=float, default=5.5, help="CFG guidance scale"
    )
    parser.add_argument(
        "--max-faces", type=int, default=60000, help="Target max faces after reduction"
    )
    parser.add_argument(
        "--texture-size",
        type=int,
        default=1024,
        help="Hunyuan3D-Paint render & texture resolution",
    )
    parser.add_argument(
        "--reserve-vram",
        type=float,
        default=2.0,
        help="GiB of VRAM to reserve for display/OS",
    )
    parser.add_argument(
        "--hard-cap-vram",
        type=float,
        default=4.0,
        help="Hard GiB cap for per-process CUDA allocation",
    )
    return parser.parse_args(argv)


def configure_environment(repo_root: Path) -> Path:
    """Force all ML caches and temps off C:\\ onto <repo_root>/.cache and F:\\tmp."""
    resolved_root = repo_root.resolve()
    cache_root = resolved_root / ".cache"

    if os.name == "nt" and Path("F:/").exists():
        tmp_dir = Path(r"F:\tmp")
    else:
        tmp_dir = resolved_root / ".tmp"

    for d in (
        cache_root / "huggingface" / "modules",
        cache_root / "hy3dgen",
        cache_root / "torch",
        cache_root / "u2net",
        cache_root / "pip",
        cache_root / "uv",
        tmp_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(cache_root / "huggingface")
    os.environ["HF_MODULES_CACHE"] = str(cache_root / "huggingface" / "modules")
    os.environ["HY3DGEN_MODELS"] = str(cache_root / "hy3dgen")
    os.environ["TORCH_HOME"] = str(cache_root / "torch")
    os.environ["U2NET_HOME"] = str(cache_root / "u2net")
    os.environ["PIP_CACHE_DIR"] = str(cache_root / "pip")
    os.environ["UV_CACHE_DIR"] = str(cache_root / "uv")
    os.environ["TMP"] = str(tmp_dir)
    os.environ["TEMP"] = str(tmp_dir)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Fix Windows IPv6 connection reset (WinError 10054) against huggingface.co
    try:
        import socket
        import urllib3.util.connection as urllib3_cn

        urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
    except Exception:
        pass

    return resolved_root


def _enforce_vram_ceiling(
    torch: Any, reserve_vram_gb: float = 2.0, hard_cap_gb: float = 4.0
) -> float:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Image-to-3D generation.")
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    allowed_gb = min(hard_cap_gb, max(1.0, total_gb - reserve_vram_gb))
    frac = min(0.95, allowed_gb / total_gb)
    torch.cuda.set_per_process_memory_fraction(frac, device=0)
    print(
        f"[img23d-worker] VRAM cap={allowed_gb:.2f} GiB / {total_gb:.2f} GiB (frac={frac:.3f})",
        flush=True,
    )
    return frac


def _clear_cuda(torch: Any) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _install_torchmcubes_shim(torch: Any, np: Any, warnings: list[str]) -> None:
    """Provide PyMCubes-backed torchmcubes shim when CUDA torchmcubes wheel is absent."""
    try:
        import torchmcubes  # noqa: F401
        return
    except ImportError:
        pass

    import mcubes

    shim = types.ModuleType("torchmcubes")

    def marching_cubes(vol: Any, level: float = 0.0) -> tuple[Any, Any]:
        arr = vol.detach().cpu().float().numpy()
        verts, faces = mcubes.marching_cubes(arr, float(level))
        return (
            torch.from_numpy(verts.astype(np.float32)),
            torch.from_numpy(faces.astype(np.int64)),
        )

    shim.marching_cubes = marching_cubes
    sys.modules["torchmcubes"] = shim
    warnings.append("Using PyMCubes CPU fallback shim for torchmcubes.")


def _replace_property_getter(instance: Any, property_name: str, new_getter: Any) -> Any:
    original_class = instance.__class__
    original_property = getattr(original_class, property_name)
    custom_class = type(f"Custom{original_class.__name__}", (original_class,), {})
    setattr(custom_class, property_name, property(new_getter, original_property.fset))
    instance.__class__ = custom_class
    return instance


STUDIO_BG_RGB: tuple[int, int, int] = (229, 231, 235)
MAX_PREPROCESS_DIM: int = 768


def _cap_image_max_dim(
    img: Any,
    max_dim: int = MAX_PREPROCESS_DIM,
    *,
    Image_mod: Any | None = None,
) -> tuple[Any, bool]:
    """Downscale image proportionally when max(width, height) > max_dim."""
    if Image_mod is None:
        from PIL import Image as Image_mod

    w, h = img.size
    longest = max(w, h)
    if longest <= max_dim or max_dim <= 0:
        return img, False

    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resampling = getattr(Image_mod, "Resampling", Image_mod)
    resized = img.resize((new_w, new_h), resampling.LANCZOS)
    return resized, True


def _trim_bottom_floor_reflection(
    rgb_u8: Any,
    alpha_u8: Any,
    np_mod: Any,
) -> tuple[Any, bool]:
    """Gently trim a glossy floor reflection attached to the bottom edge of a cutout.

    Only triggers when the foreground height is >= 48 px and a bottom band (<= 28%
    of foreground height) vertically mirrors the colors directly above the seam
    while exhibiting reflection attenuation (faded alpha, desaturated/dimmed RGB,
    or softer vertical gradients).
    """
    fg = alpha_u8 > 16
    if not bool(fg.any()):
        return alpha_u8, False

    ys, _xs = np_mod.where(fg)
    y0, y1 = int(ys.min()), int(ys.max())
    fh = y1 - y0 + 1
    if fh < 48:
        return alpha_u8, False

    y_min = y0 + int(fh * 0.72)
    y_max = y0 + int(fh * 0.92)

    best_split_y: int | None = None
    best_score = float("inf")

    for split_y in range(y_min, y_max + 1):
        refl_h = y1 - split_y + 1
        if refl_h < 4 or split_y - refl_h < y0:
            continue

        below_a = alpha_u8[split_y : y1 + 1]
        above_a = alpha_u8[split_y - refl_h : split_y][::-1]
        below_fg = below_a > 16
        below_count = int(below_fg.sum())
        if below_count < 16:
            continue

        overlap = below_fg & (above_a > 16)
        overlap_count = int(overlap.sum())
        if overlap_count / float(below_count) < 0.55:
            continue

        below_rgb = rgb_u8[split_y : y1 + 1].astype(np_mod.float32) / 255.0
        above_rgb = rgb_u8[split_y - refl_h : split_y][::-1].astype(np_mod.float32) / 255.0
        b_vals = below_rgb[overlap]
        a_vals = above_rgb[overlap]

        mean_diff = float(np_mod.mean(np_mod.abs(b_vals - a_vals)))
        if mean_diff > 0.24:
            continue

        b_norm = b_vals / np_mod.maximum(b_vals.mean(axis=1, keepdims=True), 0.05)
        a_norm = a_vals / np_mod.maximum(a_vals.mean(axis=1, keepdims=True), 0.05)
        chroma_mirror_diff = float(np_mod.mean(np_mod.abs(b_norm - a_norm)))
        if chroma_mirror_diff > 0.28:
            continue

        mean_a_below = float(below_a[overlap].mean())
        mean_a_above = float(above_a[overlap].mean())
        alpha_faded = (mean_a_below < mean_a_above * 0.90) or (
            mean_a_below < 215.0 and mean_a_above > 235.0
        )

        sat_below = float((b_vals.max(axis=1) - b_vals.min(axis=1)).mean())
        sat_above = float((a_vals.max(axis=1) - a_vals.min(axis=1)).mean())
        lum_below = float(b_vals.mean())
        lum_above = float(a_vals.mean())
        grad_below = float(np_mod.mean(np_mod.abs(np_mod.diff(below_rgb, axis=0))))
        grad_above = float(np_mod.mean(np_mod.abs(np_mod.diff(above_rgb, axis=0))))

        visually_attenuated = (
            sat_above > 0.06
            and sat_below < sat_above * 0.85
            and lum_below < lum_above * 0.96
        ) or (
            grad_above > 0.015
            and grad_below < grad_above * 0.70
            and lum_below < lum_above * 0.95
        )
        if not (alpha_faded or visually_attenuated):
            continue

        score = mean_diff + 0.5 * chroma_mirror_diff
        if score < best_score - 1e-4 or (
            abs(score - best_score) <= 1e-4
            and (best_split_y is None or split_y > best_split_y)
        ):
            best_score = score
            best_split_y = split_y

    if best_split_y is None:
        return alpha_u8, False

    out_alpha = alpha_u8.copy()
    out_alpha[best_split_y : y1 + 1, :] = 0
    if not bool((out_alpha > 0).any()):
        return alpha_u8, False
    return out_alpha, True


def _keep_largest_fg_component(fg_mask: Any, np_mod: Any) -> Any:
    """Return boolean mask keeping only the largest connected foreground component."""
    if not bool(fg_mask.any()):
        return fg_mask

    try:
        from scipy import ndimage as _ndi

        structure = np_mod.ones((3, 3), dtype=int)
        labeled, num_features = _ndi.label(fg_mask, structure=structure)
        if num_features <= 1:
            return fg_mask
        counts = np_mod.bincount(labeled.ravel())
        counts[0] = 0
        best_label = int(counts.argmax())
        return labeled == best_label
    except ImportError:
        pass

    from collections import deque

    h, w = fg_mask.shape
    visited = np_mod.zeros((h, w), dtype=bool)
    best_pixels: list[tuple[int, int]] = []
    ys, xs = np_mod.where(fg_mask)
    for sy_raw, sx_raw in zip(ys.tolist(), xs.tolist()):
        if visited[sy_raw, sx_raw]:
            continue
        comp: list[tuple[int, int]] = []
        q: deque[tuple[int, int]] = deque([(sy_raw, sx_raw)])
        visited[sy_raw, sx_raw] = True
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if 0 <= nx < w and not visited[ny, nx] and fg_mask[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
        if len(comp) > len(best_pixels):
            best_pixels = comp

    out = np_mod.zeros((h, w), dtype=bool)
    if best_pixels:
        py = np_mod.array([p[0] for p in best_pixels], dtype=np_mod.intp)
        px = np_mod.array([p[1] for p in best_pixels], dtype=np_mod.intp)
        out[py, px] = True
    return out


def _erode_alpha_mask(
    alpha_u8: Any, erode_px: int, np_mod: Any, Image_mod: Any, ImageFilter_mod: Any
) -> Any:
    """Erode alpha channel by ``erode_px`` pixels while guarding against empty collapse."""
    if erode_px <= 0:
        return alpha_u8
    eroded_img = Image_mod.fromarray(alpha_u8, mode="L").filter(
        ImageFilter_mod.MinFilter(size=2 * erode_px + 1)
    )
    eroded = np_mod.asarray(eroded_img, dtype=np_mod.uint8)
    if not bool((eroded > 0).any()):
        return alpha_u8
    return eroded


def _decontaminate_border_colors(
    rgb_u8: Any,
    alpha_u8: Any,
    erode_px: int,
    np_mod: Any,
    Image_mod: Any,
    ImageFilter_mod: Any,
) -> Any:
    """Replace bright/fringe border RGB near the cutout edge with interior foreground RGB."""
    fg = alpha_u8 > 0
    if not bool(fg.any()):
        return rgb_u8

    interior_pad = max(1, erode_px + 1)
    interior_img = Image_mod.fromarray(
        (fg.astype(np_mod.uint8) * 255), mode="L"
    ).filter(ImageFilter_mod.MinFilter(size=2 * interior_pad + 1))
    interior = np_mod.asarray(interior_img, dtype=np_mod.uint8) > 128
    border = fg & (~interior)

    out_rgb = rgb_u8.copy()
    if bool(interior.any()) and bool(border.any()):
        filled = False
        try:
            from scipy import ndimage as _ndi

            indices = _ndi.distance_transform_edt(
                ~interior, return_distances=False, return_indices=True
            )
            by, bx = np_mod.where(border)
            ny = indices[0, by, bx]
            nx = indices[1, by, bx]
            out_rgb[by, bx] = rgb_u8[ny, nx]
            filled = True
        except ImportError:
            pass

        if not filled:
            mask_f = interior.astype(np_mod.float32)
            weight_img = Image_mod.fromarray(
                (mask_f * 255.0).astype(np_mod.uint8), mode="L"
            ).filter(ImageFilter_mod.BoxBlur(radius=interior_pad + 2))
            weight = np_mod.asarray(weight_img, dtype=np_mod.float32) / 255.0
            for ch in range(3):
                masked_ch = Image_mod.fromarray(
                    (rgb_u8[:, :, ch].astype(np_mod.float32) * mask_f).astype(
                        np_mod.uint8
                    ),
                    mode="L",
                ).filter(ImageFilter_mod.BoxBlur(radius=interior_pad + 2))
                ch_avg = np_mod.asarray(masked_ch, dtype=np_mod.float32)
                valid = border & (weight > 1e-4)
                out_rgb[valid, ch] = np_mod.clip(
                    ch_avg[valid] / weight[valid], 0.0, 255.0
                ).astype(np_mod.uint8)

    # Set transparent pixels to clean #E5E7EB RGB so resizing never bleeds black/white fringes.
    out_rgb[~fg] = np_mod.array(STUDIO_BG_RGB, dtype=np_mod.uint8)
    return out_rgb


def apply_cutout_hygiene(
    rgba_img: Any,
    *,
    margin_ratio: float = 0.11,
    erode_px: int | None = None,
    trim_reflection: bool = True,
    warnings: list[str] | None = None,
    np_mod: Any | None = None,
    Image_mod: Any | None = None,
    ImageFilter_mod: Any | None = None,
) -> Any:
    """Clean RGBA cutout on CPU: largest component, reflection trim, 1-2px erosion, border defringe, 10-12% #E5E7EB pad."""
    if np_mod is None:
        import numpy as np_mod
    if Image_mod is None or ImageFilter_mod is None:
        from PIL import Image as Image_mod, ImageFilter as ImageFilter_mod

    rgba = rgba_img.convert("RGBA")
    arr = np_mod.asarray(rgba, dtype=np_mod.uint8).copy()
    h, w = arr.shape[:2]

    fg_mask = arr[:, :, 3] > 127
    if not bool(fg_mask.any()):
        fg_mask = arr[:, :, 3] > 0
    if not bool(fg_mask.any()):
        return rgba

    # 1) Keep only largest connected foreground component (drops detached scraps/clutter).
    largest_mask = _keep_largest_fg_component(fg_mask, np_mod)
    arr[~largest_mask, 3] = 0

    # 1b) Gently trim bottom-edge floor reflections when bottom rows mirror the subject.
    if trim_reflection:
        trimmed_alpha, did_trim = _trim_bottom_floor_reflection(
            arr[:, :, :3], arr[:, :, 3], np_mod
        )
        if did_trim:
            arr[:, :, 3] = trimmed_alpha
            if warnings is not None:
                warnings.append("Trimmed bottom-edge floor reflection from cutout.")

    # 2) Erode 1-2 px on alpha and decontaminate edge RGB colors.
    if erode_px is None:
        erode_px = min(2, max(1, min(h, w) // 256))
    eroded_alpha = _erode_alpha_mask(
        arr[:, :, 3], erode_px, np_mod, Image_mod, ImageFilter_mod
    )
    clean_rgb = _decontaminate_border_colors(
        arr[:, :, :3], eroded_alpha, erode_px, np_mod, Image_mod, ImageFilter_mod
    )

    clean_arr = np_mod.dstack([clean_rgb, eroded_alpha])
    clean_rgba = Image_mod.fromarray(clean_arr, mode="RGBA")

    # 3) Tight-crop and center on square canvas with 10-12% margin and #E5E7EB transparent fill.
    ys, xs = np_mod.where(eroded_alpha > 0)
    if len(xs) == 0:
        return clean_rgba

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    cropped = clean_rgba.crop((x0, y0, x1 + 1, y1 + 1))
    cw, ch = cropped.size

    fg_fraction = max(0.5, 1.0 - 2.0 * float(margin_ratio))
    canvas_side = max(cw, ch, int(round(max(cw, ch) / fg_fraction)))
    canvas = Image_mod.new("RGBA", (canvas_side, canvas_side), (*STUDIO_BG_RGB, 0))
    ox = (canvas_side - cw) // 2
    oy = (canvas_side - ch) // 2
    canvas.paste(cropped, (ox, oy), cropped)
    return canvas


def composite_studio_rgb(
    rgba_img: Any,
    *,
    bg_rgb: tuple[int, int, int] = STUDIO_BG_RGB,
    np_mod: Any | None = None,
    Image_mod: Any | None = None,
) -> Any:
    """Alpha-composite an RGBA cutout onto flat #E5E7EB (229, 231, 235) RGB."""
    if np_mod is None:
        import numpy as np_mod
    if Image_mod is None:
        from PIL import Image as Image_mod

    rgba = rgba_img.convert("RGBA")
    arr = np_mod.asarray(rgba, dtype=np_mod.float32) / 255.0
    alpha = arr[:, :, 3:4]
    bg = np_mod.array(bg_rgb, dtype=np_mod.float32).reshape(1, 1, 3) / 255.0
    comp = arr[:, :, :3] * alpha + bg * (1.0 - alpha)
    return Image_mod.fromarray(np_mod.clip(comp * 255.0, 0.0, 255.0).astype(np_mod.uint8), "RGB")


def apply_clean_studio_stylization(
    img: Any,
    *,
    np_mod: Any | None = None,
    Image_mod: Any | None = None,
    ImageFilter_mod: Any | None = None,
) -> Any:
    """0-VRAM CPU studio cleanup: edge-preserving smoothing + gentle luminance leveling."""
    if np_mod is None:
        import numpy as np_mod
    if Image_mod is None or ImageFilter_mod is None:
        from PIL import Image as Image_mod, ImageFilter as ImageFilter_mod

    has_alpha = img.mode == "RGBA"
    capped_img, _ = _cap_image_max_dim(img, max_dim=MAX_PREPROCESS_DIM, Image_mod=Image_mod)
    rgba = capped_img.convert("RGBA")
    arr = np_mod.asarray(rgba, dtype=np_mod.uint8).copy()
    alpha_u8 = arr[:, :, 3]
    fg = alpha_u8 > 0
    if not bool(fg.any()):
        return img

    rgb = arr[:, :, :3]

    # Edge-preserving smoothing (bilateral when cv2 is available, else Pillow median + subtle unsharp).
    smoothed = None
    try:
        import cv2 as _cv2

        bgr = _cv2.cvtColor(rgb, _cv2.COLOR_RGB2BGR)
        bgr_smooth = _cv2.bilateralFilter(bgr, d=7, sigmaColor=28, sigmaSpace=28)
        smoothed = _cv2.cvtColor(bgr_smooth, _cv2.COLOR_BGR2RGB)
    except ImportError:
        pass

    if smoothed is None:
        pil_rgb = Image_mod.fromarray(rgb, mode="RGB")
        pil_med = pil_rgb.filter(ImageFilter_mod.MedianFilter(size=3))
        pil_sharp = pil_med.filter(
            ImageFilter_mod.UnsharpMask(radius=1.0, percent=60, threshold=4)
        )
        smoothed = np_mod.asarray(pil_sharp, dtype=np_mod.uint8)

    # Gentle shadow lift & highlight roll-off on foreground luminance while preserving chroma.
    fg_f = smoothed.astype(np_mod.float32) / 255.0
    lum = 0.2126 * fg_f[:, :, 0] + 0.7152 * fg_f[:, :, 1] + 0.0722 * fg_f[:, :, 2]
    fg_lums = lum[fg]
    if fg_lums.size > 0:
        p05 = float(np_mod.percentile(fg_lums, 5))
        p95 = float(np_mod.percentile(fg_lums, 95))
        if p95 - p05 > 0.08:
            # Lift deep shadows slightly toward 0.14 and soft-clamp harsh highlights toward 0.90.
            target_lum = np_mod.clip(
                0.14 + (lum - p05) * (0.76 / (p95 - p05)),
                0.04,
                0.92,
            )
            scale = np_mod.where(lum > 1e-4, target_lum / np_mod.maximum(lum, 1e-4), 1.0)
            scale = np_mod.clip(0.55 + 0.45 * scale, 0.75, 1.35)
            leveled = np_mod.clip(fg_f * scale[:, :, None], 0.0, 1.0)
            rgb_out = (leveled * 255.0).astype(np_mod.uint8)
        else:
            rgb_out = smoothed
    else:
        rgb_out = smoothed

    rgb_out[~fg] = np_mod.array(STUDIO_BG_RGB, dtype=np_mod.uint8)
    out_rgba = Image_mod.fromarray(np_mod.dstack([rgb_out, alpha_u8]), mode="RGBA")
    if has_alpha:
        return out_rgba
    return composite_studio_rgb(out_rgba, np_mod=np_mod, Image_mod=Image_mod)


def _remove_background(
    image_path: Path,
    out_dir: Path,
    stem: str,
    np: Any,
    Image: Any,
    warnings: list[str],
) -> tuple[Any, Path]:
    """Run background removal via cached bria-rmbg.onnx and apply CPU cutout hygiene."""
    raw_img = Image.open(image_path)
    try:
        from PIL import ImageOps

        raw_img = ImageOps.exif_transpose(raw_img)
    except Exception:
        pass

    orig_w, orig_h = raw_img.size
    raw_img, was_resized = _cap_image_max_dim(
        raw_img, max_dim=MAX_PREPROCESS_DIM, Image_mod=Image
    )
    if was_resized:
        warnings.append(
            f"Capped input image from {orig_w}x{orig_h} to {raw_img.size[0]}x{raw_img.size[1]} "
            f"(max_dim={MAX_PREPROCESS_DIM}) before background removal."
        )

    fg_rgba = None
    if raw_img.mode == "RGBA":
        alpha = np.asarray(raw_img)[:, :, 3]
        if int(alpha.min()) < 250:
            fg_rgba = raw_img
            warnings.append("Input image already contained alpha channel; skipped rembg.")

    if fg_rgba is None:
        import rembg

        session = None
        try:
            session = rembg.new_session("bria-rmbg")
        except Exception as exc:
            warnings.append(f"bria-rmbg session unavailable ({exc}); falling back to u2net.")
            session = rembg.new_session("u2net")

        try:
            fg_rgba = rembg.remove(
                raw_img.convert("RGB"),
                session=session,
                bgcolor=[255, 255, 255, 0],
            ).convert("RGBA")
        finally:
            del session
            gc.collect()

    fg_rgba = apply_cutout_hygiene(
        fg_rgba, warnings=warnings, np_mod=np, Image_mod=Image
    )
    cutout_path = out_dir / f"{stem}_cutout.png"
    fg_rgba.save(cutout_path, format="PNG")
    return fg_rgba, cutout_path


def _ensure_hy3dgen_on_path(repo_root: Path) -> Path:
    hy_repo = repo_root / "repos" / "Hunyuan3D-2GP"
    if not hy_repo.is_dir():
        raise FileNotFoundError(f"Hunyuan3D-2GP repo not found at {hy_repo}")
    if str(hy_repo) not in sys.path:
        sys.path.insert(0, str(hy_repo))
    return hy_repo


def _run_standalone_delight(
    rgba_img: Any,
    repo_root: Path,
    profile: int,
    torch: Any,
    np: Any,
    Image: Any,
    warnings: list[str],
) -> tuple[Any, float]:
    """Run hunyuan3d-delight-v2-0 as a standalone pass for TripoSR or shape-only runs."""
    _ensure_hy3dgen_on_path(repo_root)
    import huggingface_hub
    from mmgp import offload
    from hy3dgen.texgen.utils.dehighlight_utils import Light_Shadow_Remover

    model_path = huggingface_hub.snapshot_download(
        repo_id="tencent/Hunyuan3D-2",
        allow_patterns=["hunyuan3d-delight-v2-0/*"],
    )
    delight_path = os.path.join(model_path, "hunyuan3d-delight-v2-0")

    class _DelightConfig:
        def __init__(self, ckpt_path: str) -> None:
            self.device = "cpu"
            self.light_remover_ckpt_path = ckpt_path

    torch.cuda.reset_peak_memory_stats()
    torch.set_default_device(None)
    remover = Light_Shadow_Remover(_DelightConfig(delight_path))
    pipe = offload.extract_models("delight_worker", remover)
    offload_kwargs: dict[str, Any] = {}
    if profile not in (1, 3):
        offload_kwargs["budgets"] = {"*": 2200}
    offload.profile(pipe, profile_no=profile, verboseLevel=1, **offload_kwargs)

    orig_size = rgba_img.size
    orig_alpha = rgba_img.convert("RGBA").split()[3]
    try:
        delighted_rgb = remover(rgba_img).convert("RGB").resize(
            orig_size, Image.Resampling.LANCZOS
        )
        delighted_rgba = Image.merge("RGBA", (*delighted_rgb.split(), orig_alpha))
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    except Exception as exc:
        warnings.append(f"Standalone delight pass failed ({exc}); using original image.")
        delighted_rgba = rgba_img
        peak_mb = 0.0
    finally:
        torch.set_default_device(None)
        del remover, pipe
        _clear_cuda(torch)

    return delighted_rgba, peak_mb


def _run_triposr(
    rgba_img: Any,
    out_dir: Path,
    stem: str,
    repo_root: Path,
    mc_resolution: int,
    torch: Any,
    np: Any,
    trimesh: Any,
    Image: Any,
    warnings: list[str],
) -> tuple[Path, float]:
    triposr_repo = repo_root / "repos" / "TripoSR"
    if not triposr_repo.is_dir():
        raise FileNotFoundError(f"TripoSR repo not found at {triposr_repo}")
    if str(triposr_repo) not in sys.path:
        sys.path.insert(0, str(triposr_repo))

    _install_torchmcubes_shim(torch, np, warnings)

    from tsr.system import TSR
    from tsr.utils import resize_foreground

    torch.cuda.reset_peak_memory_stats()
    model = TSR.from_pretrained(
        "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
    )
    model.renderer.set_chunk_size(8192)
    model.half()
    model.to("cuda:0")

    fg = resize_foreground(rgba_img.convert("RGBA"), 0.85)
    fg_np = np.array(fg).astype(np.float32) / 255.0
    fg_rgb = fg_np[:, :, :3] * fg_np[:, :, 3:4] + (1.0 - fg_np[:, :, 3:4]) * 0.5
    proc_img = Image.fromarray((fg_rgb * 255.0).astype(np.uint8))

    try:
        with torch.no_grad():
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.float16):
                scene_codes = model([proc_img], device="cuda:0")
                meshes = model.extract_mesh(
                    scene_codes, has_vertex_color=True, resolution=mc_resolution
                )
        mesh = meshes[0]
        # Rotate TripoSR Z-up/Y-forward into standard GLB Y-up (+Z front)
        mesh.apply_transform(
            trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
        )
        out_glb = out_dir / f"{stem}_triposr.glb"
        mesh.export(out_glb)
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    finally:
        del model
        _clear_cuda(torch)

    return out_glb, peak_mb


def _run_hunyuan2mini(
    rgba_img: Any,
    out_dir: Path,
    stem: str,
    repo_root: Path,
    *,
    profile: int,
    steps: int,
    guidance_scale: float,
    octree_res: int,
    max_faces: int,
    seed: int,
    output_suffix: str,
    torch: Any,
) -> tuple[Path, float]:
    _ensure_hy3dgen_on_path(repo_root)
    from mmgp import offload
    from hy3dgen.shapegen import (
        DegenerateFaceRemover,
        FaceReducer,
        FloaterRemover,
        Hunyuan3DDiTFlowMatchingPipeline,
    )
    from hy3dgen.shapegen.pipelines import export_to_trimesh

    torch.cuda.reset_peak_memory_stats()
    torch.set_default_device("cpu")
    i23d_worker = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mini",
        subfolder="hunyuan3d-dit-v2-mini",
        use_safetensors=True,
        variant="fp16",
        dtype=torch.float16,
        device="cpu",
    )
    _replace_property_getter(i23d_worker, "_execution_device", lambda self: "cuda")
    pipe = offload.extract_models("i23d_worker", i23d_worker)
    offload_kwargs: dict[str, Any] = {}
    if profile < 5:
        offload_kwargs["pinnedMemory"] = "i23d_worker/model"
    if profile not in (1, 3):
        offload_kwargs["budgets"] = {"*": 2200}
    offload.default_verboseLevel = 1
    offload.profile(pipe, profile_no=profile, verboseLevel=1, **offload_kwargs)

    try:
        generator = torch.Generator().manual_seed(seed)
        outputs = i23d_worker(
            image=rgba_img,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=generator,
            octree_resolution=octree_res,
            num_chunks=20000,
            mc_algo="mc",
            output_type="mesh",
        )
        mesh = export_to_trimesh(outputs)[0]
        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
        mesh = FaceReducer()(mesh, max_facenum=max_faces)

        out_glb = out_dir / f"{stem}{output_suffix}"
        mesh.export(out_glb)
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    finally:
        torch.set_default_device(None)
        del i23d_worker, pipe
        _clear_cuda(torch)

    return out_glb, peak_mb


def _run_hunyuan_paint(
    base_glb: Path,
    rgba_img: Any,
    out_dir: Path,
    stem: str,
    repo_root: Path,
    *,
    gpu_delight: bool = False,
    profile: int,
    texture_size: int,
    torch: Any,
    np: Any,
    trimesh: Any,
    Image: Any,
) -> tuple[Path, list[Path], float]:
    _ensure_hy3dgen_on_path(repo_root)
    import huggingface_hub
    from diffusers import DiffusionPipeline
    from mmgp import offload
    import hy3dgen.texgen.pipelines as _tex_pipes
    from hy3dgen.texgen.pipelines import Hunyuan3DPaintPipeline, Hunyuan3DTexGenConfig

    _orig_from_pretrained = DiffusionPipeline.from_pretrained.__func__

    @classmethod
    def _trusted_from_pretrained(cls: Any, *args: Any, **kwargs: Any) -> Any:
        if "custom_pipeline" in kwargs:
            kwargs.setdefault("trust_remote_code", True)
        return _orig_from_pretrained(cls, *args, **kwargs)

    DiffusionPipeline.from_pretrained = _trusted_from_pretrained

    _orig_torch_load = torch.load

    def _safetensors_fallback_load(f: Any, *args: Any, **kwargs: Any) -> Any:
        if (
            isinstance(f, (str, os.PathLike))
            and str(f).endswith("diffusion_pytorch_model.bin")
            and not os.path.exists(f)
        ):
            st_path = str(f)[:-4] + ".safetensors"
            if os.path.exists(st_path):
                from safetensors.torch import load_file

                return load_file(st_path, device="cpu")
        return _orig_torch_load(f, *args, **kwargs)

    torch.load = _safetensors_fallback_load

    class _PassthroughDelight:
        def __init__(self, _cfg: Any) -> None:
            pass

        def __call__(self, image: Any) -> Any:
            if image.mode == "RGBA":
                arr = np.array(image).astype(np.float32) / 255.0
                bg = np.array(STUDIO_BG_RGB, dtype=np.float32).reshape(1, 1, 3) / 255.0
                rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * bg
                return Image.fromarray((rgb * 255.0).astype(np.uint8), "RGB")
            return image.convert("RGB")

    texgen_worker = None
    pipe = None
    texture_paths: list[Path] = []
    try:
        # Ensure default device is CPU (not leaked 'cuda' from prior mmgp.offload.profile)
        # so EulerAncestralDiscreteScheduler.__init__ builds alphas_cumprod on CPU.
        torch.set_default_device(None)
        torch.cuda.reset_peak_memory_stats()
        allow_patterns = (
            ["hunyuan3d-delight-v2-0/*", "hunyuan3d-paint-v2-0/*"]
            if gpu_delight
            else ["hunyuan3d-paint-v2-0/*"]
        )
        model_path = huggingface_hub.snapshot_download(
            repo_id="tencent/Hunyuan3D-2",
            allow_patterns=allow_patterns,
            ignore_patterns=[
                "hunyuan3d-paint-v2-0/unet/*.bin",
                "hunyuan3d-paint-v2-0/vae/*.bin",
            ],
        )
        delight_path = os.path.join(model_path, "hunyuan3d-delight-v2-0")
        paint_path = os.path.join(model_path, "hunyuan3d-paint-v2-0")

        cfg = Hunyuan3DTexGenConfig(delight_path, paint_path)
        cfg.render_size = texture_size
        cfg.texture_size = texture_size

        _orig_delight = _tex_pipes.Light_Shadow_Remover
        if not gpu_delight:
            _tex_pipes.Light_Shadow_Remover = _PassthroughDelight

        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float16)
        try:
            texgen_worker = Hunyuan3DPaintPipeline(cfg)
        finally:
            torch.set_default_dtype(prev_dtype)
            _tex_pipes.Light_Shadow_Remover = _orig_delight

        pipe = offload.extract_models("texgen_worker", texgen_worker)
        texgen_worker.models["multiview_model"].pipeline.vae.use_slicing = True
        offload_kwargs: dict[str, Any] = {}
        if profile not in (1, 3):
            offload_kwargs["budgets"] = {"*": 2200}
        offload.default_verboseLevel = 1
        offload.profile(pipe, profile_no=profile, verboseLevel=1, **offload_kwargs)

        mesh = trimesh.load(base_glb, force="mesh")
        textured_mesh = texgen_worker(mesh, rgba_img.convert("RGBA"))

        out_painted = out_dir / f"{stem}_hunyuan2mini_painted.glb"
        textured_mesh.export(out_painted)

        albedo_path = out_dir / f"{stem}_albedo_{texture_size}.png"
        tex_img = getattr(getattr(textured_mesh.visual, "material", None), "image", None)
        if tex_img is not None:
            if not isinstance(tex_img, Image.Image):
                tex_img = Image.fromarray(np.asarray(tex_img).astype(np.uint8))
            tex_img.convert("RGB").save(albedo_path)
            texture_paths.append(albedo_path)

        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    finally:
        torch.set_default_device(None)
        DiffusionPipeline.from_pretrained = _orig_from_pretrained
        torch.load = _orig_torch_load
        del texgen_worker, pipe
        _clear_cuda(torch)

    return out_painted, texture_paths, peak_mb


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.time()

    image_path = args.image.resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = configure_environment(args.repo_root)

    import numpy as np
    import torch
    import trimesh
    from PIL import Image

    warnings: list[str] = []
    print(
        f"[img23d-worker] backend={args.backend} bare_first={args.bare_first} "
        f"paint_only={args.paint_only} gpu_delight={args.gpu_delight} "
        f"stylize_input={args.stylize_input} stylize_only={args.stylize_only} "
        f"octree_res={args.octree_res} seed={args.seed}",
        flush=True,
    )

    stem = image_path.stem
    cutout_path: Path | None = None
    if args.remove_bg:
        rgba_img, cutout_path = _remove_background(
            image_path, out_dir, stem, np, Image, warnings
        )
    else:
        raw_img = Image.open(image_path)
        orig_w, orig_h = raw_img.size
        raw_img, was_resized = _cap_image_max_dim(
            raw_img, max_dim=MAX_PREPROCESS_DIM, Image_mod=Image
        )
        if was_resized:
            warnings.append(
                f"Capped input image from {orig_w}x{orig_h} to {raw_img.size[0]}x{raw_img.size[1]} "
                f"(max_dim={MAX_PREPROCESS_DIM})."
            )
        rgba_img = raw_img.convert("RGBA")

    effective_stylize = args.stylize_input
    if effective_stylize == "pixar" and (
        args.stylize_model_dir is None or not args.stylize_model_dir.exists()
    ):
        warnings.append(
            "Requested --stylize-input pixar without an existing --stylize-model-dir; "
            "falling back to CPU clean_studio stylization."
        )
        effective_stylize = "clean_studio"

    if args.stylize_only:
        stylize_peak = 0.0
        backend_used = "clean_studio_fallback" if args.stylize_input == "pixar" else "worker_clean_studio"
        if effective_stylize == "pixar" and args.stylize_model_dir is not None:
            try:
                _enforce_vram_ceiling(
                    torch, reserve_vram_gb=args.reserve_vram, hard_cap_gb=args.hard_cap_vram
                )
                from diffusers import AutoPipelineForImage2Image

                torch.set_default_device(None)
                torch.cuda.reset_peak_memory_stats()
                pipe = AutoPipelineForImage2Image.from_pretrained(
                    str(args.stylize_model_dir),
                    torch_dtype=torch.float16,
                )
                pipe.enable_model_cpu_offload()
                studio_in = composite_studio_rgb(rgba_img, np_mod=np, Image_mod=Image)
                gen = torch.Generator().manual_seed(args.seed)
                out_rgb = pipe(
                    prompt=(
                        "Stylized 3D Pixar-inspired character in centered front A-pose, "
                        "flat #E5E7EB studio background, soft neutral lighting"
                    ),
                    image=studio_in,
                    strength=0.45,
                    generator=gen,
                ).images[0]
                stylize_peak = torch.cuda.max_memory_allocated() / (1024**2)
                rgba_img = out_rgb.convert("RGBA")
                backend_used = "local_diffusers"
                del pipe
                _clear_cuda(torch)
            except Exception as exc:
                warnings.append(
                    f"Local diffusers stylizer failed ({exc}); falling back to CPU clean_studio."
                )
                rgba_img = apply_clean_studio_stylization(
                    rgba_img, np_mod=np, Image_mod=Image
                )
                backend_used = "clean_studio_fallback"
        elif effective_stylize in ("clean_studio", "pixar"):
            rgba_img = apply_clean_studio_stylization(
                rgba_img, np_mod=np, Image_mod=Image
            )

        out_stylized = out_dir / f"{stem}_pixar.png"
        rgba_img.save(out_stylized, format="PNG")
        stylizer_payload = {
            "schema_version": "1.0",
            "output_image_path": str(out_stylized),
            "mode": "pixar" if backend_used == "local_diffusers" else effective_stylize,
            "backend": backend_used,
            "elapsed_s": round(time.time() - t_start, 3),
            "peak_vram_mb": round(stylize_peak, 1),
            "warnings": warnings,
        }
        print(f"STYLIZER_RESULT {json.dumps(stylizer_payload)}", flush=True)
        return 0

    _enforce_vram_ceiling(
        torch, reserve_vram_gb=args.reserve_vram, hard_cap_gb=args.hard_cap_vram
    )

    if effective_stylize in ("clean_studio", "pixar"):
        rgba_img = apply_clean_studio_stylization(rgba_img, np_mod=np, Image_mod=Image)
        if cutout_path is not None:
            rgba_img.save(cutout_path, format="PNG")

    clean_ref_path = out_dir / f"{stem}_clean_ref.png"
    composite_studio_rgb(rgba_img, np_mod=np, Image_mod=Image).save(
        clean_ref_path, format="PNG"
    )

    peak_vram_mb = 0.0
    texture_paths: list[Path] = []
    paint_failed = False
    paint_error: str | None = None

    if args.paint_only:
        if args.base_mesh is None:
            raise ValueError("--base-mesh is required when --paint-only is set.")
        base_glb = args.base_mesh.resolve()
        if not base_glb.is_file():
            raise FileNotFoundError(f"Base mesh not found: {base_glb}")
        try:
            mesh_path, texture_paths, paint_peak = _run_hunyuan_paint(
                base_glb,
                rgba_img,
                out_dir,
                stem,
                repo_root,
                gpu_delight=args.gpu_delight,
                profile=args.profile,
                texture_size=args.texture_size,
                torch=torch,
                np=np,
                trimesh=trimesh,
                Image=Image,
            )
            peak_vram_mb = max(peak_vram_mb, paint_peak)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            paint_failed = True
            paint_error = str(exc)
            warnings.append(
                f"Hunyuan3D-Paint failed ({exc}); returning untextured base mesh."
            )
            mesh_path = base_glb

    elif args.backend == "triposr":
        if args.delight:
            rgba_img, delight_peak = _run_standalone_delight(
                rgba_img, repo_root, args.profile, torch, np, Image, warnings
            )
            peak_vram_mb = max(peak_vram_mb, delight_peak)
        mesh_path, stage_peak = _run_triposr(
            rgba_img,
            out_dir,
            stem,
            repo_root,
            args.octree_res,
            torch,
            np,
            trimesh,
            Image,
            warnings,
        )
        peak_vram_mb = max(peak_vram_mb, stage_peak)

    elif args.backend == "hunyuan2mini":
        if args.delight:
            rgba_img, delight_peak = _run_standalone_delight(
                rgba_img, repo_root, args.profile, torch, np, Image, warnings
            )
            peak_vram_mb = max(peak_vram_mb, delight_peak)
        mesh_path, stage_peak = _run_hunyuan2mini(
            rgba_img,
            out_dir,
            stem,
            repo_root,
            profile=args.profile,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            octree_res=args.octree_res,
            max_faces=args.max_faces,
            seed=args.seed,
            output_suffix="_hunyuan2mini.glb",
            torch=torch,
        )
        peak_vram_mb = max(peak_vram_mb, stage_peak)

    else:  # hunyuan2mini_paint
        base_glb, shape_peak = _run_hunyuan2mini(
            rgba_img,
            out_dir,
            stem,
            repo_root,
            profile=args.profile,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            octree_res=args.octree_res,
            max_faces=args.max_faces,
            seed=args.seed,
            output_suffix="_hunyuan2mini_base.glb",
            torch=torch,
        )
        peak_vram_mb = max(peak_vram_mb, shape_peak)

        if args.bare_first:
            mesh_path = base_glb
        else:
            try:
                mesh_path, texture_paths, paint_peak = _run_hunyuan_paint(
                    base_glb,
                    rgba_img,
                    out_dir,
                    stem,
                    repo_root,
                    gpu_delight=args.gpu_delight,
                    profile=args.profile,
                    texture_size=args.texture_size,
                    torch=torch,
                    np=np,
                    trimesh=trimesh,
                    Image=Image,
                )
                peak_vram_mb = max(peak_vram_mb, paint_peak)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                paint_failed = True
                paint_error = str(exc)
                warnings.append(
                    f"Hunyuan3D-Paint failed ({exc}); returning untextured base mesh."
                )
                mesh_path = base_glb

    elapsed_s = round(time.time() - t_start, 3)
    result = {
        "schema_version": "1.0",
        "mesh_path": str(mesh_path),
        "texture_paths": [str(p) for p in texture_paths],
        "cutout_path": str(cutout_path) if cutout_path is not None else None,
        "clean_ref_path": str(clean_ref_path) if clean_ref_path is not None else None,
        "backend": "hunyuan2mini_paint" if args.paint_only else args.backend,
        "elapsed_s": elapsed_s,
        "peak_vram_mb": round(peak_vram_mb, 1),
        "warnings": warnings,
        "paint_failed": paint_failed,
        "paint_error": paint_error,
    }
    print(f"IMG23D_RESULT {json.dumps(result)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
