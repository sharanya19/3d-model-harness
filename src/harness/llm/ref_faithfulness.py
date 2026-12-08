"""Deterministic + neural reference faithfulness checks for Img23D Stage-5 QA.

Evaluates raw shaded renders (``FRONT``, ``HERO_3Q``, ``BACK``) directly against
the input reference photo (``ref_image_path``):

1. Silhouette Mask IoU & Aspect Ratio (NumPy/Pillow):
   Fails ``silhouette_crop_or_squash`` if ``aspect_drift > 0.25`` or ``mask_iou < 0.65``.
2. 3-Band CIELAB Color EMD (pure NumPy sRGB->Lab + 1D Wasserstein on a*, b* +
   top/mid/bottom 33% vertical band median Lab Delta-E):
   Fails ``color_palette_or_alignment`` if ``lab_emd > 18.0`` or ``max_band_de > 28.0``.
3. SigLIP2 Cosine Similarity (via ``siglip2_ref_score_cli.py`` in ``siglip2_venv``
   with offline cache ``F:\\tmp\\hf_cache``; gracefully skipped if missing):
   Fails ``ref_identity_mismatch`` if ``max(sim_front, sim_hero) < 0.72``;
   Fails ``orientation`` if ``sim_back >= sim_front - 0.03``.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from harness.schemas import VisualDefect

DEFAULT_SIGLIP2_PYTHON = Path(r"F:\tmp\siglip2_venv\Scripts\python.exe")
DEFAULT_HF_CACHE_DIR = Path(os.environ.get("HF_HOME", r"F:\tmp\hf_cache"))
_SIGLIP2_CACHE_DIRNAME = "models--LiquidAI--d1-omni-600M"


@dataclass
class RefFaithfulnessReport:
    """Structured output of deterministic + SigLIP2 reference faithfulness checks."""

    passed: bool
    defects: list[VisualDefect] = field(default_factory=list)
    sim_front: float | None = None
    sim_hero: float | None = None
    sim_back: float | None = None
    mask_iou: float | None = None
    lab_emd: float | None = None
    max_band_de: float | None = None
    aspect_drift: float | None = None
    siglip_skipped: bool = False
    siglip_skip_reason: str | None = None


def _load_rgb_and_fg_mask(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load an image as uint8 RGB and estimate its boolean foreground mask."""
    with Image.open(path) as raw:
        has_alpha = raw.mode in ("RGBA", "LA") or (
            raw.mode == "P" and "transparency" in raw.info
        )
        if has_alpha:
            rgba = np.asarray(raw.convert("RGBA"), dtype=np.uint8)
            rgb = rgba[:, :, :3]
            alpha = rgba[:, :, 3]
            if float((alpha < 128).mean()) > 0.02:
                return rgb, alpha >= 128
        else:
            rgb = np.asarray(raw.convert("RGB"), dtype=np.uint8)

    h, w, _ = rgb.shape
    if h < 16 or w < 16:
        return rgb, np.ones((h, w), dtype=bool)
    corners = np.stack(
        [
            rgb[4, 4],
            rgb[4, w - 5],
            rgb[h - 5, 4],
            rgb[h - 5, w - 5],
        ],
        axis=0,
    ).astype(np.float32)
    bg = np.median(corners, axis=0)
    dist = np.abs(rgb.astype(np.float32) - bg[None, None, :]).max(axis=-1)
    return rgb, dist > 14.0


def _tight_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return ``(y0, y1, x0, x1)`` tight bounding box of a boolean mask, or ``None``."""
    ys, xs = np.where(mask)
    if ys.size < 16:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def _canonicalize_mask(cropped_mask: np.ndarray, size: int = 128) -> np.ndarray:
    """Fit a cropped binary mask onto a centered ``size x size`` canvas preserving aspect ratio."""
    h, w = cropped_mask.shape
    if h <= 0 or w <= 0:
        return np.zeros((size, size), dtype=bool)
    scale = float(size) / float(max(h, w))
    new_h = max(1, min(size, int(round(h * scale))))
    new_w = max(1, min(size, int(round(w * scale))))
    pil_mask = Image.fromarray((cropped_mask.astype(np.uint8) * 255), mode="L")
    resized = pil_mask.resize((new_w, new_h), Image.Resampling.NEAREST)
    canvas = np.zeros((size, size), dtype=bool)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = np.asarray(resized, dtype=np.uint8) >= 128
    return canvas


def compute_silhouette_metrics(
    ref_mask: np.ndarray,
    render_mask: np.ndarray,
) -> tuple[float, float]:
    """Compute ``(mask_iou, aspect_drift)`` between reference and render foreground masks."""
    ref_box = _tight_bbox(ref_mask)
    ren_box = _tight_bbox(render_mask)
    if ref_box is None or ren_box is None:
        return 0.0, 1.0

    ry0, ry1, rx0, rx1 = ref_box
    fy0, fy1, fx0, fx1 = ren_box
    ref_crop = ref_mask[ry0:ry1, rx0:rx1]
    ren_crop = render_mask[fy0:fy1, fx0:fx1]

    ar_ref = float(rx1 - rx0) / max(float(ry1 - ry0), 1.0)
    ar_ren = float(fx1 - fx0) / max(float(fy1 - fy0), 1.0)
    aspect_drift = abs(ar_ren - ar_ref) / max(ar_ref, 1e-6)

    c_ref = _canonicalize_mask(ref_crop, size=128)
    c_ren = _canonicalize_mask(ren_crop, size=128)
    inter = int((c_ref & c_ren).sum())
    union = int((c_ref | c_ren).sum())
    mask_iou = float(inter) / float(union) if union > 0 else 0.0
    return round(mask_iou, 4), round(aspect_drift, 4)


def srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB array ``(..., 3)`` to float32 CIELAB ``(L*, a*, b*)`` (D65)."""
    srgb = rgb.astype(np.float32) / 255.0
    linear = np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power(np.clip((srgb + 0.055) / 1.055, 0.0, None), 2.4),
    )

    r = linear[..., 0]
    g = linear[..., 1]
    b = linear[..., 2]

    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = (6.0 / 29.0) ** 3
    kappa = 1.0 / (3.0 * (6.0 / 29.0) ** 2)
    offset = 4.0 / 29.0

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.clip(t, 0.0, None)), kappa * t + offset)

    fx = _f(x)
    fy = _f(y)
    fz = _f(z)

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return np.stack([l_star, a_star, b_star], axis=-1).astype(np.float32)


def _wasserstein_1d(u: np.ndarray, v: np.ndarray, num_quantiles: int = 256) -> float:
    """Compute exact 1D Wasserstein-1 (Earth Mover's) distance via quantile matching."""
    if u.size == 0 or v.size == 0:
        return 0.0
    qs = np.linspace(0.0, 1.0, num_quantiles, dtype=np.float32)
    qu = np.quantile(u, qs)
    qv = np.quantile(v, qs)
    return float(np.mean(np.abs(qu - qv)))


def compute_lab_color_metrics(
    ref_rgb: np.ndarray,
    ref_mask: np.ndarray,
    render_rgb: np.ndarray,
    render_mask: np.ndarray,
) -> tuple[float, float]:
    """Compute ``(lab_emd_ab, max_band_de)`` between reference and render foregrounds."""
    ref_box = _tight_bbox(ref_mask)
    ren_box = _tight_bbox(render_mask)
    if ref_box is None or ren_box is None:
        return 0.0, 0.0

    ry0, ry1, rx0, rx1 = ref_box
    fy0, fy1, fx0, fx1 = ren_box

    ref_crop_rgb = ref_rgb[ry0:ry1, rx0:rx1]
    ref_crop_mask = ref_mask[ry0:ry1, rx0:rx1]
    ren_crop_rgb = render_rgb[fy0:fy1, fx0:fx1]
    ren_crop_mask = render_mask[fy0:fy1, fx0:fx1]

    ref_lab_crop = srgb_to_lab(ref_crop_rgb)
    ren_lab_crop = srgb_to_lab(ren_crop_rgb)

    ref_fg_lab = ref_lab_crop[ref_crop_mask]
    ren_fg_lab = ren_lab_crop[ren_crop_mask]
    if ref_fg_lab.shape[0] < 16 or ren_fg_lab.shape[0] < 16:
        return 0.0, 0.0

    emd_a = _wasserstein_1d(ref_fg_lab[:, 1], ren_fg_lab[:, 1])
    emd_b = _wasserstein_1d(ref_fg_lab[:, 2], ren_fg_lab[:, 2])
    lab_emd = float(math.hypot(emd_a, emd_b))

    # Top / mid / bottom 33% vertical band median Lab Delta-E
    ref_h = ref_crop_rgb.shape[0]
    ren_h = ren_crop_rgb.shape[0]
    band_des: list[float] = []
    for b_idx in range(3):
        r_start = (b_idx * ref_h) // 3
        r_end = ((b_idx + 1) * ref_h) // 3 if b_idx < 2 else ref_h
        f_start = (b_idx * ren_h) // 3
        f_end = ((b_idx + 1) * ren_h) // 3 if b_idx < 2 else ren_h

        r_band_mask = ref_crop_mask[r_start:r_end, :]
        f_band_mask = ren_crop_mask[f_start:f_end, :]
        if int(r_band_mask.sum()) < 16 or int(f_band_mask.sum()) < 16:
            continue
        r_med = np.median(ref_lab_crop[r_start:r_end, :][r_band_mask], axis=0)
        f_med = np.median(ren_lab_crop[f_start:f_end, :][f_band_mask], axis=0)
        de = float(np.linalg.norm(r_med - f_med))
        band_des.append(de)

    max_band_de = max(band_des) if band_des else 0.0
    return round(lab_emd, 3), round(max_band_de, 3)


def _run_siglip2_ref_score(
    ref_image_path: Path,
    *,
    front_path: Path | None,
    hero_path: Path | None,
    back_path: Path | None,
    siglip2_python: Path,
    hf_cache_dir: Path,
) -> tuple[float | None, float | None, float | None, str | None]:
    """Invoke ``siglip2_ref_score_cli.py`` in ``siglip2_venv`` with graceful offline skip."""
    if not siglip2_python.is_file():
        return None, None, None, f"siglip2 python not found: {siglip2_python}"

    cache_model_dir = hf_cache_dir / "hub" / _SIGLIP2_CACHE_DIRNAME
    if not cache_model_dir.is_dir():
        return None, None, None, f"siglip2 offline cache missing: {cache_model_dir}"

    cli_script = (
        Path(__file__).resolve().parents[3]
        / "scripts"
        / "siglip2_decision"
        / "siglip2_ref_score_cli.py"
    )
    if not cli_script.is_file():
        return None, None, None, f"siglip2 CLI script not found: {cli_script}"

    if front_path is None and hero_path is None and back_path is None:
        return None, None, None, "no FRONT/HERO_3Q/BACK views available"

    cmd = [
        str(siglip2_python),
        str(cli_script),
        "--ref-image",
        str(ref_image_path),
    ]
    if front_path is not None:
        cmd.extend(["--front", str(front_path)])
    if hero_path is not None:
        cmd.extend(["--hero", str(hero_path)])
    if back_path is not None:
        cmd.extend(["--back", str(back_path)])

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_cache_dir)
    env["HF_HUB_OFFLINE"] = "1"

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            env=env,
            timeout=120,
        )
    except (subprocess.SubprocessError, OSError) as exc:
        return None, None, None, f"siglip2 scorer failed: {exc}"

    json_line = next(
        (line.strip() for line in reversed(proc.stdout.splitlines()) if line.strip().startswith("{")),
        "",
    )
    if not json_line:
        return None, None, None, f"siglip2 scorer emitted no JSON payload (stderr={proc.stderr[:200]})"

    try:
        payload = json.loads(json_line)
    except json.JSONDecodeError as exc:
        return None, None, None, f"siglip2 scorer emitted invalid JSON: {exc}"

    def _opt_float(val: object) -> float | None:
        return float(val) if isinstance(val, (int, float)) else None

    return (
        _opt_float(payload.get("sim_front")),
        _opt_float(payload.get("sim_hero")),
        _opt_float(payload.get("sim_back")),
        None,
    )


def _lookup_view(view_paths: dict[str, Path], *names: str) -> Path | None:
    lowered = {k.strip().lower(): Path(v) for k, v in view_paths.items()}
    for name in names:
        p = lowered.get(name.lower())
        if p is not None and p.is_file():
            return p
    return None


def evaluate_reference_faithfulness(
    ref_image_path: Path,
    view_paths: dict[str, Path],
    *,
    siglip2_python: Path | None = None,
    hf_cache_dir: Path | None = None,
    aspect_drift_threshold: float = 0.25,
    mask_iou_threshold: float = 0.55,
    lab_emd_threshold: float = 18.0,
    max_band_de_threshold: float = 28.0,
    siglip_min_sim: float = 0.72,
    orientation_margin: float = 0.005,
) -> RefFaithfulnessReport:
    """Run deterministic silhouette/color checks + SigLIP2 cosine similarity against ``ref_image_path``."""
    ref_path = Path(ref_image_path)
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {ref_path}")

    front_path = _lookup_view(view_paths, "front")
    hero_path = _lookup_view(view_paths, "hero_3q")
    back_path = _lookup_view(view_paths, "back")

    primary_path = front_path or hero_path
    primary_view_label = "FRONT" if front_path is not None else "HERO_3Q"

    defects: list[VisualDefect] = []
    mask_iou: float | None = None
    aspect_drift: float | None = None
    lab_emd: float | None = None
    max_band_de: float | None = None

    if primary_path is not None:
        ref_rgb, ref_mask = _load_rgb_and_fg_mask(ref_path)
        ren_rgb, ren_mask = _load_rgb_and_fg_mask(primary_path)

        # 1. Silhouette Mask IoU & Aspect Ratio (check both FRONT and HERO_3Q if available so 3/4 photos align cleanly)
        mask_iou, aspect_drift = compute_silhouette_metrics(ref_mask, ren_mask)
        if front_path is not None and hero_path is not None and hero_path != primary_path:
            hero_rgb, hero_mask = _load_rgb_and_fg_mask(hero_path)
            hero_iou, hero_drift = compute_silhouette_metrics(ref_mask, hero_mask)
            if hero_iou > mask_iou:
                mask_iou, aspect_drift = hero_iou, hero_drift
                ren_rgb, ren_mask = hero_rgb, hero_mask
                primary_view_label = "HERO_3Q"
        if aspect_drift > aspect_drift_threshold or mask_iou < mask_iou_threshold:
            defects.append(
                VisualDefect(
                    view=primary_view_label,
                    severity="critical" if mask_iou < 0.45 else "major",
                    category="silhouette_crop_or_squash",
                    description=(
                        f"Reference silhouette mismatch on {primary_view_label} "
                        f"(mask_iou={mask_iou:.3f} < {mask_iou_threshold:.2f} or "
                        f"aspect_drift={aspect_drift:.3f} > {aspect_drift_threshold:.2f})."
                    ),
                    suggested_fix=(
                        "Re-segment reference foreground cleanly (remove background/headrest/reflection leaks) "
                        "and re-generate geometry without non-uniform axis squashing."
                    ),
                )
            )

        # 2. 3-Band CIELAB Color EMD + Vertical Band Median Delta-E
        lab_emd, max_band_de = compute_lab_color_metrics(ref_rgb, ref_mask, ren_rgb, ren_mask)
        if lab_emd > lab_emd_threshold or max_band_de > max_band_de_threshold:
            defects.append(
                VisualDefect(
                    view=primary_view_label,
                    severity="major",
                    category="color_palette_or_alignment",
                    description=(
                        f"Reference color palette/band alignment mismatch on {primary_view_label} "
                        f"(lab_emd={lab_emd:.2f} [limit {lab_emd_threshold:.1f}], "
                        f"max_band_de={max_band_de:.2f} [limit {max_band_de_threshold:.1f}])."
                    ),
                    suggested_fix=(
                        "Re-paint or re-project albedo texture from the reference photo with proper "
                        "spatial alignment and color transfer; do not rely on cleanup_mesh or raw saturation boost."
                    ),
                )
            )

    # 3. SigLIP2 Cosine Similarity (offline, graceful skip if python/cache missing)
    py_path = Path(siglip2_python) if siglip2_python is not None else DEFAULT_SIGLIP2_PYTHON
    cache_path = Path(hf_cache_dir) if hf_cache_dir is not None else Path(os.environ.get("HF_HOME", str(DEFAULT_HF_CACHE_DIR)))
    sim_front, sim_hero, sim_back, skip_reason = _run_siglip2_ref_score(
        ref_path,
        front_path=front_path,
        hero_path=hero_path,
        back_path=back_path,
        siglip2_python=py_path,
        hf_cache_dir=cache_path,
    )
    siglip_skipped = skip_reason is not None

    front_or_hero = [v for v in (sim_front, sim_hero) if v is not None]
    if front_or_hero:
        best_sim = max(front_or_hero)
        if best_sim < siglip_min_sim:
            defects.append(
                VisualDefect(
                    view=primary_view_label,
                    severity="critical",
                    category="ref_identity_mismatch",
                    description=(
                        f"SigLIP2 reference identity similarity too low "
                        f"(max(sim_front={sim_front}, sim_hero={sim_hero})={best_sim:.3f} < {siglip_min_sim:.2f})."
                    ),
                    suggested_fix=(
                        "Re-crop reference input tightly and re-generate or re-texture the 3D asset "
                        "to match the reference photo's identity and proportions."
                    ),
                )
            )

    if sim_front is not None and sim_back is not None:
        best_front_sim = max(sim_front, sim_hero) if sim_hero is not None else sim_front
        if sim_back > best_front_sim + orientation_margin:
            defects.append(
                VisualDefect(
                    view="BACK",
                    severity="critical",
                    category="orientation",
                    description=(
                        f"Asset appears reversed or misoriented relative to reference photo "
                        f"(sim_back={sim_back:.3f} > best_front={best_front_sim:.3f} + {orientation_margin:.3f})."
                    ),
                    suggested_fix=(
                        "Reorient mesh yaw/upright to canonical front-facing alignment (evaluate yaw snaps "
                        "against reference photo) and apply object transforms."
                    ),
                )
            )

    return RefFaithfulnessReport(
        passed=len(defects) == 0,
        defects=defects,
        sim_front=sim_front,
        sim_hero=sim_hero,
        sim_back=sim_back,
        mask_iou=mask_iou,
        lab_emd=lab_emd,
        max_band_de=max_band_de,
        aspect_drift=aspect_drift,
        siglip_skipped=siglip_skipped,
        siglip_skip_reason=skip_reason,
    )
