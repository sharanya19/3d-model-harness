"""Deterministic pixel-exact visual QA checks (~10 ms, CPU-only, zero VRAM).

Handles pixel-level defects that neural vision backbones systematically miss or blur:
1. ``missing_material``: Blender unmapped pink/magenta shader pixels.
2. ``glare_blowout``: Harsh clipped pure-white specular blowout regions.
3. ``uv_border_flash``: Pure-white emission / UV-seam border flashes adjacent to darker pixels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from harness.schemas import VisualCritique, VisualDefect

_PENALTY_BY_SEVERITY = {
    "critical": 35,
    "major": 20,
    "minor": 8,
}


_SKIP_VIEW_KEYS = frozenset({"wireframe", "uv", "uv_layout"})


def _foreground_mask(
    rgb: np.ndarray,
    *,
    alpha: np.ndarray | None = None,
    is_contact_sheet: bool = True,
) -> np.ndarray:
    """Estimate foreground pixels by excluding alpha-transparent or studio background."""
    if alpha is not None and float((alpha < 128).mean()) > 0.02:
        return alpha >= 128

    h, w, _ = rgb.shape
    if h < 40 or w < 40:
        return np.ones((h, w), dtype=bool)
    top_y = 30 if is_contact_sheet else 4
    corners = np.stack(
        [
            rgb[top_y, 4],
            rgb[top_y, w - 5],
            rgb[h - 5, 4],
            rgb[h - 5, w - 5],
        ],
        axis=0,
    ).astype(np.float32)
    bg = np.median(corners, axis=0)
    dist = np.abs(rgb.astype(np.float32) - bg[None, None, :]).max(axis=-1)
    return dist > 14.0


def _load_rgb_and_alpha(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Load an image as uint8 RGB array plus optional uint8 alpha channel."""
    with Image.open(path) as raw:
        has_alpha = raw.mode in ("RGBA", "LA") or (
            raw.mode == "P" and "transparency" in raw.info
        )
        if has_alpha:
            rgba = np.asarray(raw.convert("RGBA"), dtype=np.uint8)
            return rgba[:, :, :3], rgba[:, :, 3]
        rgb = np.asarray(raw.convert("RGB"), dtype=np.uint8)
        return rgb, None


_COLOR_KEYWORDS = (
    "red", "maroon", "blue", "green", "yellow", "gold", "orange", "purple",
    "pink", "brown", "wood", "wooden", "plaid", "painted", "textured", "skin",
    "kurta", "blazer", "jacket", "shirt", "uniform", "dress", "camouflage",
)


def _audit_image_pixels(
    rgb: np.ndarray,
    *,
    alpha: np.ndarray | None = None,
    view_name: str = "GENERAL",
    is_contact_sheet: bool = True,
    prompt: str = "",
    check_monochrome: bool = True,
    magenta_ratio_threshold: float = 0.015,
    glare_ratio_threshold: float = 0.065,
    uv_flash_edge_threshold: float = 0.012,
    monochrome_sat_threshold: float = 0.055,
) -> tuple[list[tuple[str, VisualDefect]], np.ndarray | None]:
    """Run pixel checks on an RGB array.

    Returns ``(tagged_defects, fg_rgb_pixels)`` where each defect is paired with a
    stable kind tag (``magenta``, ``glare``, ``uv_bleed``, ``monochrome_clay``)
    and ``fg_rgb_pixels`` is an ``(N, 3)`` uint8 array of foreground pixels (or
    ``None`` if insufficient foreground).
    """
    h, w, _ = rgb.shape
    if h < 32 or w < 32:
        return [], None

    if is_contact_sheet:
        # Strip top 28px label banner region on contact sheets (or top 4% on single images)
        top_trim = min(28, max(2, h // 25))
    else:
        top_trim = 0

    body = rgb[top_trim:, :, :]
    fg_full = _foreground_mask(rgb, alpha=alpha, is_contact_sheet=is_contact_sheet)
    fg = fg_full[top_trim:, :]
    fg_count = int(fg.sum())
    if fg_count < 64:
        return [], None

    r = body[:, :, 0].astype(np.int16)
    g = body[:, :, 1].astype(np.int16)
    b = body[:, :, 2].astype(np.int16)
    tagged: list[tuple[str, VisualDefect]] = []

    # 1. Missing material (Blender unmapped magenta: high R, low G, high B)
    magenta_mask = fg & (r >= 210) & (g <= 75) & (b >= 175)
    magenta_ratio = float(magenta_mask.sum()) / fg_count
    if magenta_ratio >= magenta_ratio_threshold:
        tagged.append(
            (
                "magenta",
                VisualDefect(
                    view=view_name,
                    severity="critical",
                    category="texture",
                    description=(
                        f"Deterministic pixel audit detected missing/unmapped magenta material "
                        f"({magenta_ratio:.1%} of foreground pixels)."
                    ),
                    suggested_fix="Assign valid Principled BSDF image textures or bake procedural materials before export.",
                ),
            )
        )

    # 2. Glare blowout (clipped pure-white specular regions)
    white_mask = fg & (r >= 248) & (g >= 248) & (b >= 248)
    white_ratio = float(white_mask.sum()) / fg_count
    # Require that the asset isn't uniformly pure white (mean luminance of non-white fg < 215)
    non_white_fg = fg & (~white_mask)
    if white_ratio >= glare_ratio_threshold and int(non_white_fg.sum()) > 64:
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        mean_non_white_lum = float(lum[non_white_fg].mean())
        if mean_non_white_lum < 215.0:
            tagged.append(
                (
                    "glare",
                    VisualDefect(
                        view=view_name,
                        severity="major",
                        category="texture",
                        description=(
                            f"Deterministic pixel audit detected clipped white specular glare blowout "
                            f"({white_ratio:.1%} of foreground pixels saturated >= 248)."
                        ),
                        suggested_fix="Increase material roughness, delight baked albedo highlights, or reduce key light intensity.",
                    ),
                )
            )

    # 3. UV border flash (sharp pure-white seams bordering darker foreground pixels)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    pure_white = fg & (lum >= 250.0)
    if int(pure_white.sum()) >= 16:
        # Check horizontal & vertical luminance jumps > 140 against darker foreground neighbors
        dx = np.abs(lum[:, 1:] - lum[:, :-1])
        dy = np.abs(lum[1:, :] - lum[:-1, :])
        flash_x = (pure_white[:, 1:] | pure_white[:, :-1]) & fg[:, 1:] & fg[:, :-1] & (dx >= 140.0)
        flash_y = (pure_white[1:, :] | pure_white[:-1, :]) & fg[1:, :] & fg[:-1, :] & (dy >= 140.0)
        flash_edges = int(flash_x.sum()) + int(flash_y.sum())
        # Normalize by approximate foreground perimeter/area scale
        flash_ratio = float(flash_edges) / max(fg_count, 1)
        if flash_ratio >= uv_flash_edge_threshold and white_ratio < 0.25:
            tagged.append(
                (
                    "uv_bleed",
                    VisualDefect(
                        view=view_name,
                        severity="major",
                        category="uv_bleed",
                        description=(
                            f"Deterministic pixel audit detected bright white UV border bleed/flash seams "
                            f"(sharp white-to-dark edge ratio {flash_ratio:.2%})."
                        ),
                        suggested_fix="Dilate UV texture margins (margin >= 16 px) and fix island border padding before baking.",
                    ),
                )
            )

    fg_pixels = body[fg]

    # 4. Unpainted monochrome clay check when prompt explicitly requests colored materials
    if check_monochrome:
        mono_defect = _check_monochrome_clay(
            fg_pixels,
            prompt=prompt,
            view_name=view_name,
            existing_has_texture=any(d.category == "texture" for _, d in tagged),
            monochrome_sat_threshold=monochrome_sat_threshold,
        )
        if mono_defect is not None:
            tagged.append(("monochrome_clay", mono_defect))

    return tagged, fg_pixels


def _check_monochrome_clay(
    fg_pixels: np.ndarray,
    *,
    prompt: str,
    view_name: str = "GENERAL",
    existing_has_texture: bool = False,
    monochrome_sat_threshold: float = 0.055,
) -> VisualDefect | None:
    """Detect unpainted monochrome clay when prompt explicitly requests colored materials."""
    if existing_has_texture or fg_pixels.size == 0:
        return None
    prompt_low = prompt.lower()
    if not any(kw in prompt_low for kw in _COLOR_KEYWORDS):
        return None
    rgb_f = fg_pixels.astype(np.float32) / 255.0
    cmax = rgb_f.max(axis=-1)
    cmin = rgb_f.min(axis=-1)
    sat = np.where(cmax > 1e-4, (cmax - cmin) / np.maximum(cmax, 1e-4), 0.0)
    mean_sat = float(sat.mean())
    p95_sat = float(np.quantile(sat, 0.95))
    if mean_sat < monochrome_sat_threshold and p95_sat < 0.14:
        return VisualDefect(
            view=view_name,
            severity="major",
            category="texture",
            description=(
                f"Deterministic pixel audit detected unpainted monochrome clay surface "
                f"(mean saturation={mean_sat:.3f}, p95={p95_sat:.3f}) despite color hints in prompt."
            ),
            suggested_fix=(
                "Do NOT run cleanup_mesh (geometry is unaffected). Apply painted albedo texture "
                "(Hunyuan3D-Paint / projection / build_pbr_material) to restore requested colors."
            ),
        )
    return None


def run_deterministic_pixel_audit(
    image_path: Path,
    *,
    prompt: str = "",
    magenta_ratio_threshold: float = 0.015,
    glare_ratio_threshold: float = 0.065,
    uv_flash_edge_threshold: float = 0.012,
    monochrome_sat_threshold: float = 0.055,
) -> list[VisualDefect]:
    """Run deterministic Pillow/NumPy pixel checks on a contact sheet or single render.

    Returns a list of ``VisualDefect`` objects (empty when clean).
    """
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found for pixel audit: {path}")

    rgb, alpha = _load_rgb_and_alpha(path)
    tagged, _ = _audit_image_pixels(
        rgb,
        alpha=alpha,
        view_name="GENERAL",
        is_contact_sheet=True,
        prompt=prompt,
        check_monochrome=True,
        magenta_ratio_threshold=magenta_ratio_threshold,
        glare_ratio_threshold=glare_ratio_threshold,
        uv_flash_edge_threshold=uv_flash_edge_threshold,
        monochrome_sat_threshold=monochrome_sat_threshold,
    )
    return [defect for _, defect in tagged]


def run_deterministic_pixel_audit_views(
    view_paths: dict[str, Path],
    *,
    prompt: str = "",
    magenta_ratio_threshold: float = 0.015,
    glare_ratio_threshold: float = 0.065,
    uv_flash_edge_threshold: float = 0.012,
    monochrome_sat_threshold: float = 0.055,
) -> list[VisualDefect]:
    """Run deterministic pixel checks per raw shaded view tile.

    Skips non-shaded diagnostic tiles (``wireframe``, ``uv``, ``uv_layout``) so
    contact-sheet badges and wireframe tiles never contaminate foreground masks.
    """
    seen_kinds: dict[str, VisualDefect] = {}
    fg_chunks: list[np.ndarray] = []

    for raw_key, img_path in view_paths.items():
        norm_key = raw_key.strip().lower()
        if norm_key in _SKIP_VIEW_KEYS:
            continue
        path = Path(img_path)
        if not path.is_file():
            continue

        view_label = raw_key.strip().upper() or "GENERAL"
        rgb, alpha = _load_rgb_and_alpha(path)
        tagged, fg_pixels = _audit_image_pixels(
            rgb,
            alpha=alpha,
            view_name=view_label,
            is_contact_sheet=False,
            prompt=prompt,
            check_monochrome=False,
            magenta_ratio_threshold=magenta_ratio_threshold,
            glare_ratio_threshold=glare_ratio_threshold,
            uv_flash_edge_threshold=uv_flash_edge_threshold,
            monochrome_sat_threshold=monochrome_sat_threshold,
        )
        for kind, defect in tagged:
            if kind not in seen_kinds:
                seen_kinds[kind] = defect
        if fg_pixels is not None and fg_pixels.size > 0:
            fg_chunks.append(fg_pixels)

    if fg_chunks:
        all_fg = np.concatenate(fg_chunks, axis=0)
        mono_defect = _check_monochrome_clay(
            all_fg,
            prompt=prompt,
            view_name="GENERAL",
            existing_has_texture=any(d.category == "texture" for d in seen_kinds.values()),
            monochrome_sat_threshold=monochrome_sat_threshold,
        )
        if mono_defect is not None:
            seen_kinds["monochrome_clay"] = mono_defect

    return list(seen_kinds.values())


def merge_pixel_defects(
    critique: VisualCritique,
    pixel_defects: list[VisualDefect],
) -> VisualCritique:
    """Merge deterministic pixel-exact defects into a VisualCritique without duplicates."""
    if not pixel_defects:
        return critique

    existing_cats = {d.category for d in critique.defects}
    merged = list(critique.defects)
    added: list[VisualDefect] = []
    for d in pixel_defects:
        if d.category not in existing_cats:
            merged.append(d)
            added.append(d)
            existing_cats.add(d.category)

    if not added:
        return critique

    penalty = sum(_PENALTY_BY_SEVERITY.get(d.severity, 15) for d in added)
    new_score = max(0, min(100, critique.overall_score - penalty))
    has_blocking = any(d.severity in ("critical", "major") for d in added)
    new_passed = False if has_blocking else critique.passed
    extra_summary = " ".join(d.description for d in added)
    new_summary = f"{critique.summary} [PixelAudit] {extra_summary}".strip()
    return VisualCritique(
        schema_version=critique.schema_version,
        summary=new_summary,
        defects=merged,
        overall_score=new_score,
        passed=new_passed,
    )
