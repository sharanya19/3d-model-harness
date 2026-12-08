"""Visual QA contact-sheet builder and multimodal VLM critique client."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont, ImageOps

from harness.llm.client import LocalLlmClient
from harness.llm.pixel_audit import (
    merge_pixel_defects,
    run_deterministic_pixel_audit,
    run_deterministic_pixel_audit_views,
)
from harness.llm.ref_faithfulness import evaluate_reference_faithfulness
from harness.schemas import AssetSpec, QaReport, VisualCritique, VisualDefect

MAX_CONTACT_SHEET_WIDTH = 1344
MAX_CONTACT_SHEET_HEIGHT = 896

_CANONICAL_VIEW_ORDER: tuple[str, ...] = (
    "hero_3q",
    "front",
    "back",
    "left",
    "right",
    "top",
    "macro_detail",
    "pose_yaw_pos",
    "pose_yaw_neg",
    "wireframe",
    "uv_layout",
    "uv",
)

_LABEL_ALIASES: dict[str, str] = {
    "uv_layout": "UV",
}

_SYSTEM_PROMPT = """\
You are a senior production 3D technical artist performing visual QA on a game/engine-ready 3D asset.
Inspect the labeled multi-view contact sheet (and optional 2D UV layout) against the asset specification and geometric QA metrics.

Check specifically for:
1. Silhouette accuracy & prompt faithfulness across orthographic, 3/4, macro, and posed views.
2. Proportions & scale alignment against the target dimensions and parts list.
3. Missing, detached, or floating parts, and accessory/clipping defects (interpenetration, Z-fighting, collar/garment or facial/lid/tongue poke-through).
4. Surface artifacts & seam splits: pinching, holes, non-manifold tearing, harsh faceting, exposed shading rings, or normal discontinuities at part joins.
5. Texture/material defects: baked-in directional shadows, harsh specular glare, and UV border bleed/flashes (bright white edge flashes, sclera/eyelid bleed, or material projection bleed across adjacent islands).
6. Wireframe edge flow & topology cleanliness (if a WIREFRAME tile is present).
7. UV distortion, stretching, clipping, or wasted UV space (if UV tile or UV layout image is present).

Return strict JSON matching the VisualCritique schema.
For each defect in `defects`, set `view` to the exact corner label from the contact sheet (e.g. FRONT, BACK, LEFT, RIGHT, TOP, HERO_3Q, MACRO_DETAIL, POSE_YAW_POS, POSE_YAW_NEG, WIREFRAME, UV) or GENERAL.\
"""


def _format_view_label(view_name: str) -> str:
    """Return a high-contrast uppercase label for a view key."""
    normalized = view_name.strip().lower()
    if normalized in _LABEL_ALIASES:
        return _LABEL_ALIASES[normalized]
    return view_name.strip().upper() or "VIEW"


def _order_views(view_paths: dict[str, Path]) -> list[tuple[str, Path]]:
    """Order views canonically while preserving insertion order for custom keys."""
    rank_map = {name: idx for idx, name in enumerate(_CANONICAL_VIEW_ORDER)}
    indexed = list(enumerate(view_paths.items()))
    indexed.sort(key=lambda item: (rank_map.get(item[1][0].strip().lower(), len(rank_map)), item[0]))
    return [(key, Path(val)) for _, (key, val) in indexed]


def _load_font(font_size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a legible Pillow font without assuming system font paths exist."""
    try:
        return ImageFont.load_default(size=font_size)
    except TypeError:
        return ImageFont.load_default()


def _flatten_to_rgb(img: Image.Image, bg_color: tuple[int, int, int]) -> Image.Image:
    """Convert any Pillow image mode safely to RGB, compositing alpha onto bg_color."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        canvas = Image.new("RGB", rgba.size, bg_color)
        canvas.paste(rgba, mask=rgba.getchannel("A"))
        return canvas
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def stitch_contact_sheet(
    view_paths: dict[str, Path],
    out_path: Path,
    tile_size: int = 448,
    max_cols: int = 3,
) -> Path:
    """Arrange rendered views into a labeled contact sheet PNG kept <= 1344x896."""
    if not view_paths:
        raise ValueError("view_paths must not be empty")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if max_cols <= 0:
        raise ValueError("max_cols must be positive")

    ordered = _order_views(view_paths)
    for _, path in ordered:
        if not path.is_file():
            raise FileNotFoundError(f"View image not found: {path}")

    count = len(ordered)
    if count == 1:
        cols = 1
    elif count == 4 and max_cols >= 2:
        cols = 2
    else:
        cols = min(max_cols, count)
    rows = math.ceil(count / cols)

    effective_tile = max(
        1,
        min(
            tile_size,
            MAX_CONTACT_SHEET_WIDTH // cols,
            MAX_CONTACT_SHEET_HEIGHT // rows,
        ),
    )

    sheet_w = cols * effective_tile
    sheet_h = rows * effective_tile
    tile_bg = (36, 38, 42)
    border_color = (68, 72, 80)

    sheet = Image.new("RGB", (sheet_w, sheet_h), (28, 30, 34))
    draw = ImageDraw.Draw(sheet)
    font_size = max(12, min(22, effective_tile // 22))
    font = _load_font(font_size)

    for idx, (view_name, img_path) in enumerate(ordered):
        col = idx % cols
        row = idx // cols
        x0 = col * effective_tile
        y0 = row * effective_tile

        with Image.open(img_path) as raw_img:
            rgb_img = _flatten_to_rgb(raw_img, tile_bg)
            fitted = ImageOps.contain(
                rgb_img,
                (effective_tile, effective_tile),
                method=Image.Resampling.LANCZOS,
            )

        draw.rectangle(
            [x0, y0, x0 + effective_tile - 1, y0 + effective_tile - 1],
            fill=tile_bg,
            outline=border_color,
            width=1,
        )

        paste_x = x0 + (effective_tile - fitted.width) // 2
        paste_y = y0 + (effective_tile - fitted.height) // 2
        sheet.paste(fitted, (paste_x, paste_y))

        # Re-draw crisp tile border on top of pasted pixels at edges
        draw.rectangle(
            [x0, y0, x0 + effective_tile - 1, y0 + effective_tile - 1],
            outline=border_color,
            width=1,
        )

        label = _format_view_label(view_name)
        bbox = draw.textbbox((0, 0), label, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        pad_x = max(5, font_size // 3)
        pad_y = max(3, font_size // 4)
        badge_x0 = x0 + 6
        badge_y0 = y0 + 6
        badge_x1 = min(x0 + effective_tile - 2, badge_x0 + text_w + 2 * pad_x)
        badge_y1 = min(y0 + effective_tile - 2, badge_y0 + text_h + 2 * pad_y)

        draw.rectangle(
            [badge_x0, badge_y0, badge_x1, badge_y1],
            fill=(10, 12, 16),
            outline=(230, 234, 240),
            width=1,
        )
        draw.text(
            (badge_x0 + pad_x - bbox[0], badge_y0 + pad_y - bbox[1]),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, format="PNG", optimize=True)
    return out


def encode_image_data_url(image_path: Path, max_dim: int = 1280) -> str:
    """Resize an image if max(width, height) > max_dim and encode as PNG data URL."""
    if max_dim <= 0:
        raise ValueError("max_dim must be positive")
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    with Image.open(path) as raw_img:
        if raw_img.mode not in ("RGB", "RGBA"):
            img = raw_img.convert("RGBA" if "transparency" in raw_img.info else "RGB")
        else:
            img = raw_img.copy()

        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _format_qa_summary(qa_report: QaReport) -> str:
    """Render a compact geometric QA summary string for the VLM prompt."""
    topo = getattr(qa_report, "topology", None)
    uvs = getattr(qa_report, "uvs", None)
    xform = getattr(qa_report, "transform_and_scale", None)
    normals = getattr(qa_report, "normals", None)

    tris = getattr(topo, "triangle_count", "?")
    quads = getattr(topo, "quad_count", "?")
    ngons = getattr(topo, "ngon_count", "?")
    non_manifold = getattr(topo, "non_manifold_edge_count", "?")
    uv_cov = getattr(uvs, "uv_coverage_ratio", None)
    uv_cov_str = f"{uv_cov:.2%}" if isinstance(uv_cov, (int, float)) else "?"
    uv_overlap = getattr(uvs, "has_uv_overlap", "?")
    flipped = getattr(normals, "flipped_or_inconsistent_faces", "?")
    dims = getattr(xform, "dimensions_meters", None)
    dims_str = (
        " x ".join(f"{float(v):.2f}" for v in dims) + " m"
        if isinstance(dims, (list, tuple)) and dims
        else "unknown"
    )

    violations = list(getattr(qa_report, "violations", []) or [])
    warn_str = "; ".join(violations[:6]) if violations else "none"
    if len(violations) > 6:
        warn_str += f" (+{len(violations) - 6} more)"

    return (
        f"GeoQA passed={qa_report.passed}, score={qa_report.score:.1f}/100, "
        f"objects={qa_report.object_count}, tris={tris}, quads={quads}, ngons={ngons}, "
        f"non_manifold_edges={non_manifold}, flipped_normals={flipped}, "
        f"uv_coverage={uv_cov_str}, uv_overlap={uv_overlap}, "
        f"measured_dims={dims_str}, warnings=[{warn_str}]"
    )


def _build_critique_prompt(
    spec: AssetSpec,
    qa_report: QaReport,
    has_uv_image: bool,
) -> str:
    """Build a concise production-3D multimodal critique prompt."""
    dims_m = getattr(spec, "dimensions_m", []) or []
    dims_str = (
        " x ".join(f"{float(d):.2f}" for d in dims_m) + " m"
        if dims_m
        else "unspecified"
    )
    parts_str = ", ".join(spec.parts) if spec.parts else "unspecified"
    hints_str = ", ".join(spec.material_hints) if spec.material_hints else "none"
    uv_note = (
        "Image 2 is the 2D UV layout PNG."
        if has_uv_image
        else "Inspect UV quality if a UV tile appears in the contact sheet."
    )

    return (
        f"Asset: {spec.name} ({spec.asset_type}, route={spec.pipeline_route}, engine={spec.target_engine})\n"
        f"Prompt: {spec.prompt}\n"
        f"Target dimensions: {dims_str} | Poly budget: {spec.poly_budget_tris} tris | "
        f"Watertight required: {spec.require_watertight}\n"
        f"Expected parts: {parts_str}\n"
        f"Style / material hints: {hints_str}\n"
        f"{_format_qa_summary(qa_report)}\n\n"
        f"Image 1 is the labeled multi-view contact sheet. {uv_note}\n"
        "Evaluate silhouette accuracy, proportions, missing parts, surface pinching/holes, "
        "seam splits, accessory/clipping defects, UV border bleed/flashes, baked-shadow albedo artifacts, "
        "wireframe edge flow, and UV distortion. Respond strictly with VisualCritique JSON."
    )


class VlmReviewer:
    """Runs multimodal visual QA critiques via a local VLM server."""

    def __init__(self, max_sheet_dim: int = MAX_CONTACT_SHEET_WIDTH, max_uv_dim: int = 1024) -> None:
        self.max_sheet_dim = max_sheet_dim
        self.max_uv_dim = max_uv_dim

    async def critique_renders(
        self,
        llm_client: LocalLlmClient,
        spec: AssetSpec,
        sheet_path: Path,
        qa_report: QaReport,
        uv_layout_path: Path | None = None,
    ) -> VisualCritique:
        """Send contact sheet (+ optional UV layout) to the VLM and parse VisualCritique."""
        sheet_url = encode_image_data_url(Path(sheet_path), max_dim=self.max_sheet_dim)
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": _build_critique_prompt(
                    spec=spec,
                    qa_report=qa_report,
                    has_uv_image=uv_layout_path is not None,
                ),
            },
            {
                "type": "image_url",
                "image_url": {"url": sheet_url},
            },
        ]

        if uv_layout_path is not None:
            uv_url = encode_image_data_url(Path(uv_layout_path), max_dim=self.max_uv_dim)
            user_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": uv_url},
                }
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        critique = await llm_client.chat_json(
            messages=messages,
            response_model=VisualCritique,
            max_tokens=1536,
            temperature=0.1,
        )
        pixel_defects = run_deterministic_pixel_audit(Path(sheet_path), prompt=spec.prompt)
        return merge_pixel_defects(critique, pixel_defects)

    async def critique_renders_d1_omni(
        self,
        spec: AssetSpec,
        sheet_path: Path,
        *,
        d1_omni_python: Path,
        weights_dir: Path,
        threshold: float = 0.50,
        tau_low: float = 0.35,
        tau_high: float = 0.72,
        max_disagreement: float = 0.20,
        view_paths: dict[str, Path] | None = None,
        ref_image_path: Path | None = None,
    ) -> tuple[VisualCritique, str]:
        """Run Jev-style 1-image d1-omni-600M v2 + per-tile pixel audit + reference faithfulness.

        Returns ``(VisualCritique, decision)`` where ``decision`` is one of
        ``"pass"``, ``"fail"``, or ``"abstain"``. Enforces the strict pass gate:
        ``passed = (decision == "pass") and (not pixel_defects) and (not ref_defects)``.
        """
        cli_script = (
            Path(__file__).resolve().parents[3]
            / "scripts"
            / "siglip2_decision"
            / "d1_omni_infer_cli.py"
        )
        if not cli_script.is_file():
            raise FileNotFoundError(f"d1-omni CLI script not found: {cli_script}")

        cmd = [
            str(d1_omni_python),
            str(cli_script),
            "--image",
            str(Path(sheet_path)),
            "--prompt",
            spec.prompt,
            "--weights-dir",
            str(weights_dir),
            "--threshold",
            str(threshold),
            "--tau-low",
            str(tau_low),
            "--tau-high",
            str(tau_high),
            "--max-disagreement",
            str(max_disagreement),
        ]
        proc = await asyncio.to_thread(
            subprocess.run,
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"d1-omni CLI failed (exit={proc.returncode}).\n"
                f"STDERR:\n{proc.stderr[-2000:]}\n"
                f"STDOUT:\n{proc.stdout[-500:]}"
            )
        json_line = next(
            (line.strip() for line in reversed(proc.stdout.splitlines()) if line.strip().startswith("{")),
            "",
        )
        if not json_line:
            raise RuntimeError(f"d1-omni CLI emitted no JSON payload. stderr={proc.stderr[:400]}")
        payload = json.loads(json_line)
        probs: dict[str, float] = payload["probs"]
        disagreement: dict[str, float] = payload.get("disagreement", {})
        flags: dict[str, bool] = payload["flags"]
        decision: str = str(payload.get("decision", "fail" if any(flags.values()) else "pass"))
        worst_view: str = str(payload.get("worst_view", "HERO_3Q"))
        surf_kind: str = str(payload.get("surface_defect_kind", "melted_clay_blobbing"))

        valid_views = {"HERO_3Q", "FRONT", "BACK", "LEFT", "RIGHT", "TOP", "MACRO_DETAIL", "WIREFRAME", "GENERAL"}
        loc_view = worst_view if worst_view in valid_views else "HERO_3Q"

        is_generic_img23d_prompt = (
            ref_image_path is not None
            and spec.prompt.strip().lower() in {"", "3d asset reconstructed from reference image"}
        )
        if is_generic_img23d_prompt and flags.get("prompt_match"):
            # When the user left PROMPT blank on Img23D, defer subject match to RefFaithfulness
            # instead of penalizing ArtDirector on the generic placeholder string.
            flags = dict(flags)
            flags["prompt_match"] = False
            probs = dict(probs)
            probs["prompt_match"] = 0.0
            disagreement = dict(disagreement)
            disagreement["prompt_match"] = 0.0
            if not any(flags.values()) and max(probs.values(), default=0.0) < tau_low and max(disagreement.values(), default=0.0) < max_disagreement:
                decision = "pass"

        defects: list[VisualDefect] = []
        if flags.get("prompt_match"):
            defects.append(
                VisualDefect(
                    view=loc_view,
                    severity="critical",
                    category="silhouette",
                    description=(
                        f"Asset silhouette does not match requested prompt '{spec.prompt}' "
                        f"(p={probs['prompt_match']:.2f}, delta={disagreement.get('prompt_match', 0.0):.2f})."
                    ),
                    suggested_fix="Re-generate geometry aligned with the requested subject and silhouette.",
                )
            )
        if flags.get("orientation"):
            defects.append(
                VisualDefect(
                    view="FRONT" if loc_view == "GENERAL" else loc_view,
                    severity="critical",
                    category="silhouette",
                    description=(
                        f"Asset is rotated 90 degrees sideways or upside-down instead of upright "
                        f"(p={probs['orientation']:.2f}, delta={disagreement.get('orientation', 0.0):.2f})."
                    ),
                    suggested_fix="Rotate mesh upright onto canonical Z-up orientation and apply object transforms.",
                )
            )
        if flags.get("completeness_proportions"):
            defects.append(
                VisualDefect(
                    view=loc_view,
                    severity="major",
                    category="missing_part",
                    description=(
                        f"Asset shows truncated/missing limbs or severely squashed proportions "
                        f"(p={probs['completeness_proportions']:.2f}, delta={disagreement.get('completeness_proportions', 0.0):.2f})."
                    ),
                    suggested_fix="Restore missing geometry or normalize non-uniform axis scaling.",
                )
            )
        if flags.get("surface_material"):
            if surf_kind == "unpainted_monochrome_clay":
                defects.append(
                    VisualDefect(
                        view=loc_view,
                        severity="major",
                        category="texture",
                        description=(
                            f"Asset is unpainted monochrome clay lacking requested colors/textures "
                            f"(p={probs['surface_material']:.2f}, kind={surf_kind})."
                        ),
                        suggested_fix=(
                            "Do NOT run cleanup_mesh. Apply painted albedo texture "
                            "(Hunyuan3D-Paint / projection / build_pbr_material) instead."
                        ),
                    )
                )
            elif surf_kind == "glare_or_texture_bleed":
                defects.append(
                    VisualDefect(
                        view=loc_view,
                        severity="major",
                        category="texture",
                        description=(
                            f"Surface shows harsh specular glare blowout or texture/UV bleed "
                            f"(p={probs['surface_material']:.2f}, kind={surf_kind})."
                        ),
                        suggested_fix="Delight albedo, increase material roughness, and dilate UV island margins.",
                    )
                )
            elif surf_kind == "seam_tear_or_hole":
                defects.append(
                    VisualDefect(
                        view=loc_view,
                        severity="major",
                        category="seam_split",
                        description=(
                            f"Surface shows visible seam tear or open mesh hole "
                            f"(p={probs['surface_material']:.2f}, kind={surf_kind})."
                        ),
                        suggested_fix="Weld open seam vertices, fill holes, and recalculate outward normals.",
                    )
                )
            else:
                defects.append(
                    VisualDefect(
                        view=loc_view,
                        severity="major",
                        category="surface_artifact",
                        description=(
                            f"Surface shows melted clay blobbing or crushed low-detail geometry "
                            f"(p={probs['surface_material']:.2f}, kind={surf_kind})."
                        ),
                        suggested_fix="Re-generate at higher octree resolution or refine high-frequency surface detail.",
                    )
                )

        max_p = max(probs.values()) if probs else 0.0
        mean_p = (sum(probs.values()) / len(probs)) if probs else 0.0
        blended_p = 0.5 * max_p + 0.5 * mean_p
        max_dis = max(disagreement.values()) if disagreement else 0.0
        score = int(max(0, min(100, round(100.0 * (1.0 - 0.85 * blended_p)))))
        if decision == "pass" and not defects:
            score = max(score, 85)
        elif decision == "abstain":
            score = min(score, 78 if not defects else 69)

        summary = (
            f"Jev Multi-Persona Adversarial Review ({payload.get('infer_ms', 0.0):.0f} ms, "
            f"decision={decision}, worst_view={loc_view}, surf_kind={surf_kind}, max_delta={max_dis:.2f}) | "
            f"[ArtDirector:prompt_mismatch={probs.get('prompt_match', 0.0):.2f}] "
            f"[PoseLead:orientation={probs.get('orientation', 0.0):.2f}] "
            f"[Modeler:completeness={probs.get('completeness_proportions', 0.0):.2f}] "
            f"[LookDev:surface={probs.get('surface_material', 0.0):.2f}]."
        )

        # Per-tile deterministic pixel audit when raw view tiles are provided
        if view_paths:
            pixel_defects = run_deterministic_pixel_audit_views(view_paths, prompt=spec.prompt)
        else:
            pixel_defects = run_deterministic_pixel_audit(Path(sheet_path), prompt=spec.prompt)

        # Deterministic + SigLIP2 reference faithfulness when ref_image_path & view_paths are provided
        ref_defects: list[VisualDefect] = []
        ref_summary_suffix = ""
        if ref_image_path is not None and view_paths:
            ref_report = await asyncio.to_thread(
                evaluate_reference_faithfulness,
                Path(ref_image_path),
                view_paths,
                siglip2_python=d1_omni_python,
            )
            ref_defects = list(ref_report.defects)
            ref_summary_suffix = (
                f" [RefFaithfulness: passed={ref_report.passed}, "
                f"mask_iou={ref_report.mask_iou}, lab_emd={ref_report.lab_emd}, "
                f"max_band_de={ref_report.max_band_de}, "
                f"sim_front={ref_report.sim_front}, sim_hero={ref_report.sim_hero}, "
                f"sim_back={ref_report.sim_back}]"
            )

        base_critique = VisualCritique(
            schema_version="1.0",
            summary=summary + ref_summary_suffix,
            defects=defects,
            overall_score=score,
            passed=(decision == "pass"),
        )
        merged = merge_pixel_defects(base_critique, pixel_defects)

        if ref_defects:
            penalty_by_sev = {"critical": 35, "major": 20, "minor": 8}
            existing_cats = {d.category for d in merged.defects}
            merged_defects = list(merged.defects)
            added_ref: list[VisualDefect] = []
            for d in ref_defects:
                if d.category not in existing_cats:
                    merged_defects.append(d)
                    added_ref.append(d)
                    existing_cats.add(d.category)
            ref_penalty = sum(penalty_by_sev.get(d.severity, 15) for d in added_ref)
            new_score = max(0, min(100, merged.overall_score - ref_penalty))
            extra_ref = " ".join(d.description for d in added_ref)
            new_summary = (
                f"{merged.summary} [RefDefects] {extra_ref}".strip()
                if extra_ref
                else merged.summary
            )
            merged = VisualCritique(
                schema_version=merged.schema_version,
                summary=new_summary,
                defects=merged_defects,
                overall_score=new_score,
                passed=False,
            )

        # STRICT PASS GATE: unresolved "abstain" or any pixel/ref defect is ALWAYS passed=False
        strict_passed = (
            (decision == "pass")
            and (not pixel_defects)
            and (not ref_defects)
        )
        if merged.passed != strict_passed:
            merged = VisualCritique(
                schema_version=merged.schema_version,
                summary=merged.summary,
                defects=merged.defects,
                overall_score=merged.overall_score,
                passed=strict_passed,
            )

        return merged, decision
