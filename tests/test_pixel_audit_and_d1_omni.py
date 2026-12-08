"""Unit tests for deterministic pixel audit and d1-omni-600M Stage-5 visual auditor wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from harness.config import load_config
from harness.llm.pixel_audit import merge_pixel_defects, run_deterministic_pixel_audit
from harness.schemas import VisualCritique


def _save_arr(arr: np.ndarray, path: Path) -> Path:
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)
    return path


def test_pixel_audit_clean_render(tmp_path: Path) -> None:
    arr = np.full((256, 256, 3), 40, dtype=np.uint8)
    arr[60:200, 60:200] = (120, 100, 85)
    defects = run_deterministic_pixel_audit(_save_arr(arr, tmp_path / "clean.png"))
    assert defects == []


def test_pixel_audit_catches_missing_magenta(tmp_path: Path) -> None:
    arr = np.full((256, 256, 3), 40, dtype=np.uint8)
    arr[60:200, 60:200] = (120, 100, 85)
    arr[80:140, 80:140] = (255, 0, 220)
    defects = run_deterministic_pixel_audit(_save_arr(arr, tmp_path / "magenta.png"))
    assert any(d.category == "texture" and d.severity == "critical" and "magenta" in d.description.lower() for d in defects)


def test_pixel_audit_catches_glare_blowout(tmp_path: Path) -> None:
    arr = np.full((256, 256, 3), 40, dtype=np.uint8)
    arr[50:220, 50:220] = (95, 80, 75)
    arr[90:150, 90:150] = (255, 255, 255)
    defects = run_deterministic_pixel_audit(_save_arr(arr, tmp_path / "glare.png"))
    assert any(d.category == "texture" and "glare" in d.description.lower() for d in defects)


def test_pixel_audit_catches_uv_border_flash(tmp_path: Path) -> None:
    arr = np.full((256, 256, 3), 40, dtype=np.uint8)
    arr[50:220, 50:220] = (70, 65, 60)
    # Thin bright white UV border flash stripes inside foreground
    for row in range(65, 200, 12):
        arr[row : row + 2, 70:200] = (255, 255, 255)
    defects = run_deterministic_pixel_audit(_save_arr(arr, tmp_path / "uv_flash.png"))
    assert any(d.category == "uv_bleed" for d in defects)


def test_merge_pixel_defects_updates_score_and_passed(tmp_path: Path) -> None:
    arr = np.full((256, 256, 3), 40, dtype=np.uint8)
    arr[60:200, 60:200] = (255, 0, 220)
    pixel_defects = run_deterministic_pixel_audit(_save_arr(arr, tmp_path / "m.png"))
    base = VisualCritique(
        schema_version="1.0",
        summary="Clean silhouette.",
        defects=[],
        overall_score=92,
        passed=True,
    )
    merged = merge_pixel_defects(base, pixel_defects)
    assert merged.passed is False
    assert merged.overall_score < 92
    assert len(merged.defects) == 1
    assert "[PixelAudit]" in merged.summary


def test_pixel_audit_catches_unpainted_monochrome_clay(tmp_path: Path) -> None:
    arr = np.full((256, 256, 3), 90, dtype=np.uint8)
    arr[50:210, 60:200] = (232, 232, 232)
    defects = run_deterministic_pixel_audit(
        _save_arr(arr, tmp_path / "clay.png"),
        prompt="man wearing a maroon cap and dark grey plaid blazer",
    )
    assert any(d.category == "texture" and "monochrome clay" in d.description.lower() for d in defects)


def test_somi_d1_omni_profile_loads_from_harness_toml() -> None:
    cfg = load_config(Path(r"F:\Ai model harness\harness.toml"))
    prof = cfg.resolve_model_profile("somi_d1_omni")
    assert prof.vlm_backend == "d1_omni"
    assert prof.vlm_fallback_model is not None
    assert prof.min_free_vram_mb <= 2000
