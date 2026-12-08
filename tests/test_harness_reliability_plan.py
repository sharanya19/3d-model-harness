"""Focused unit tests for the Harness Reliability Plan (Phases 1-4).

Covers:
1. ``RunManifest.best_visual_blend_path``, ``best_visual_score``, and ``failed_gates``
   persistence via ``RunStore.record_visual_checkpoint``.
2. Strict ``abstain -> passed=False`` gate in ``VlmReviewer.critique_renders_d1_omni``
   and ``ProductionPipeline``.
3. Per-tile ``run_deterministic_pixel_audit_views`` (wireframe/UV exclusion + defect detection).
4. ``evaluate_reference_faithfulness`` Mask IoU & 3-Band CIELAB EMD.
5. Stage-5 deterministic Defect-to-Tool Router (``repaint_hunyuan_isolated``,
   ``reorient_canonical``, ``delight_and_dilate_uv``, ``cleanup_mesh``), max-1-attempt
   early stop + ``status="degraded"``, and ``_stage_export`` exporting ``best_visual_blend_path``.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import pytest

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from harness.artifacts import RunManifest, RunStore
from harness.config import HarnessConfig, ModelProfile
from harness.img23d.runner import Img23dResult
from harness.llm.pixel_audit import run_deterministic_pixel_audit_views
from harness.llm.ref_faithfulness import evaluate_reference_faithfulness
from harness.llm.vlm import VlmReviewer
from harness.pipeline import ProductionPipeline, _classify_visual_defect
from harness.schemas import (
    AssetSpec,
    MaterialStats,
    NormalStats,
    QaReport,
    TopologyStats,
    TransformStats,
    UvStats,
    VisualCritique,
    VisualDefect,
)
from test_pipeline import (
    FakeBlenderSupervisor,
    FakeImg23dRunner,
    FakeLlmClient,
    TrackingGpuLeaseManager,
)


def _make_d1_config(tmp_path: Path, *, max_visual_qa_repairs: int = 3) -> HarnessConfig:
    return HarnessConfig(
        workspace_dir=tmp_path,
        artifacts_dir=tmp_path / "artifacts",
        conversations_dir=tmp_path / "conversations",
        scratch_dir=tmp_path / "scratch",
        benchmarks_dir=tmp_path / "benchmarks",
        blender_exe=tmp_path / "blender.exe",
        blender_cfg_dir=tmp_path / ".blender_cfg",
        llama_server_exe=tmp_path / "llama-server.exe",
        models_dir=tmp_path / "models",
        coder_model=tmp_path / "models" / "coder.gguf",
        vlm_model=tmp_path / "models" / "vlm.gguf",
        vlm_mmproj=tmp_path / "models" / "mmproj.gguf",
        img23d_python=tmp_path / "python.exe",
        img23d_repo_root=tmp_path / "img23d",
        d1_omni_python=tmp_path / "siglip_python.exe",
        d1_omni_weights_dir=tmp_path / "weights",
        max_geo_qa_repairs=2,
        max_visual_qa_repairs=max_visual_qa_repairs,
        models={
            "jev": ModelProfile(
                name="jev",
                backend="ollama",
                model="gemma4:e2b",
                vlm_backend="d1_omni",
                vlm_model="d1-omni-600M",
                vlm_fallback_model=None,
                supports_vision=True,
                ctx_size=4096,
                ngl=99,
                min_free_vram_mb=1200,
                allow_exec_bpy=True,
            ),
        },
        default_model_tier="jev",
    )


def _make_qa_dict(*, score: float = 95.0, passed: bool = True) -> dict[str, Any]:
    return QaReport(
        passed=passed,
        asset_name="test_figurine",
        object_count=1,
        topology=TopologyStats(vertex_count=120, edge_count=240, face_count=120, triangle_count=240),
        normals=NormalStats(flipped_or_inconsistent_faces=0, winding_volume_sign=1.0),
        transform_and_scale=TransformStats(dimensions_meters=[0.6, 0.5, 1.7], pivot_at_bottom_center=True),
        uvs=UvStats(has_uv_map=True, uv_layer_count=1, uv_coverage_ratio=0.75),
        materials=MaterialStats(material_slot_count=1, uses_principled_bsdf=True),
        violations=[] if passed else ["non_manifold_edges=3"],
        score=score,
    ).model_dump()


def _save_centered_box_rgba(
    path: Path,
    *,
    size: tuple[int, int] = (128, 128),
    box: tuple[int, int, int, int] = (32, 16, 96, 112),
    top_color: tuple[int, int, int] = (200, 40, 40),
    mid_color: tuple[int, int, int] = (40, 180, 60),
    bot_color: tuple[int, int, int] = (40, 70, 210),
) -> Path:
    """Write a synthetic RGBA image with a crisp 3-band colored foreground subject."""
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    h = y1 - y0
    b1 = y0 + h // 3
    b2 = y0 + (2 * h) // 3
    draw.rectangle([x0, y0, x1, b1], fill=(*top_color, 255))
    draw.rectangle([x0, b1, x1, b2], fill=(*mid_color, 255))
    draw.rectangle([x0, b2, x1, y1], fill=(*bot_color, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


class PaintCapableImg23dRunner(FakeImg23dRunner):
    """FakeImg23dRunner implementing ``clean_ref_path`` and isolated ``paint_mesh``."""

    def __init__(
        self,
        lease_mgr: TrackingGpuLeaseManager,
        llm: FakeLlmClient,
        mesh_dir: Path,
        *,
        clean_ref_path: Path | None = None,
        paint_should_fail: bool = False,
    ) -> None:
        super().__init__(lease_mgr, llm, mesh_dir)
        self.clean_ref_path = clean_ref_path
        self.paint_should_fail = paint_should_fail
        self.paint_calls: list[dict[str, Any]] = []

    async def generate(self, *args: Any, **kwargs: Any) -> Img23dResult:
        res = await super().generate(*args, **kwargs)
        return res.model_copy(update={"clean_ref_path": self.clean_ref_path})

    async def paint_mesh(
        self,
        image_path: Path,
        base_mesh_path: Path,
        out_dir: Path,
        *,
        texture_size: int = 1024,
        delight: bool = False,
    ) -> Img23dResult:
        assert self.lease_mgr.is_locked, "paint_mesh must run under GPU lease"
        out_dir.mkdir(parents=True, exist_ok=True)
        painted_mesh = out_dir / "painted_mesh.glb"
        painted_mesh.write_text("painted glb", encoding="utf-8")
        self.paint_calls.append(
            {
                "image_path": image_path,
                "base_mesh_path": base_mesh_path,
                "out_dir": out_dir,
                "texture_size": texture_size,
                "delight": delight,
            }
        )
        return Img23dResult(
            mesh_path=painted_mesh,
            backend="hunyuan2mini_paint",
            elapsed_s=0.2,
            peak_vram_mb=2400.0,
            clean_ref_path=self.clean_ref_path,
            paint_failed=self.paint_should_fail,
            paint_error="simulated OOM" if self.paint_should_fail else None,
        )


class StubD1VlmReviewer:
    """Stub VlmReviewer capturing ``view_paths`` and ``ref_image_path`` per call."""

    def __init__(self, responses: list[tuple[VisualCritique, str]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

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
        self.calls.append(
            {
                "sheet_path": sheet_path,
                "view_paths": dict(view_paths or {}),
                "ref_image_path": ref_image_path,
            }
        )
        assert self.responses, "No stubbed d1_omni responses remaining"
        return self.responses.pop(0)


# ----------------------------------------------------------------------
# 1. RunManifest & RunStore visual checkpoint tests
# ----------------------------------------------------------------------


def test_run_manifest_visual_checkpoint_and_failed_gates(tmp_path: Path) -> None:
    manifest_defaults = RunManifest(run_id="r0")
    assert manifest_defaults.best_visual_blend_path is None
    assert manifest_defaults.best_visual_score is None
    assert manifest_defaults.failed_gates == []

    store = RunStore.create(tmp_path / "artifacts", run_id="r_vis")
    geo_ckpt = store.checkpoint_path("stage4_geo")
    geo_ckpt.write_text("geo", encoding="utf-8")
    store.record_qa(95.0, geo_ckpt)

    vis_ckpt_1 = store.checkpoint_path("stage5_v1")
    vis_ckpt_1.write_text("v1", encoding="utf-8")
    improved_1 = store.record_visual_checkpoint(
        vis_ckpt_1,
        score=52.0,
        passed=False,
        failed_gates=["unpainted_monochrome_clay", "unpainted_monochrome_clay"],
    )
    assert improved_1 is True
    assert store.best_visual_blend_path == vis_ckpt_1
    assert store.manifest.best_visual_score == 52.0
    assert store.manifest.failed_gates == ["unpainted_monochrome_clay"]
    assert store.best_blend_path == geo_ckpt

    vis_ckpt_2 = store.checkpoint_path("stage5_v2")
    vis_ckpt_2.write_text("v2", encoding="utf-8")
    improved_2 = store.record_visual_checkpoint(
        vis_ckpt_2,
        score=91.0,
        passed=True,
        failed_gates=[],
    )
    assert improved_2 is True
    assert store.best_visual_blend_path == vis_ckpt_2
    assert store.manifest.best_visual_score == 91.0
    assert store.manifest.failed_gates == []

    # Reload from disk and verify persistence
    reloaded = RunStore.resume(tmp_path / "artifacts", "r_vis")
    assert reloaded.best_visual_blend_path == vis_ckpt_2
    assert reloaded.manifest.best_visual_score == 91.0
    assert reloaded.manifest.failed_gates == []


# ----------------------------------------------------------------------
# 2. Strict abstain -> passed=False gate
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_d1_omni_abstain_never_passes_silently(tmp_path: Path) -> None:
    sheet = _save_centered_box_rgba(tmp_path / "sheet.png")
    spec = AssetSpec(
        name="vase",
        prompt="blue ceramic vase",
        asset_type="prop_organic",
        pipeline_route="img23d",
    )
    fake_stdout = json.dumps(
        {
            "probs": {
                "prompt_match": 0.42,
                "orientation": 0.12,
                "completeness_proportions": 0.20,
                "surface_material": 0.44,
            },
            "disagreement": {
                "prompt_match": 0.25,
                "orientation": 0.05,
                "completeness_proportions": 0.08,
                "surface_material": 0.22,
            },
            "flags": {
                "prompt_match": False,
                "orientation": False,
                "completeness_proportions": False,
                "surface_material": False,
            },
            "decision": "abstain",
            "worst_view": "HERO_3Q",
            "surface_defect_kind": "melted_clay_blobbing",
            "infer_ms": 380.0,
        }
    )
    reviewer = VlmReviewer()
    with patch(
        "harness.llm.vlm.subprocess.run",
        return_value=SimpleNamespace(stdout=fake_stdout, stderr="", returncode=0),
    ):
        critique, decision = await reviewer.critique_renders_d1_omni(
            spec,
            sheet,
            d1_omni_python=tmp_path / "python.exe",
            weights_dir=tmp_path / "weights",
            view_paths={"front": sheet},
        )
    assert decision == "abstain"
    assert critique.passed is False


# ----------------------------------------------------------------------
# 3. Per-tile pixel_audit_views
# ----------------------------------------------------------------------


def test_pixel_audit_views_skips_wireframe_and_flags_magenta_or_clay(tmp_path: Path) -> None:
    # Wireframe tile full of bright white lines must NOT trigger glare or UV flash
    wire = Image.new("RGB", (128, 128), (30, 32, 36))
    wdraw = ImageDraw.Draw(wire)
    for y in range(16, 112, 4):
        wdraw.line([(16, y), (112, y)], fill=(255, 255, 255), width=2)
    wire_path = tmp_path / "wireframe.png"
    wire.save(wire_path, format="PNG")

    clean_front = _save_centered_box_rgba(tmp_path / "front.png")
    clean_defects = run_deterministic_pixel_audit_views(
        {"front": clean_front, "wireframe": wire_path},
        prompt="colorful painted figurine",
    )
    assert clean_defects == []

    # Magenta unmapped shader on HERO_3Q must be caught
    magenta_hero = _save_centered_box_rgba(
        tmp_path / "hero_magenta.png",
        top_color=(250, 20, 220),
        mid_color=(250, 20, 220),
        bot_color=(250, 20, 220),
    )
    mag_defects = run_deterministic_pixel_audit_views(
        {"hero_3q": magenta_hero, "wireframe": wire_path},
        prompt="wooden crate",
    )
    assert any("magenta" in d.description.lower() for d in mag_defects)

    # Monochrome gray clay on shaded views when prompt requests colored clothes
    gray_front = _save_centered_box_rgba(
        tmp_path / "front_clay.png",
        top_color=(140, 140, 140),
        mid_color=(135, 136, 135),
        bot_color=(145, 145, 144),
    )
    clay_defects = run_deterministic_pixel_audit_views(
        {"front": gray_front, "wireframe": wire_path},
        prompt="young man in red blazer and blue shirt",
    )
    assert any("monochrome clay" in d.description.lower() for d in clay_defects)


# ----------------------------------------------------------------------
# 4. Reference Faithfulness: Mask IoU + 3-Band CIELAB EMD
# ----------------------------------------------------------------------


def test_ref_faithfulness_mask_iou_and_3band_lab_emd(tmp_path: Path) -> None:
    ref_path = _save_centered_box_rgba(
        tmp_path / "clean_ref.png",
        box=(36, 12, 92, 116),
        top_color=(210, 40, 40),
        mid_color=(40, 185, 65),
        bot_color=(45, 75, 215),
    )

    # Matching render -> passes deterministic checks
    front_ok = _save_centered_box_rgba(
        tmp_path / "front_ok.png",
        box=(36, 12, 92, 116),
        top_color=(205, 45, 45),
        mid_color=(45, 180, 70),
        bot_color=(50, 80, 210),
    )
    ok_report = evaluate_reference_faithfulness(
        ref_path,
        {"front": front_ok},
        siglip2_python=tmp_path / "missing_python.exe",
        hf_cache_dir=tmp_path / "missing_cache",
    )
    assert ok_report.passed is True
    assert ok_report.mask_iou is not None and ok_report.mask_iou > 0.90
    assert ok_report.lab_emd is not None and ok_report.lab_emd < 10.0
    assert ok_report.max_band_de is not None and ok_report.max_band_de < 15.0

    # Squashed horizontal silhouette -> fails silhouette_crop_or_squash
    front_squashed = _save_centered_box_rgba(
        tmp_path / "front_squashed.png",
        box=(10, 46, 118, 82),
        top_color=(210, 40, 40),
        mid_color=(40, 185, 65),
        bot_color=(45, 75, 215),
    )
    squash_report = evaluate_reference_faithfulness(
        ref_path,
        {"front": front_squashed},
        siglip2_python=tmp_path / "missing_python.exe",
        hf_cache_dir=tmp_path / "missing_cache",
    )
    assert squash_report.passed is False
    assert any(d.category == "silhouette_crop_or_squash" for d in squash_report.defects)

    # Monochrome gray render vs colorful reference -> fails color_palette_or_alignment
    front_clay = _save_centered_box_rgba(
        tmp_path / "front_clay.png",
        box=(36, 12, 92, 116),
        top_color=(140, 140, 140),
        mid_color=(140, 140, 140),
        bot_color=(140, 140, 140),
    )
    color_report = evaluate_reference_faithfulness(
        ref_path,
        {"front": front_clay},
        siglip2_python=tmp_path / "missing_python.exe",
        hf_cache_dir=tmp_path / "missing_cache",
    )
    assert color_report.passed is False
    assert any(d.category == "color_palette_or_alignment" for d in color_report.defects)
    assert color_report.lab_emd is not None and color_report.lab_emd > 18.0


# ----------------------------------------------------------------------
# 5. Stage-5 Defect-to-Tool Router & best_visual_blend_path Export
# ----------------------------------------------------------------------


def test_defect_router_classification_mapping() -> None:
    assert _classify_visual_defect(
        VisualDefect(view="FRONT", severity="major", category="texture", description="unpainted_monochrome_clay")
    ) == ("unpainted_monochrome_clay", "repaint_hunyuan_isolated")
    assert _classify_visual_defect(
        VisualDefect(view="FRONT", severity="critical", category="orientation", description="Asset rotated 90 degrees")
    ) == ("orientation", "reorient_canonical")
    assert _classify_visual_defect(
        VisualDefect(view="GENERAL", severity="major", category="uv_bleed", description="bright white UV border flash")
    ) == ("uv_bleed", "delight_and_dilate_uv")
    assert _classify_visual_defect(
        VisualDefect(view="HERO_3Q", severity="major", category="seam_split", description="visible seam_tear_or_hole")
    ) == ("seam_tear_or_hole", "cleanup_mesh")


@pytest.mark.asyncio
async def test_stage5_routes_clay_to_repaint_and_exports_best_visual_blend(tmp_path: Path) -> None:
    cfg = _make_d1_config(tmp_path, max_visual_qa_repairs=3)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="kurta_bust",
        prompt="man in cream kurta",
        asset_type="prop_organic",
        pipeline_route="img23d",
        poly_budget_tris=12000,
        export_formats=["glb"],
    )
    input_img = _save_centered_box_rgba(tmp_path / "input.png")
    clean_ref = _save_centered_box_rgba(tmp_path / "clean_ref.png")

    critique_clay = VisualCritique(
        passed=False,
        overall_score=48,
        summary="Unpainted monochrome clay",
        defects=[
            VisualDefect(
                view="FRONT",
                severity="major",
                category="unpainted_monochrome_clay",
                description="Asset is unpainted_monochrome_clay lacking requested colors.",
            )
        ],
    )
    critique_pass = VisualCritique(
        passed=True,
        overall_score=93,
        summary="Painted texture matches reference cleanly",
        defects=[],
    )

    llm = FakeLlmClient(lease_mgr, responses=[spec])
    img23d = PaintCapableImg23dRunner(
        lease_mgr,
        llm,
        tmp_path / "img_out",
        clean_ref_path=clean_ref,
    )
    # Same GeoQA score (95.0) before and after visual repair -> best_blend_path stays stage4,
    # while best_visual_blend_path advances to stage5_visual_repair_1.blend!
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[
            _make_qa_dict(score=95.0, passed=True),
            _make_qa_dict(score=95.0, passed=True),
        ],
    )
    vlm_stub = StubD1VlmReviewer([(critique_clay, "fail"), (critique_pass, "pass")])

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
        vlm_reviewer=vlm_stub,  # type: ignore[arg-type]
    )

    manifest = await pipeline.run_img23d(
        image_path=input_img,
        prompt="man in cream kurta",
        model_tier="jev",
        skip_vlm=False,
        run_id="run_repaint_ok",
    )

    assert manifest.status == "completed"
    assert manifest.failed_gates == []
    # Verified clean_ref_path and view_paths were forwarded into critique_renders_d1_omni
    assert len(vlm_stub.calls) == 2
    assert vlm_stub.calls[0]["ref_image_path"] == clean_ref
    assert "front" in vlm_stub.calls[0]["view_paths"]
    # Verified repaint_hunyuan_isolated ran paint_mesh instead of LLM cleanup_mesh
    assert len(img23d.paint_calls) == 1
    assert img23d.paint_calls[0]["image_path"] == clean_ref
    # Verified best_visual_blend_path was tracked and loaded by _stage_export
    assert manifest.best_visual_blend_path is not None
    assert "stage5_visual_repair_1" in manifest.best_visual_blend_path
    assert manifest.best_visual_score == 93.0
    assert blender.loaded_checkpoints[-1] == Path(manifest.best_visual_blend_path)


@pytest.mark.asyncio
async def test_stage5_stops_on_persistent_defect_and_marks_degraded(tmp_path: Path) -> None:
    cfg = _make_d1_config(tmp_path, max_visual_qa_repairs=3)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="bleed_crate",
        prompt="painted wooden crate",
        asset_type="prop_hard_surface",
        pipeline_route="img23d",
        poly_budget_tris=10000,
        export_formats=["glb"],
    )
    input_img = _save_centered_box_rgba(tmp_path / "input_crate.png")

    critique_bleed = VisualCritique(
        passed=False,
        overall_score=55,
        summary="Persistent UV border flash",
        defects=[
            VisualDefect(
                view="GENERAL",
                severity="major",
                category="uv_bleed",
                description="Deterministic pixel audit detected bright white UV border flash seams.",
            )
        ],
    )

    llm = FakeLlmClient(lease_mgr, responses=[spec])
    img23d = PaintCapableImg23dRunner(lease_mgr, llm, tmp_path / "img_out")
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[
            _make_qa_dict(score=94.0, passed=True),
            _make_qa_dict(score=94.0, passed=True),
        ],
    )
    # Defect persists after delight_and_dilate_uv -> must stop immediately on loop 2 (not loop 3!)
    vlm_stub = StubD1VlmReviewer([(critique_bleed, "fail"), (critique_bleed, "fail")])

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
        vlm_reviewer=vlm_stub,  # type: ignore[arg-type]
    )

    manifest = await pipeline.run_img23d(
        image_path=input_img,
        prompt="painted wooden crate",
        model_tier="jev",
        skip_vlm=False,
        run_id="run_degraded_persist",
    )

    assert manifest.status == "degraded"
    assert "uv_bleed" in manifest.failed_gates
    assert len(vlm_stub.calls) == 2
    # delight_albedo_cpu + unwrap_pack_uvs with margin ran once for uv_bleed
    uv_calls = [params for method, params in blender.calls if method == "unwrap_pack_uvs"]
    assert any(params.get("island_margin") == 0.02 for params in uv_calls)
