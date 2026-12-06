"""Mocked unit tests for the evaluation benchmark suite."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import pytest

from harness.artifacts import RunManifest, RunStore
from harness.benchmark import (
    DEFECTIVE_CUBE_BPY_CODE,
    BenchmarkRunner,
    _extract_run_telemetry,
    load_benchmark_cases,
    render_benchmark_markdown,
)
from harness.config import HarnessConfig, ModelProfile
from harness.gpu_lease import GpuLeaseManager
from harness.pipeline import ProductionPipeline
from harness.schemas import (
    SCHEMA_VERSION,
    AgentAction,
    BenchmarkCaseResult,
    BenchmarkReport,
    ConversationTurn,
    MaterialStats,
    NormalStats,
    QaReport,
    TopologyStats,
    TransformStats,
    UvStats,
)
from python.blender_bridge.sandbox import _AstValidator


_REPO_ROOT = Path(__file__).resolve().parents[1]
_REAL_CASES_TOML = _REPO_ROOT / "benchmarks" / "cases.toml"


def _make_config(tmp_path: Path) -> HarnessConfig:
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
        default_model_tier="low",
        max_geo_qa_repairs=3,
        max_visual_qa_repairs=2,
        models={
            "low": ModelProfile(
                name="low",
                backend="llama_server",
                model="gemma-4-E2B-it-Q4_K_M.gguf",
                vlm_model="gemma-4-E2B-it-Q4_K_M.gguf",
                supports_vision=True,
                ctx_size=4096,
                ngl=99,
                min_free_vram_mb=2800,
                allow_exec_bpy=False,
            ),
            "high": ModelProfile(
                name="high",
                backend="llama_server",
                model="Qwen2.5-Coder-7B-Instruct-Q4_K_S.gguf",
                vlm_model="Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
                vlm_mmproj="mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf",
                supports_vision=True,
                ctx_size=8192,
                ngl=26,
                min_free_vram_mb=4400,
                allow_exec_bpy=True,
            ),
        },
    )


def _make_qa_report(
    *,
    score: float,
    passed: bool,
    violations: list[str] | None = None,
) -> dict[str, Any]:
    report = QaReport(
        schema_version=SCHEMA_VERSION,
        passed=passed,
        asset_name="qa_repair_cube",
        object_count=1,
        topology=TopologyStats(
            vertex_count=24,
            edge_count=36,
            face_count=12,
            triangle_count=24,
        ),
        normals=NormalStats(flipped_or_inconsistent_faces=0 if passed else 2),
        transform_and_scale=TransformStats(
            unapplied_transforms=not passed,
            dimensions_meters=[1.0, 1.0, 1.0],
            pivot_at_bottom_center=True,
        ),
        uvs=UvStats(
            has_uv_map=passed,
            uv_layer_count=1 if passed else 0,
            uv_coverage_ratio=0.78 if passed else 0.0,
        ),
        materials=MaterialStats(material_slot_count=1, uses_principled_bsdf=True),
        violations=list(
            violations
            if violations is not None
            else ([] if passed else ["unapplied_transforms", "flipped_normals", "missing_uv"])
        ),
        score=score,
    )
    return report.model_dump()


class FakeBlenderSupervisor:
    """Mocked CPU-only BlenderSupervisor recording calls and writing dummy .blend files."""

    def __init__(self, *, qa_sequence: list[dict[str, Any]] | None = None) -> None:
        self.started = False
        self.stopped = False
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.saved_checkpoints: list[Path] = []
        self.loaded_checkpoints: list[Path] = []
        self._qa_sequence = list(qa_sequence or [])

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True

    async def call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        payload = dict(params or {})
        self.calls.append((method, payload))
        if method == "exec_bpy":
            return {"ok": True}
        if method == "get_scene_summary":
            return {
                "objects": [
                    {"name": "defective_cube", "type": "MESH", "tris": 12}
                ]
            }
        if method == "validate_qa":
            if self._qa_sequence:
                if len(self._qa_sequence) > 1:
                    return self._qa_sequence.pop(0)
                return self._qa_sequence[0]
            return _make_qa_report(score=95.0, passed=True)
        if method == "export_asset":
            out_path = Path(payload["out_path"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"glTF_MOCK")
            return {"export_path": str(out_path)}
        return {"ok": True}

    async def save_checkpoint(self, path: Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"BLENDER_MOCK")
        self.saved_checkpoints.append(target)
        return target

    async def load_checkpoint(self, path: Path) -> None:
        self.loaded_checkpoints.append(Path(path))


class FakeLlmClient:
    """Mocked LocalLlmClient returning deterministic AgentActions."""

    def __init__(self, actions: list[AgentAction]) -> None:
        self._actions = list(actions)
        self.started_profiles: list[tuple[str, str]] = []
        self.stopped = False
        self.last_call_meta: dict[str, Any] = {}

    async def start_model(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def start_profile(self, profile: ModelProfile, role: str = "coder") -> None:
        self.started_profiles.append((profile.name, role))

    async def stop_model(self) -> None:
        self.stopped = True

    async def chat_json(self, messages: list[dict[str, Any]], response_model: Any) -> Any:
        self.last_call_meta = {
            "elapsed_s": 0.12,
            "prompt_tokens": 120,
            "completion_tokens": 32,
            "model": "gemma-4-E2B-it-Q4_K_M.gguf",
            "backend": "llama_server",
            "retries_used": 0,
        }
        if self._actions:
            return self._actions.pop(0)
        return AgentAction(thought="Done", action_type="finish")


def test_load_benchmark_cases_from_repo_toml() -> None:
    cases = load_benchmark_cases(_REAL_CASES_TOML)
    assert len(cases) == 4
    by_id = {c.case_id: c for c in cases}

    assert set(by_id) == {
        "bench_01_procedural_crate",
        "bench_02_img23d_bare_prop",
        "bench_03_qa_repair_loop",
        "bench_04_img23d_clean_studio",
    }

    c1 = by_id["bench_01_procedural_crate"]
    assert c1.schema_version == SCHEMA_VERSION
    assert c1.split == "eval"
    assert c1.mode == "procedural"
    assert c1.prompt == "weathered wooden crate with iron corner brackets"
    assert c1.target_engine == "gltf_opengl"
    assert c1.poly_budget_tris == 4000
    assert c1.require_watertight is True
    assert c1.min_qa_score == 80.0
    assert c1.skip_vlm is False
    assert c1.min_vlm_score == 80
    assert c1.require_non_degraded is True

    c2 = by_id["bench_02_img23d_bare_prop"]
    assert c2.split == "eval"
    assert c2.mode == "img23d"
    assert c2.image_path == r"F:\byte-dev-img2-3d\inputs\byte_rembg.png"
    assert c2.img23d_backend == "triposr"
    assert c2.stylize_input == "none"
    assert c2.bare_first is True
    assert c2.target_engine == "gltf_opengl"
    assert c2.poly_budget_tris == 15000
    assert c2.require_watertight is False
    assert c2.min_qa_score == 75.0
    assert c2.skip_vlm is False
    assert c2.min_vlm_score == 80
    assert c2.require_non_degraded is True

    c3 = by_id["bench_03_qa_repair_loop"]
    assert c3.split == "eval"
    assert c3.mode == "qa_repair"
    assert (
        c3.prompt
        == "Repair unapplied scale, flipped normals, loose vertices, and missing UV map"
    )
    assert c3.target_engine == "gltf_opengl"
    assert c3.poly_budget_tris == 4000
    assert c3.require_watertight is True
    assert c3.min_qa_score == 85.0
    assert c3.skip_vlm is True
    assert c3.min_vlm_score == 80
    assert c3.require_non_degraded is True

    c4 = by_id["bench_04_img23d_clean_studio"]
    assert c4.split == "holdout"
    assert c4.mode == "img23d"
    assert c4.image_path == r"F:\Ai model harness\inputs\byte_ref.jpg"
    assert c4.img23d_backend == "triposr"
    assert c4.stylize_input == "clean_studio"
    assert c4.bare_first is True
    assert c4.target_engine == "gltf_opengl"
    assert c4.poly_budget_tris == 15000
    assert c4.require_watertight is False
    assert c4.min_qa_score == 75.0
    assert c4.skip_vlm is False
    assert c4.min_vlm_score == 80
    assert c4.require_non_degraded is True


def test_defective_cube_bpy_code_passes_sandbox() -> None:
    tree = ast.parse(DEFECTIVE_CUBE_BPY_CODE, mode="exec")
    _AstValidator().visit(tree)


@pytest.mark.asyncio
async def test_benchmark_runner_sequential_all_three_modes_and_outputs(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    execution_order: list[str] = []
    run_calls: list[dict[str, Any]] = []
    active_counter = 0
    max_concurrent = 0
    seed_blenders: list[FakeBlenderSupervisor] = []

    class FakePipeline:
        def __init__(self, config: HarnessConfig) -> None:
            self.config = config
            self.gpu_lease = GpuLeaseManager(
                vram_query_fn=lambda: (6144, 2450, 3694),
                temp_query_fn=lambda: 63,
                poll_interval_s=0.01,
            )

        async def run(self, prompt: str, **kwargs: Any) -> RunManifest:
            nonlocal active_counter, max_concurrent
            active_counter += 1
            max_concurrent = max(max_concurrent, active_counter)
            try:
                await asyncio.sleep(0.01)
                run_id = kwargs["run_id"]
                mode_tag = "img23d" if kwargs.get("image_path") else "procedural"
                execution_order.append(f"{mode_tag}:{run_id}")
                run_calls.append({"prompt": prompt, **kwargs})

                store = RunStore.create(
                    self.config.artifacts_dir,
                    run_id=run_id,
                    conversations_dir=self.config.conversations_dir,
                    scratch_dir=self.config.scratch_dir,
                )
                score = 88.5 if mode_tag == "procedural" else 81.0
                ckpt = store.checkpoint_path("final")
                ckpt.write_bytes(b"BLENDER_MOCK")
                store.record_qa(score, ckpt)
                store.append_turn(
                    ConversationTurn(
                        stage="plan",
                        role="assistant",
                        model_tier=kwargs.get("model_tier"),
                        model_id=self.config.resolve_model_profile(
                            kwargs.get("model_tier")
                        ).model,
                        prompt_summary=f"Planned {mode_tag}",
                        vram_peak_mb=2600,
                        elapsed_s=0.25,
                    )
                )
                if not kwargs.get("skip_vlm", True):
                    store.append_turn(
                        ConversationTurn(
                            stage="visual_qa",
                            role="vlm",
                            model_tier=kwargs.get("model_tier"),
                            prompt_summary="VLM review",
                            payload={
                                "passed": True,
                                "overall_score": 88,
                                "_llm_meta": {"retries_used": 0},
                            },
                            qa_score_after=88.0,
                            vram_peak_mb=2600,
                            elapsed_s=0.15,
                        )
                    )
                export_file = store.exports_dir / f"{mode_tag}.glb"
                export_file.write_bytes(b"glTF")
                store.finalize(status="completed", exports={"glb": str(export_file)})
                return store.manifest
            finally:
                active_counter -= 1

        async def resume_run(self, run_id: str, **kwargs: Any) -> RunManifest:
            nonlocal active_counter, max_concurrent
            active_counter += 1
            max_concurrent = max(max_concurrent, active_counter)
            try:
                await asyncio.sleep(0.01)
                execution_order.append(f"qa_repair:{run_id}")
                store = RunStore.resume(
                    self.config.artifacts_dir,
                    run_id=run_id,
                    conversations_dir=self.config.conversations_dir,
                    scratch_dir=self.config.scratch_dir,
                )
                async with self.gpu_lease.acquire("geo_repair_llm", min_free_vram_mb=2800):
                    pass

                bad_ckpt = store.checkpoint_path("stage4_repair_1")
                bad_ckpt.write_bytes(b"BLENDER_BAD")
                store.record_qa(55.0, store.latest_blend_path or bad_ckpt)
                store.record_step(
                    "geo_qa",
                    status="completed",
                    checkpoint_path=bad_ckpt,
                    qa_score=55.0,
                    notes="repair_1 worsened score; rolled back to best checkpoint",
                )
                good_ckpt = store.checkpoint_path("stage4_repair_2")
                good_ckpt.write_bytes(b"BLENDER_GOOD")
                store.record_qa(94.0, good_ckpt)
                store.record_step(
                    "geo_qa",
                    status="completed",
                    checkpoint_path=good_ckpt,
                    qa_score=94.0,
                    notes="repair_2 passed=True",
                )
                store.append_turn(
                    ConversationTurn(
                        stage="geo_qa",
                        role="assistant",
                        model_tier=kwargs.get("model_tier"),
                        prompt_summary="Repaired scale, normals, loose verts, and UVs",
                        qa_score_before=55.0,
                        qa_score_after=94.0,
                        vram_peak_mb=2750,
                        elapsed_s=0.4,
                    )
                )
                export_file = store.exports_dir / "qa_repair_cube.glb"
                export_file.write_bytes(b"glTF")
                store.mark_stage_completed("geo_qa")
                store.mark_stage_completed("export")
                store.finalize(status="completed", exports={"glb": str(export_file)})
                return store.manifest
            finally:
                active_counter -= 1

    def make_blender(cfg_arg: HarnessConfig) -> FakeBlenderSupervisor:
        b = FakeBlenderSupervisor()
        seed_blenders.append(b)
        return b

    runner = BenchmarkRunner(
        cfg,
        pipeline_factory=lambda c: FakePipeline(c),
        blender_factory=make_blender,
    )
    report = await runner.run(
        model_tier="low",
        img23d_backend_override="hunyuan2mini_paint",
        cases_path=_REAL_CASES_TOML,
    )

    assert max_concurrent == 1
    assert len(execution_order) == 4
    assert execution_order[0].startswith("procedural:")
    assert execution_order[1].startswith("img23d:")
    assert execution_order[2].startswith("qa_repair:")
    assert execution_order[3].startswith("img23d:")

    # Verify procedural & img23d pipeline invocation params.
    assert run_calls[0]["prompt"] == "weathered wooden crate with iron corner brackets"
    assert run_calls[0]["poly_budget"] == 4000
    assert run_calls[0]["model_tier"] == "low"
    assert run_calls[0]["skip_vlm"] is False

    assert run_calls[1]["image_path"] == Path(r"F:\byte-dev-img2-3d\inputs\byte_rembg.png")
    assert run_calls[1]["backend"] == "hunyuan2mini_paint"
    assert run_calls[1]["bare_first"] is True
    assert run_calls[1]["stylize_input"] == "none"
    assert run_calls[1]["poly_budget"] == 15000
    assert run_calls[1]["skip_vlm"] is False

    assert run_calls[2]["image_path"] == Path(r"F:\Ai model harness\inputs\byte_ref.jpg")
    assert run_calls[2]["backend"] == "hunyuan2mini_paint"
    assert run_calls[2]["bare_first"] is True
    assert run_calls[2]["stylize_input"] == "clean_studio"
    assert run_calls[2]["poly_budget"] == 15000
    assert run_calls[2]["skip_vlm"] is False

    # Verify qa_repair seeded defective cube via CPU-only BlenderSupervisor calls.
    assert len(seed_blenders) == 1
    seed_b = seed_blenders[0]
    assert seed_b.started is True
    assert seed_b.stopped is True
    called_methods = [m for m, _ in seed_b.calls]
    assert "set_units_metric" in called_methods
    assert "create_primitive" in called_methods
    assert "exec_bpy" in called_methods
    create_params = dict(seed_b.calls)[("create_primitive")]
    assert create_params["primitive"] == "cube"
    assert create_params["scale"] == [1.5, 0.8, 1.2]
    assert create_params["apply_scale"] is False
    exec_params = dict(seed_b.calls)[("exec_bpy")]
    assert exec_params["code"] == DEFECTIVE_CUBE_BPY_CODE
    assert len(seed_b.saved_checkpoints) == 1

    # Verify aggregated BenchmarkReport metrics.
    assert report.schema_version == SCHEMA_VERSION
    assert report.model_tier == "low"
    assert report.pass_rate == 1.0
    assert report.avg_qa_score == pytest.approx((88.5 + 81.0 + 94.0 + 81.0) / 4.0, abs=0.05)
    assert report.avg_vlm_score == 88.0
    assert report.total_active_s >= 0.0

    by_case = {c.case_id: c for c in report.cases}
    assert by_case["bench_01_procedural_crate"].passed is True
    assert by_case["bench_01_procedural_crate"].vlm_passed is True
    assert by_case["bench_01_procedural_crate"].vlm_score == 88
    assert by_case["bench_01_procedural_crate"].peak_vram_mb == 2600
    assert by_case["bench_02_img23d_bare_prop"].passed is True
    assert by_case["bench_03_qa_repair_loop"].passed is True
    assert by_case["bench_03_qa_repair_loop"].vlm_score is None
    assert by_case["bench_03_qa_repair_loop"].repair_attempts == 2
    assert by_case["bench_03_qa_repair_loop"].rollbacks == 1
    assert by_case["bench_03_qa_repair_loop"].peak_vram_mb == 2750
    assert by_case["bench_03_qa_repair_loop"].peak_gpu_temp_c == 63
    assert by_case["bench_03_qa_repair_loop"].conversation_log is not None
    assert by_case["bench_04_img23d_clean_studio"].passed is True
    assert by_case["bench_04_img23d_clean_studio"].split == "holdout"

    # Verify JSON + Markdown artifacts on disk.
    results_dir = cfg.benchmarks_dir / "results"
    json_path = results_dir / f"{report.bench_id}.json"
    md_path = results_dir / f"{report.bench_id}.md"
    assert json_path.is_file()
    assert md_path.is_file()

    reloaded = type(report).model_validate_json(json_path.read_text(encoding="utf-8"))
    assert reloaded.bench_id == report.bench_id
    assert len(reloaded.cases) == 4

    md_text = md_path.read_text(encoding="utf-8")
    assert md_text == render_benchmark_markdown(report)
    assert "bench_01_procedural_crate" in md_text
    assert "bench_02_img23d_bare_prop" in md_text
    assert "bench_03_qa_repair_loop" in md_text
    assert "bench_04_img23d_clean_studio" in md_text
    assert "## Split Summary" in md_text
    assert "PASS" in md_text


@pytest.mark.asyncio
async def test_benchmark_runner_threshold_pass_fail_and_error_isolation(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    cases_file = tmp_path / "custom_cases.toml"
    cases_file.write_text(
        """\
schema_version = "1.0"

[[cases]]
case_id = "case_pass"
mode = "procedural"
prompt = "crate"
min_qa_score = 80.0
skip_vlm = true

[[cases]]
case_id = "case_below_threshold"
mode = "procedural"
prompt = "table"
min_qa_score = 90.0
skip_vlm = true

[[cases]]
case_id = "case_crashes"
mode = "procedural"
prompt = "broken"
min_qa_score = 80.0
skip_vlm = true
""",
        encoding="utf-8",
    )

    class ThresholdFakePipeline:
        async def run(self, prompt: str, **kwargs: Any) -> RunManifest:
            run_id = kwargs["run_id"]
            if prompt == "broken":
                raise RuntimeError("Simulated LLM crash")
            store = RunStore.create(
                cfg.artifacts_dir,
                run_id=run_id,
                conversations_dir=cfg.conversations_dir,
                scratch_dir=cfg.scratch_dir,
            )
            score = 85.0 if prompt == "crate" else 72.0
            ckpt = store.checkpoint_path("ckpt")
            ckpt.write_bytes(b"BLENDER")
            store.record_qa(score, ckpt)
            store.finalize(status="completed")
            return store.manifest

    runner = BenchmarkRunner(cfg, pipeline_factory=lambda: ThresholdFakePipeline())
    report = await runner.run(model_tier="high", cases_path=cases_file)

    assert report.model_tier == "high"
    assert len(report.cases) == 3
    by_id = {c.case_id: c for c in report.cases}
    assert by_id["case_pass"].passed is True
    assert by_id["case_pass"].qa_score == 85.0
    assert by_id["case_below_threshold"].passed is False
    assert by_id["case_below_threshold"].qa_score == 72.0
    assert by_id["case_below_threshold"].error is None
    assert by_id["case_crashes"].passed is False
    assert by_id["case_crashes"].error == "Simulated LLM crash"

    assert report.pass_rate == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert report.avg_qa_score == pytest.approx((85.0 + 72.0 + 0.0) / 3.0, abs=0.05)

    md = render_benchmark_markdown(report)
    assert "FAIL" in md
    assert "Simulated LLM crash" in md

    # Case filtering & unknown case validation.
    filtered = await runner.run(
        model_tier="low",
        case_ids=["case_pass"],
        cases_path=cases_file,
    )
    assert [c.case_id for c in filtered.cases] == ["case_pass"]
    assert filtered.pass_rate == 1.0

    with pytest.raises(ValueError, match="Unknown benchmark case"):
        await runner.run(case_ids=["does_not_exist"], cases_path=cases_file)


@pytest.mark.asyncio
async def test_benchmark_runner_real_pipeline_qa_repair_with_cooldown(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    temps = iter([85, 66, 65, 65, 65])
    seed_blender = FakeBlenderSupervisor()
    pipeline_blender = FakeBlenderSupervisor(
        qa_sequence=[
            _make_qa_report(score=45.0, passed=False),
            _make_qa_report(score=96.0, passed=True),
        ]
    )
    fake_llm = FakeLlmClient(
        [
            AgentAction(
                thought="Clean up mesh, apply scale, recalculate normals, unwrap UVs",
                action_type="tier1_op",
                op_name="cleanup_mesh",
                op_params={"object_name": "defective_cube"},
            )
        ]
    )
    lease_mgr = GpuLeaseManager(
        vram_query_fn=lambda: (6144, 2100, 4044),
        temp_query_fn=lambda: next(temps, 65),
        poll_interval_s=0.04,
    )

    def make_pipeline(c: HarnessConfig) -> ProductionPipeline:
        return ProductionPipeline(
            c,
            llm_client=fake_llm,  # type: ignore[arg-type]
            blender=pipeline_blender,  # type: ignore[arg-type]
            gpu_lease=lease_mgr,
        )

    runner = BenchmarkRunner(
        cfg,
        pipeline_factory=make_pipeline,
        blender_factory=lambda: seed_blender,
    )
    report = await runner.run(
        model_tier="low",
        case_ids=["bench_03_qa_repair_loop"],
        cases_path=_REAL_CASES_TOML,
    )

    assert len(report.cases) == 1
    case_res = report.cases[0]
    assert case_res.case_id == "bench_03_qa_repair_loop"
    assert case_res.passed is True
    assert case_res.qa_score == 96.0
    assert case_res.repair_attempts >= 1
    assert case_res.rollbacks == 0
    assert case_res.cooldown_wait_s >= 0.03
    assert case_res.peak_gpu_temp_c == 85
    assert case_res.peak_vram_mb >= 2100
    assert case_res.export_path is not None and Path(case_res.export_path).is_file()
    assert report.total_cooldown_s == pytest.approx(case_res.cooldown_wait_s, abs=1e-3)



def test_extract_run_telemetry_guarded_signals(tmp_path: Path) -> None:
    store = RunStore.create(
        tmp_path / "artifacts",
        run_id="telemetry_test",
        conversations_dir=tmp_path / "conversations",
        scratch_dir=tmp_path / "scratch",
    )
    ckpt = store.checkpoint_path("final")
    ckpt.write_bytes(b"BLENDER")
    store.record_qa(85.0, ckpt)
    store.finalize(status="completed")

    turns = [
        ConversationTurn(
            stage="geo_qa",
            role="qa",
            prompt_summary="Initial QA",
            qa_score_after=0.0,
        ),
        ConversationTurn(
            stage="img23d",
            role="tool",
            prompt_summary="Stylizer result without ok key",
            payload={"mode": "clean_studio", "image_path": "out.png"},
        ),
        ConversationTurn(
            stage="geo_qa",
            role="assistant",
            prompt_summary="Repair action",
            payload={"_llm_meta": {"retries_used": 2}},
        ),
        ConversationTurn(
            stage="geo_qa",
            role="tool",
            prompt_summary="Failed tool call",
            payload={"ok": False, "error": "Method not found"},
        ),
        ConversationTurn(
            stage="geo_qa",
            role="tool",
            prompt_summary="Succeeded tool call",
            payload={"ok": True},
        ),
        ConversationTurn(
            stage="visual_qa",
            role="vlm",
            prompt_summary="Skipped VLM",
            payload={},
        ),
        ConversationTurn(
            stage="visual_qa",
            role="vlm",
            prompt_summary="VLM review",
            payload={
                "passed": True,
                "overall_score": 84,
                "_llm_meta": {"retries_used": 1},
            },
            qa_score_after=84.0,
        ),
    ]

    telemetry = _extract_run_telemetry(store.manifest, turns)
    assert telemetry["manifest_status"] == "completed"
    assert telemetry["qa_score"] == 85.0
    assert telemetry["initial_qa_score"] == 0.0
    assert telemetry["qa_delta"] == 85.0
    assert telemetry["llm_retries"] == 3
    assert telemetry["tool_failures"] == 1
    assert telemetry["vlm_passed"] is True
    assert telemetry["vlm_score"] == 84

    # Empty VLM payload alone leaves vlm_passed/vlm_score as None.
    skipped_only = _extract_run_telemetry(
        store.manifest,
        [ConversationTurn(stage="visual_qa", role="vlm", prompt_summary="Skip", payload={})],
    )
    assert skipped_only["vlm_passed"] is None
    assert skipped_only["vlm_score"] is None


@pytest.mark.asyncio
async def test_benchmark_runner_degraded_and_running_gating(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cases_file = tmp_path / "degraded_cases.toml"
    cases_file.write_text(
        """\
schema_version = "1.0"

[[cases]]
case_id = "degraded_strict"
mode = "procedural"
prompt = "strict"
min_qa_score = 80.0
skip_vlm = true
require_non_degraded = true

[[cases]]
case_id = "degraded_tolerant"
mode = "procedural"
prompt = "tolerant"
min_qa_score = 80.0
skip_vlm = true
require_non_degraded = false

[[cases]]
case_id = "stuck_running"
mode = "procedural"
prompt = "running"
min_qa_score = 80.0
skip_vlm = true
require_non_degraded = false
""",
        encoding="utf-8",
    )

    class StatusFakePipeline:
        async def run(self, prompt: str, **kwargs: Any) -> RunManifest:
            store = RunStore.create(
                cfg.artifacts_dir,
                run_id=kwargs["run_id"],
                conversations_dir=cfg.conversations_dir,
                scratch_dir=cfg.scratch_dir,
            )
            ckpt = store.checkpoint_path("ckpt")
            ckpt.write_bytes(b"BLENDER")
            store.record_qa(90.0, ckpt)
            if prompt == "running":
                return store.manifest
            store.finalize(status="degraded")
            return store.manifest

    runner = BenchmarkRunner(cfg, pipeline_factory=lambda: StatusFakePipeline())
    report = await runner.run(model_tier="low", cases_path=cases_file)
    by_id = {c.case_id: c for c in report.cases}

    assert by_id["degraded_strict"].manifest_status == "degraded"
    assert by_id["degraded_strict"].passed is False
    assert by_id["degraded_tolerant"].manifest_status == "degraded"
    assert by_id["degraded_tolerant"].passed is True
    assert by_id["stuck_running"].manifest_status == "running"
    assert by_id["stuck_running"].passed is False


@pytest.mark.asyncio
async def test_benchmark_runner_vlm_gating_and_supports_vision_false(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    cfg.models["text_only"] = ModelProfile(
        name="text_only",
        backend="llama_server",
        model="coder.gguf",
        supports_vision=False,
        ctx_size=4096,
        ngl=99,
        min_free_vram_mb=2000,
    )
    cases_file = tmp_path / "vlm_cases.toml"
    cases_file.write_text(
        """\
schema_version = "1.0"

[[cases]]
case_id = "vlm_ok"
mode = "procedural"
prompt = "ok"
min_qa_score = 80.0
skip_vlm = false
min_vlm_score = 80

[[cases]]
case_id = "vlm_failed_flag"
mode = "procedural"
prompt = "failed_flag"
min_qa_score = 80.0
skip_vlm = false
min_vlm_score = 80

[[cases]]
case_id = "vlm_low_score"
mode = "procedural"
prompt = "low_score"
min_qa_score = 80.0
skip_vlm = false
min_vlm_score = 80
""",
        encoding="utf-8",
    )
    seen_skip_vlm: list[bool] = []

    class VlmFakePipeline:
        async def run(self, prompt: str, **kwargs: Any) -> RunManifest:
            seen_skip_vlm.append(bool(kwargs.get("skip_vlm")))
            store = RunStore.create(
                cfg.artifacts_dir,
                run_id=kwargs["run_id"],
                conversations_dir=cfg.conversations_dir,
                scratch_dir=cfg.scratch_dir,
            )
            ckpt = store.checkpoint_path("ckpt")
            ckpt.write_bytes(b"BLENDER")
            store.record_qa(90.0, ckpt)
            if not kwargs.get("skip_vlm", True):
                vlm_payload = {
                    "ok": {"passed": True, "overall_score": 85},
                    "failed_flag": {"passed": False, "overall_score": 85},
                    "low_score": {"passed": True, "overall_score": 75},
                }[prompt]
                store.append_turn(
                    ConversationTurn(
                        stage="visual_qa",
                        role="vlm",
                        prompt_summary="VLM",
                        payload=vlm_payload,
                        qa_score_after=float(vlm_payload["overall_score"]),
                    )
                )
            store.finalize(status="completed")
            return store.manifest

    runner = BenchmarkRunner(cfg, pipeline_factory=lambda: VlmFakePipeline())
    report = await runner.run(model_tier="low", cases_path=cases_file)
    by_id = {c.case_id: c for c in report.cases}
    assert by_id["vlm_ok"].passed is True
    assert by_id["vlm_failed_flag"].passed is False
    assert by_id["vlm_low_score"].passed is False
    assert report.avg_vlm_score == pytest.approx((85 + 85 + 75) / 3.0, abs=0.05)

    seen_skip_vlm.clear()
    vision_off = await runner.run(model_tier="text_only", cases_path=cases_file)
    assert seen_skip_vlm == [True, True, True]
    assert all(c.passed is True for c in vision_off.cases)


@pytest.mark.asyncio
async def test_benchmark_runner_img23d_stylize_input_both_branches(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    cases_file = tmp_path / "img23d_stylize.toml"
    cases_file.write_text(
        """\
schema_version = "1.0"

[[cases]]
case_id = "stylize_case"
mode = "img23d"
prompt = "stylized prop"
image_path = 'F:\\Ai model harness\\inputs\\byte_ref.jpg'
stylize_input = "clean_studio"
skip_vlm = true
""",
        encoding="utf-8",
    )

    recorded_run: list[dict[str, Any]] = []
    recorded_img23d: list[dict[str, Any]] = []

    def _finish_store(run_id: str) -> RunManifest:
        store = RunStore.create(
            cfg.artifacts_dir,
            run_id=run_id,
            conversations_dir=cfg.conversations_dir,
            scratch_dir=cfg.scratch_dir,
        )
        ckpt = store.checkpoint_path("ckpt")
        ckpt.write_bytes(b"BLENDER")
        store.record_qa(85.0, ckpt)
        store.finalize(status="completed")
        return store.manifest

    class PipelineWithRun:
        async def run(self, prompt: str, **kwargs: Any) -> RunManifest:
            recorded_run.append({"prompt": prompt, **kwargs})
            return _finish_store(kwargs["run_id"])

    class PipelineWithRunImg23dOnly:
        async def run_img23d(self, image_path: Path, **kwargs: Any) -> RunManifest:
            recorded_img23d.append({"image_path": image_path, **kwargs})
            return _finish_store(kwargs["run_id"])

    runner1 = BenchmarkRunner(cfg, pipeline_factory=lambda: PipelineWithRun())
    await runner1.run(model_tier="low", cases_path=cases_file)
    assert recorded_run[0]["stylize_input"] == "clean_studio"

    runner2 = BenchmarkRunner(cfg, pipeline_factory=lambda: PipelineWithRunImg23dOnly())
    await runner2.run(model_tier="low", cases_path=cases_file)
    assert recorded_img23d[0]["stylize_input"] == "clean_studio"


@pytest.mark.asyncio
async def test_benchmark_runner_split_filtering_and_errors(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    class SplitFakePipeline:
        async def run(self, prompt: str, **kwargs: Any) -> RunManifest:
            store = RunStore.create(
                cfg.artifacts_dir,
                run_id=kwargs["run_id"],
                conversations_dir=cfg.conversations_dir,
                scratch_dir=cfg.scratch_dir,
            )
            ckpt = store.checkpoint_path("ckpt")
            ckpt.write_bytes(b"BLENDER")
            store.record_qa(90.0, ckpt)
            store.finalize(status="completed")
            return store.manifest

    runner = BenchmarkRunner(cfg, pipeline_factory=lambda: SplitFakePipeline())
    holdout_report = await runner.run(
        model_tier="low",
        splits=["holdout"],
        skip_vlm=True,
        cases_path=_REAL_CASES_TOML,
    )
    assert [c.case_id for c in holdout_report.cases] == ["bench_04_img23d_clean_studio"]
    assert holdout_report.cases[0].split == "holdout"

    with pytest.raises(ValueError, match="Unknown benchmark split"):
        await runner.run(splits=["bogus"], cases_path=_REAL_CASES_TOML)

    with pytest.raises(ValueError, match="No benchmark cases match"):
        await runner.run(
            case_ids=["bench_01_procedural_crate"],
            splits=["holdout"],
            cases_path=_REAL_CASES_TOML,
        )


def test_render_benchmark_markdown_single_vs_multi_split() -> None:
    eval_case = BenchmarkCaseResult(
        case_id="c_eval",
        split="eval",
        run_id="r1",
        model_id="m",
        passed=True,
        manifest_status="completed",
        qa_score=90.0,
        vlm_score=None,
    )
    single_report = BenchmarkReport(
        bench_id="b_single",
        timestamp_utc="2026-12-06T00:00:00Z",
        model_tier="low",
        pass_rate=1.0,
        avg_qa_score=90.0,
        avg_vlm_score=None,
        cases=[eval_case],
    )
    single_md = render_benchmark_markdown(single_report)
    assert "## Split Summary" not in single_md

    holdout_case = BenchmarkCaseResult(
        case_id="c_holdout",
        split="holdout",
        run_id="r2",
        model_id="m",
        passed=False,
        manifest_status="completed",
        qa_score=70.0,
        vlm_score=76,
        vlm_passed=False,
    )
    multi_report = BenchmarkReport(
        bench_id="b_multi",
        timestamp_utc="2026-12-06T00:00:00Z",
        model_tier="low",
        pass_rate=0.5,
        avg_qa_score=80.0,
        avg_vlm_score=76.0,
        cases=[eval_case, holdout_case],
    )
    multi_md = render_benchmark_markdown(multi_report)
    assert "## Split Summary" in multi_md
    assert "| `eval` | 1 | 1 | 100.0% | 90.00 | - |" in multi_md
    assert "| `holdout` | 1 | 0 | 0.0% | 70.00 | 76.00 |" in multi_md
