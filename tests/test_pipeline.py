"""Async unit tests for ProductionPipeline, GPU lease ordering, QA rollback, resume, and v1 deltas."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from PIL import Image
import pytest
from typer.testing import CliRunner

from harness.artifacts import RunStore
from harness.cli import app as cli_app
from harness.config import HarnessConfig, ModelProfile, StylizerConfig
from harness.gpu_lease import GpuLeaseManager
from harness.img23d.runner import Img23dResult
from harness.pipeline import ProductionPipeline
from harness.schemas import (
    SCHEMA_VERSION,
    AgentAction,
    AssetSpec,
    BenchmarkCaseResult,
    BenchmarkReport,
    MaterialStats,
    NormalStats,
    QaReport,
    TopologyStats,
    TransformStats,
    UvStats,
    VisualCritique,
)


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
        max_geo_qa_repairs=3,
        max_visual_qa_repairs=2,
        models={
            "low": ModelProfile(
                name="low",
                backend="ollama",
                model="gemma4:e2b",
                vlm_model="gemma4:e2b",
                supports_vision=True,
                ctx_size=4096,
                ngl=99,
                min_free_vram_mb=2800,
                allow_exec_bpy=False,
            ),
            "high": ModelProfile(
                name="high",
                backend="llama_server",
                model=str(tmp_path / "models" / "coder.gguf"),
                vlm_model=str(tmp_path / "models" / "vlm.gguf"),
                vlm_mmproj=str(tmp_path / "models" / "mmproj.gguf"),
                supports_vision=True,
                ctx_size=8192,
                ngl=26,
                min_free_vram_mb=4400,
                allow_exec_bpy=True,
            ),
        },
        default_model_tier="high",
    )


def _make_qa_report(*, score: float, passed: bool, violations: list[str] | None = None) -> dict[str, Any]:
    report = QaReport(
        passed=passed,
        asset_name="test_crate",
        object_count=1,
        topology=TopologyStats(vertex_count=100, edge_count=200, face_count=100, triangle_count=200),
        normals=NormalStats(flipped_or_inconsistent_faces=0, winding_volume_sign=1.0),
        transform_and_scale=TransformStats(dimensions_meters=[1.0, 1.0, 1.0], pivot_at_bottom_center=True),
        uvs=UvStats(has_uv_map=True, uv_layer_count=1, uv_coverage_ratio=0.72),
        materials=MaterialStats(material_slot_count=1, uses_principled_bsdf=True),
        violations=list(violations or ([] if passed else ["non_manifold_edges=4"])),
        score=score,
    )
    return report.model_dump()


def _write_dummy_png(path: Path, color: tuple[int, int, int] = (128, 140, 155)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), color).save(path, format="PNG")
    return path


class TrackingGpuLeaseManager(GpuLeaseManager):
    """GpuLeaseManager instrumented to assert strictly sequential non-overlapping leases."""

    def __init__(self) -> None:
        super().__init__(
            vram_query_fn=lambda: (6144, 400, 5744),
            temp_query_fn=lambda: 55,
            poll_interval_s=0.01,
        )
        self.active_count = 0
        self.max_concurrent = 0
        self.history: list[tuple[str, str]] = []

    @asynccontextmanager
    async def acquire(
        self,
        owner: str,
        min_free_vram_mb: int = 4000,
        timeout_s: float = 60.0,
        on_reclaim: Any = None,
        max_temp_c: int | None = 82,
        cooldown_target_c: int = 68,
    ):
        async with super().acquire(
            owner=owner,
            min_free_vram_mb=min_free_vram_mb,
            timeout_s=timeout_s,
            on_reclaim=on_reclaim,
            max_temp_c=max_temp_c,
            cooldown_target_c=cooldown_target_c,
        ) as lease:
            self.active_count += 1
            self.max_concurrent = max(self.max_concurrent, self.active_count)
            assert self.active_count == 1, f"Overlapping GPU leases detected: {self.history}"
            self.history.append((owner, "enter"))
            try:
                yield lease
            finally:
                self.history.append((owner, "exit"))
                self.active_count -= 1


class FakeLlmClient:
    """Mocked LocalLlmClient tracking active model/profile lifecycle inside GPU leases."""

    def __init__(self, lease_mgr: TrackingGpuLeaseManager, responses: list[Any]) -> None:
        self.lease_mgr = lease_mgr
        self.responses = list(responses)
        self.active_model: str | None = None
        self.events: list[str] = []
        self.started_profiles: list[tuple[str, str]] = []
        self.seen_messages: list[list[dict[str, Any]]] = []
        self.last_call_meta: dict[str, Any] = {}

    async def start_profile(self, profile: ModelProfile, role: str = "coder") -> None:
        self.started_profiles.append((profile.name, role))
        model_id = (profile.vlm_model or profile.model) if role == "vlm" else profile.model
        await self.start_model(model_id)

    async def start_model(
        self,
        model_path: Path | str,
        mmproj_path: Path | str | None = None,
        ctx_size: int = 8192,
        ngl: int = 26,
        extra_args: list[str] | None = None,
    ) -> None:
        assert self.lease_mgr.is_locked, "LLM started without holding GPU lease"
        assert self.active_model is None, "Previous model was not stopped before starting new model"
        name = Path(str(model_path)).name if ("/" in str(model_path) or "\\" in str(model_path)) else str(model_path)
        self.active_model = name
        self.events.append(f"start:{name}")

    async def stop_model(self) -> None:
        if self.active_model is not None:
            self.events.append(f"stop:{self.active_model}")
        self.active_model = None

    async def chat_json(
        self,
        messages: list[dict[str, Any]],
        response_model: type[Any],
        max_tokens: int = 2048,
        temperature: float = 0.2,
        retries: int = 2,
    ) -> Any:
        assert self.lease_mgr.is_locked, "chat_json called without holding GPU lease"
        assert self.active_model is not None, "chat_json called with no active model"
        assert self.responses, f"No mocked response left for {response_model.__name__}"
        self.seen_messages.append(messages)
        item = self.responses.pop(0)
        if callable(item):
            item = item(messages, response_model)
        self.last_call_meta = {
            "elapsed_s": 0.12,
            "prompt_tokens": 120,
            "completion_tokens": 45,
            "model": self.active_model,
            "backend": "mock",
            "retries_used": 0,
        }
        if isinstance(item, dict):
            return response_model.model_validate(item)
        return item


class FakeImg23dRunner:
    """Mocked Img23dRunner verifying GPU lease exclusivity, bare_first, and scratch output."""

    def __init__(self, lease_mgr: TrackingGpuLeaseManager, llm: FakeLlmClient, mesh_dir: Path) -> None:
        self.lease_mgr = lease_mgr
        self.llm = llm
        self.mesh_dir = mesh_dir
        self.calls: list[dict[str, Any]] = []

    async def generate(
        self,
        image_path: Path,
        out_dir: Path,
        backend: str = "hunyuan2mini_paint",
        remove_bg: bool = True,
        delight: bool = False,
        bare_first: bool = True,
        stylize_input: str = "none",
        octree_res: int = 256,
        seed: int = 42,
        timeout_s: float = 600.0,
    ) -> Img23dResult:
        assert self.lease_mgr.is_locked, "Img23D ran without GPU lease"
        assert self.llm.active_model is None, "LLM must be stopped before Img23D runs"
        out_dir.mkdir(parents=True, exist_ok=True)
        mesh_path = out_dir / f"raw_{backend}.glb"
        mesh_path.write_text(f"dummy glb {backend}", encoding="utf-8")
        self.calls.append(
            {
                "image_path": image_path,
                "backend": backend,
                "bare_first": bare_first,
                "octree_res": octree_res,
                "stylize_input": stylize_input,
                "out_dir": out_dir,
                "mesh_path": mesh_path,
            }
        )
        return Img23dResult(
            mesh_path=mesh_path,
            backend=backend,
            elapsed_s=0.1,
            peak_vram_mb=2300.0 if backend != "triposr" else 1600.0,
        )


class FakeBlenderSupervisor:
    """Mocked CPU-only BlenderSupervisor with checkpoint & isolated GPU Cycles tracking."""

    def __init__(
        self,
        lease_mgr: TrackingGpuLeaseManager,
        llm: FakeLlmClient,
        qa_sequence: list[dict[str, Any]],
    ) -> None:
        self.lease_mgr = lease_mgr
        self.llm = llm
        self.qa_sequence = list(qa_sequence)
        self.started = False
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.loaded_checkpoints: list[Path] = []
        self.saved_checkpoints: list[Path] = []
        self.fail_on_method: str | None = None
        self.scene_objects_override: list[dict[str, Any]] | None = None
        self.imported_mesh_names: list[str] | None = None
        self.bake_calls: list[dict[str, Any]] = []
        self.albedo_color: tuple[int, int, int] = (128, 140, 155)

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.started = False

    async def save_checkpoint(self, path: Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("blend-checkpoint", encoding="utf-8")
        self.saved_checkpoints.append(p)
        return p

    async def load_checkpoint(self, path: Path) -> None:
        self.loaded_checkpoints.append(Path(path))

    async def run_isolated_cycles_op(
        self,
        blend_path: Path,
        method: str,
        params: dict[str, Any],
        timeout_s: float = 300.0,
    ) -> Any:
        assert self.lease_mgr.is_locked, "Isolated Cycles op ran without GPU lease"
        assert self.llm.active_model is None, "LLM must be stopped before Cycles GPU bake"
        self.bake_calls.append(dict(params))
        out_dir = Path(params["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        albedo = _write_dummy_png(out_dir / "albedo.png", color=self.albedo_color)
        normal = _write_dummy_png(out_dir / "normal.png")
        ao = _write_dummy_png(out_dir / "ao.png")
        return {
            "ok": True,
            "maps": {
                "albedo": str(albedo),
                "normal": str(normal),
                "ao": str(ao),
            },
        }

    async def call(self, method: str, params: dict[str, Any] | None = None, timeout_s: float = 60.0) -> Any:
        params = dict(params or {})
        self.calls.append((method, params))
        if self.fail_on_method == method:
            raise RuntimeError(f"Injected failure in {method}")

        if method == "get_scene_summary":
            objs = (
                self.scene_objects_override
                if self.scene_objects_override is not None
                else [
                    {"name": "Crate", "type": "MESH", "tris": 1200},
                    {"name": "Crate_highpoly", "type": "MESH", "tris": 25000},
                ]
            )
            return {
                "object_count": len(objs),
                "mesh_count": len(objs),
                "objects": objs,
            }
        if method == "import_asset":
            names = self.imported_mesh_names if self.imported_mesh_names is not None else ["Crate"]
            return {"imported_objects": list(names), "mesh_objects": list(names)}
        if method == "validate_qa":
            assert self.qa_sequence, "No QA reports remaining in FakeBlenderSupervisor"
            return self.qa_sequence.pop(0)
        if method == "delight_albedo_cpu":
            out_p = Path(params["out_path"])
            _write_dummy_png(out_p)
            return {"ok": True, "albedo_delighted_path": str(out_p)}
        if method == "render_multiview":
            views_dir = Path(params["out_dir"])
            views = {
                name: str(_write_dummy_png(views_dir / f"{name}.png"))
                for name in ("front", "back", "left", "right", "top", "hero_3q", "wireframe")
            }
            return {"views": views, "engine_used": "BLENDER_EEVEE_NEXT"}
        if method == "export_uv_layout":
            uv_path = Path(params["out_path"])
            _write_dummy_png(uv_path, color=(20, 20, 20))
            return {"uv_layout_path": str(uv_path)}
        if method == "export_asset":
            out_path = Path(params["out_path"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"glTF-binary")
            return {"ok": True, "export_path": str(out_path)}
        return {"ok": True}


@pytest.mark.asyncio
async def test_sequential_gpu_lease_non_overlap_img23d_and_vlm(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="wooden_crate",
        prompt="wooden crate",
        asset_type="prop_hard_surface",
        pipeline_route="img23d",
        target_engine="gltf_opengl",
        poly_budget_tris=12000,
        export_formats=["glb"],
    )
    critique = VisualCritique(passed=True, overall_score=92, summary="Clean silhouette and UVs")

    llm = FakeLlmClient(lease_mgr, responses=[spec, critique])
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[_make_qa_report(score=95.0, passed=True)],
    )

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    img_input = _write_dummy_png(tmp_path / "input.png")
    manifest = await pipeline.run(
        prompt="wooden crate",
        image_path=img_input,
        delight=True,
        skip_vlm=False,
        run_id="run_seq_01",
    )

    assert manifest.status == "completed"
    assert lease_mgr.max_concurrent == 1
    assert lease_mgr.active_count == 0
    assert [owner for owner, action in lease_mgr.history if action == "enter"] == [
        "plan_llm",
        "img23d",
        "cycles_bake",
        "vlm_critique",
    ]
    assert llm.events == [
        "start:coder.gguf",
        "stop:coder.gguf",
        "start:vlm.gguf",
        "stop:vlm.gguf",
    ]
    assert "glb" in manifest.exports


@pytest.mark.asyncio
async def test_stylize_input_pixar_fallback_to_clean_studio(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="kurta_hero",
        prompt="young Indian man in cream kurta",
        asset_type="prop_organic",
        pipeline_route="img23d",
        poly_budget_tris=15000,
        export_formats=["glb"],
    )
    llm = FakeLlmClient(lease_mgr, responses=[spec])
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[_make_qa_report(score=95.0, passed=True)],
    )
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    raw_img = _write_dummy_png(tmp_path / "kurta.jpg")
    manifest = await pipeline.run_img23d(
        image_path=raw_img,
        prompt="young Indian man in cream kurta",
        stylize_input="pixar",
        skip_vlm=True,
        run_id="run_pixar_fallback_01",
    )

    assert manifest.status == "completed"
    # Fallback does not acquire a stylizer GPU lease and forwards clean_studio to Img23D.
    assert [owner for owner, action in lease_mgr.history if action == "enter"] == [
        "plan_llm",
        "img23d",
        "cycles_bake",
    ]
    assert img23d.calls[0]["image_path"] == raw_img
    assert img23d.calls[0]["stylize_input"] == "clean_studio"
    turns = RunStore.resume(cfg.artifacts_dir, "run_pixar_fallback_01").load_turns()
    assert any(
        t.role == "tool" and "clean_studio_fallback" in t.prompt_summary
        for t in turns
    )


@pytest.mark.asyncio
async def test_stylize_input_pixar_external_cmd_routes_stylized_image(tmp_path: Path) -> None:
    import sys

    ext_script = tmp_path / "ext_stylizer.py"
    ext_script.write_text(
        "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                "from PIL import Image",
                "in_p, out_p, prompt_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])",
                "assert in_p.is_file() and prompt_p.is_file()",
                "out_p.parent.mkdir(parents=True, exist_ok=True)",
                "Image.new('RGB', (32, 32), (229, 231, 235)).save(out_p, format='PNG')",
            ]
        ),
        encoding="utf-8",
    )

    cfg = _make_config(tmp_path).model_copy(
        update={
            "stylizer": StylizerConfig(
                pixar_backend="external_cmd",
                external_cmd=f'"{sys.executable}" "{ext_script}" {{input}} {{output}} {{prompt_file}}',
                fallback_to_clean_studio=False,
            )
        }
    )
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="kurta_pixar",
        prompt="young Indian man in cream kurta",
        asset_type="prop_organic",
        pipeline_route="img23d",
        poly_budget_tris=15000,
        export_formats=["glb"],
    )
    llm = FakeLlmClient(lease_mgr, responses=[spec])
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[_make_qa_report(score=95.0, passed=True)],
    )
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    raw_img = _write_dummy_png(tmp_path / "kurta_raw.jpg")
    manifest = await pipeline.run_img23d(
        image_path=raw_img,
        prompt="young Indian man in cream kurta",
        stylize_input="pixar",
        skip_vlm=True,
        run_id="run_pixar_ext_01",
    )

    assert manifest.status == "completed"
    stylized_out = img23d.calls[0]["image_path"]
    assert stylized_out != raw_img
    assert Path(stylized_out).name == "kurta_raw_pixar.png"
    assert Path(stylized_out).is_file()
    # Since external pixar already stylized the image, worker receives stylize_input='none'.
    assert img23d.calls[0]["stylize_input"] == "none"
    base_step = [s for s in manifest.steps if s.stage == "base_gen"][0]
    assert base_step.artifacts.get("stylized_image") == str(stylized_out)
    assert Path(manifest.exports["glb"]).is_file()
    assert (cfg.artifacts_dir / "run_seq_01" / "spec.json").is_file()
    render_calls = [p for m, p in blender.calls if m == "render_multiview"]
    assert render_calls and render_calls[0].get("include_macro") is True


@pytest.mark.asyncio
async def test_model_tier_switching_and_allow_exec_bpy_guard(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="low_tier_crate",
        prompt="wooden crate",
        asset_type="prop_hard_surface",
        pipeline_route="procedural_bpy",
        poly_budget_tris=6000,
        export_formats=["glb"],
    )
    disallowed_exec = AgentAction(
        thought="Try raw bpy script",
        action_type="exec_bpy",
        bpy_code="import bpy; bpy.ops.mesh.primitive_cube_add()",
    )
    allowed_tier1 = AgentAction(
        thought="Use typed Tier-1 primitive instead",
        action_type="tier1_op",
        op_name="create_primitive",
        op_params={"primitive": "cube", "name": "Crate"},
    )
    finish = AgentAction(thought="Base shape complete", action_type="finish")

    llm = FakeLlmClient(
        lease_mgr,
        responses=[spec, disallowed_exec, allowed_tier1, finish],
    )
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[_make_qa_report(score=93.0, passed=True)],
    )
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    manifest = await pipeline.run_generate(
        prompt="wooden crate",
        model_tier="low",
        skip_vlm=True,
        run_id="run_low_01",
    )

    assert manifest.status == "completed"
    assert llm.started_profiles == [("low", "coder"), ("low", "coder")]
    assert all(m != "exec_bpy" for m, _ in blender.calls)
    assert any(m == "create_primitive" for m, _ in blender.calls)

    store = RunStore.resume(cfg.artifacts_dir, "run_low_01")
    turns = store.load_turns()
    assert store.history_path.is_file()
    assert store.summary_path.is_file()
    assert any(
        t.role == "tool" and "Rejected/failed exec_bpy" in t.prompt_summary
        for t in turns
    )
    assert any("_llm_meta" in t.payload for t in turns if t.role == "assistant")


@pytest.mark.asyncio
async def test_bare_first_and_detail_backend_with_scratch_and_conversations(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="bare_chalice",
        prompt="ornate chalice",
        asset_type="prop_hard_surface",
        pipeline_route="img23d",
        poly_budget_tris=12000,
        export_formats=["glb"],
    )
    critique = VisualCritique(passed=True, overall_score=90, summary="Clean geometry and UVs")

    llm = FakeLlmClient(lease_mgr, responses=[spec, critique])
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[_make_qa_report(score=94.0, passed=True)],
    )

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    img_input = _write_dummy_png(tmp_path / "chalice.png")
    manifest = await pipeline.run_img23d(
        image_path=img_input,
        prompt="ornate chalice",
        backend="hunyuan2mini_paint",
        detail_backend="triposr",
        bare_first=True,
        model_tier="high",
        skip_vlm=False,
        run_id="run_detail_01",
    )

    assert manifest.status == "completed"
    assert lease_mgr.max_concurrent == 1
    assert [owner for owner, action in lease_mgr.history if action == "enter"] == [
        "plan_llm",
        "img23d",
        "img23d_detail",
        "cycles_bake",
        "vlm_critique",
    ]
    assert len(img23d.calls) == 2
    assert img23d.calls[0]["backend"] == "hunyuan2mini_paint"
    assert img23d.calls[0]["bare_first"] is True
    assert img23d.calls[1]["backend"] == "triposr"
    assert img23d.calls[1]["bare_first"] is False
    assert str(cfg.scratch_dir / "run_detail_01" / "img23d_raw") in str(img23d.calls[0]["out_dir"])

    import_calls = [p for m, p in blender.calls if m == "import_asset"]
    cleanup_calls = [p for m, p in blender.calls if m == "cleanup_mesh"]
    assert any(m == "clear_scene" for m, _ in blender.calls)
    assert len(import_calls) == 2
    assert import_calls[0].get("clear_scene") is True
    assert import_calls[1].get("clear_scene") is False
    assert all(p.get("apply_default_base_color") is True for p in import_calls)
    assert cleanup_calls and cleanup_calls[0].get("apply_default_base_color") is True

    base_step = [s for s in manifest.steps if s.stage == "base_gen"][0]
    assert "raw_mesh" in base_step.artifacts
    assert "detail_mesh" in base_step.artifacts
    assert (cfg.artifacts_dir / "run_detail_01" / "contact_sheet.png").is_file()
    assert (cfg.conversations_dir / "run_detail_01" / "history.jsonl").is_file()
    assert (cfg.conversations_dir / "run_detail_01" / "summary.md").is_file()


@pytest.mark.asyncio
async def test_character_rigged_protects_face_hero_group(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="hero_knight",
        prompt="knight character",
        asset_type="character_rigged",
        pipeline_route="procedural_bpy",
        poly_budget_tris=12000,
        export_formats=["glb"],
    )
    finish_modeling = AgentAction(thought="Base body complete", action_type="finish")
    llm = FakeLlmClient(lease_mgr, responses=[spec, finish_modeling])
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[_make_qa_report(score=95.0, passed=True)],
    )
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    manifest = await pipeline.run(prompt="knight character", rig=True, skip_vlm=True, run_id="run_char_01")
    assert manifest.status == "completed"
    retopo_calls = [p for m, p in blender.calls if m == "retopo_mesh"]
    lod_calls = [p for m, p in blender.calls if m == "generate_lods"]
    rig_calls = [p for m, p in blender.calls if m == "auto_rig_humanoid"]
    assert retopo_calls and retopo_calls[0].get("protect_vertex_group") == "Face_Hero"
    assert lod_calls and lod_calls[0].get("protect_vertex_group") == "Face_Hero"
    assert len(rig_calls) == 1


@pytest.mark.asyncio
async def test_character_axis_swap_no_unrequested_rig_and_cube_exclusion(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    lease_mgr = TrackingGpuLeaseManager()

    # LLM swaps X and Z dimensions and guesses character_rigged, while user passed rig=False.
    spec = AssetSpec(
        name="standing_hero",
        prompt="standing female warrior character",
        asset_type="character_rigged",
        pipeline_route="img23d",
        dimensions_m=[1.75, 0.45, 0.60],
        poly_budget_tris=12000,
        export_formats=["glb"],
    )
    llm = FakeLlmClient(lease_mgr, responses=[spec])
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[_make_qa_report(score=95.0, passed=True)],
    )
    blender.imported_mesh_names = ["ImportedHero"]
    blender.scene_objects_override = [
        {"name": "Cube", "type": "MESH", "tris": 12},
        {"name": "ImportedHero_LOD1", "type": "MESH", "tris": 600},
        {"name": "ImportedHero_highpoly", "type": "MESH", "tris": 30000},
        {"name": "ImportedHero", "type": "MESH", "tris": 1200},
    ]
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    img_input = _write_dummy_png(tmp_path / "hero.png")
    manifest = await pipeline.run_img23d(
        image_path=img_input,
        prompt="standing female warrior character",
        rig=False,
        skip_vlm=True,
        run_id="run_hero_01",
    )

    assert manifest.status == "completed"
    saved_spec = RunStore.resume(cfg.artifacts_dir, "run_hero_01").load_spec()
    assert saved_spec is not None
    assert saved_spec.dimensions_m == pytest.approx([0.60, 0.45, 1.75])

    norm_calls = [p for m, p in blender.calls if m == "normalize_transform_pivot"]
    assert norm_calls and norm_calls[0].get("target_height_m") == pytest.approx(1.75)

    assert blender.bake_calls
    assert blender.bake_calls[0]["lowpoly_name"] == "ImportedHero"
    assert blender.bake_calls[0]["highpoly_name"] == "ImportedHero_highpoly"
    assert blender.bake_calls[0]["roughness_base"] == pytest.approx(0.72)
    assert blender.bake_calls[0]["metallic_base"] == pytest.approx(0.0)

    mat_calls = [p for m, p in blender.calls if m == "build_pbr_material"]
    assert mat_calls and mat_calls[0].get("material_preset") == "matte_fabric"
    assert mat_calls[0].get("lock_agx") is True

    assert all(m != "auto_rig_humanoid" for m, _ in blender.calls)
    qa_calls = [p for m, p in blender.calls if m == "validate_qa"]
    export_calls = [p for m, p in blender.calls if m == "export_asset"]
    assert qa_calls and qa_calls[0]["check_rigging"] is False
    assert qa_calls[0].get("check_primary_dim_only") is True
    assert qa_calls[0].get("primary_dim_axis") == 2
    assert export_calls and export_calls[0]["include_armature"] is False


@pytest.mark.asyncio
async def test_auto_octree_384_stylize_hotspot_delight_and_low_tier_repair_discipline(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path)
    cfg = cfg.model_copy(update={"max_geo_qa_repairs": 4})
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="male_head_bust",
        prompt="stylized male head bust",
        asset_type="prop_organic",
        pipeline_route="img23d",
        poly_budget_tris=25000,
        export_formats=["glb"],
    )
    premature_finish = AgentAction(thought="Looks good", action_type="finish")
    cleanup_1 = AgentAction(thought="Clean mesh", action_type="tier1_op", op_name="cleanup_mesh")
    duplicate_cleanup = AgentAction(thought="Clean mesh again", action_type="tier1_op", op_name="cleanup_mesh")
    retopo_fix = AgentAction(
        thought="Decimate to budget",
        action_type="tier1_op",
        op_name="retopo_mesh",
        op_params={"mode": "decimate", "target_tris": 25000},
    )

    llm = FakeLlmClient(
        lease_mgr,
        responses=[spec, premature_finish, cleanup_1, duplicate_cleanup, retopo_fix],
    )
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[
            _make_qa_report(score=65.0, passed=False, violations=["triangle_count=60000 > 25000"]),
            _make_qa_report(score=65.0, passed=False, violations=["triangle_count=60000 > 25000"]),
            _make_qa_report(score=96.0, passed=True),
        ],
    )
    # Bright specular albedo (>0.92 luminance) must trigger delight_albedo_cpu even when delight=False.
    blender.albedo_color = (248, 248, 248)
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    img_input = _write_dummy_png(tmp_path / "dev_head_ref.jpg")
    manifest = await pipeline.run_img23d(
        image_path=img_input,
        prompt="stylized male head bust",
        delight=False,
        octree_res="auto",
        stylize_input="clean_studio",
        model_tier="low",
        skip_vlm=True,
        run_id="run_bust_01",
    )

    assert manifest.status == "completed"
    assert img23d.calls[0]["octree_res"] == 384
    assert img23d.calls[0]["stylize_input"] == "clean_studio"
    assert any(m == "delight_albedo_cpu" for m, _ in blender.calls)
    # Premature finish rejected, duplicate cleanup_mesh skipped -> cleanup_mesh ran ONLY once!
    assert sum(1 for m, _ in blender.calls if m == "cleanup_mesh") == 2  # 1 in productionize + 1 in geo_qa
    assert any(m == "retopo_mesh" and p.get("mode") == "decimate" for m, p in blender.calls)

    # Routing table and feedback messages must be injected in geo_qa prompts.
    geo_prompts = [msgs[-1]["content"] for msgs in llm.seen_messages[1:]]
    assert "Violation -> Tier-1 Op routing:" in geo_prompts[0]
    assert "do NOT return finish yet" in geo_prompts[1]
    assert "Do not repeat `cleanup_mesh`" in geo_prompts[3]


@pytest.mark.asyncio
async def test_monotone_qa_rollback_on_regression(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="iron_anvil",
        prompt="iron anvil",
        asset_type="prop_hard_surface",
        pipeline_route="procedural_bpy",
        poly_budget_tris=10000,
        export_formats=["glb"],
    )
    finish_modeling = AgentAction(thought="Base shape complete", action_type="finish")
    bad_repair = AgentAction(
        thought="Try aggressive decimate",
        action_type="tier1_op",
        op_name="cleanup_mesh",
    )
    good_repair = AgentAction(
        thought="Fill holes and recalc normals",
        action_type="exec_bpy",
        bpy_code="import bpy",
    )

    llm = FakeLlmClient(lease_mgr, responses=[spec, finish_modeling, bad_repair, good_repair])
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[
            _make_qa_report(score=72.0, passed=False),  # initial GeoQA
            _make_qa_report(score=50.0, passed=False),  # repair 1 worsens score -> rollback!
            _make_qa_report(score=96.0, passed=True),   # repair 2 passes
        ],
    )
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    manifest = await pipeline.run(
        prompt="iron anvil",
        skip_vlm=True,
        run_id="run_rollback_01",
    )

    assert manifest.status == "completed"
    assert manifest.best_qa_score == pytest.approx(96.0)
    loaded_names = [p.name for p in blender.loaded_checkpoints]
    assert "stage3_productionized.blend" in loaded_names
    assert "stage4_repair_2.blend" in loaded_names
    assert any("rolled back" in (s.notes or "") for s in manifest.steps)
    # Repair 2 LLM prompt must include rollback feedback from repair 1.
    repair2_user_msg = llm.seen_messages[-1][-1]["content"]
    assert "WORSENED score" in repair2_user_msg
    assert "retopo_mesh" in repair2_user_msg


@pytest.mark.asyncio
async def test_resume_recovery_from_last_completed_stage(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="stone_lantern",
        prompt="stone lantern",
        asset_type="prop_hard_surface",
        pipeline_route="img23d",
        poly_budget_tris=15000,
        export_formats=["glb"],
    )

    llm_fail = FakeLlmClient(lease_mgr, responses=[spec])
    img23d_fail = FakeImg23dRunner(lease_mgr, llm_fail, tmp_path / "img_out")
    blender_fail = FakeBlenderSupervisor(lease_mgr, llm_fail, qa_sequence=[])
    blender_fail.fail_on_method = "retopo_mesh"

    pipeline_fail = ProductionPipeline(
        cfg,
        llm_client=llm_fail,  # type: ignore[arg-type]
        blender=blender_fail,  # type: ignore[arg-type]
        img23d=img23d_fail,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    img_input = _write_dummy_png(tmp_path / "lantern.png")
    with pytest.raises(RuntimeError, match="Injected failure in retopo_mesh"):
        await pipeline_fail.run(
            prompt="stone lantern",
            image_path=img_input,
            skip_vlm=True,
            run_id="run_resume_01",
        )

    store_mid = RunStore.resume(cfg.artifacts_dir, "run_resume_01")
    assert store_mid.manifest.status == "failed"
    assert store_mid.manifest.completed_stages == ["plan", "base_gen"]
    assert len(img23d_fail.calls) == 1

    llm_resume = FakeLlmClient(lease_mgr, responses=[])
    img23d_resume = FakeImg23dRunner(lease_mgr, llm_resume, tmp_path / "img_out")
    blender_resume = FakeBlenderSupervisor(
        lease_mgr,
        llm_resume,
        qa_sequence=[_make_qa_report(score=94.0, passed=True)],
    )
    pipeline_resume = ProductionPipeline(
        cfg,
        llm_client=llm_resume,  # type: ignore[arg-type]
        blender=blender_resume,  # type: ignore[arg-type]
        img23d=img23d_resume,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    resumed_manifest = await pipeline_resume.resume_run("run_resume_01", model_tier="low")
    assert resumed_manifest.status == "completed"
    assert len(img23d_resume.calls) == 0
    assert [p.name for p in blender_resume.loaded_checkpoints][0] == "stage2_base.blend"
    assert resumed_manifest.completed_stages == [
        "plan",
        "base_gen",
        "productionize",
        "geo_qa",
        "visual_qa",
        "export",
    ]
    assert "glb" in resumed_manifest.exports


@pytest.mark.asyncio
async def test_visual_qa_repair_and_budget_degraded_status(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    cfg = cfg.model_copy(update={"max_visual_qa_repairs": 1})
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="damaged_helm",
        prompt="knight helmet",
        asset_type="prop_hard_surface",
        pipeline_route="procedural_bpy",
        poly_budget_tris=10000,
        export_formats=["glb"],
    )
    finish_modeling = AgentAction(thought="Done base mesh", action_type="finish")
    critique_fail_1 = VisualCritique(passed=False, overall_score=55, summary="Needs cleaner visor silhouette")
    visual_repair = AgentAction(thought="Adjust visor", action_type="tier1_op", op_name="cleanup_mesh")
    critique_fail_2 = VisualCritique(passed=False, overall_score=65, summary="Still minor artifact")

    llm = FakeLlmClient(
        lease_mgr,
        responses=[spec, finish_modeling, critique_fail_1, visual_repair, critique_fail_2],
    )
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[
            _make_qa_report(score=95.0, passed=True),
            _make_qa_report(score=95.0, passed=True),
        ],
    )
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    manifest = await pipeline.run(prompt="knight helmet", skip_vlm=False, run_id="run_degraded_01")
    assert manifest.status == "degraded"
    assert lease_mgr.max_concurrent == 1
    assert lease_mgr.active_count == 0
    assert [owner for owner, action in lease_mgr.history if action == "enter"] == [
        "plan_llm",
        "base_gen_llm",
        "cycles_bake",
        "vlm_critique",
        "visual_repair_llm",
        "vlm_critique",
    ]
    assert "glb" in manifest.exports


@pytest.mark.asyncio
async def test_stylize_input_pixar_fallback_to_clean_studio(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="kurta_hero",
        prompt="young Indian man in cream kurta",
        asset_type="prop_organic",
        pipeline_route="img23d",
        poly_budget_tris=15000,
        export_formats=["glb"],
    )
    llm = FakeLlmClient(lease_mgr, responses=[spec])
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[_make_qa_report(score=95.0, passed=True)],
    )
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    raw_img = _write_dummy_png(tmp_path / "kurta.jpg")
    manifest = await pipeline.run_img23d(
        image_path=raw_img,
        prompt="young Indian man in cream kurta",
        stylize_input="pixar",
        skip_vlm=True,
        run_id="run_pixar_fallback_01",
    )

    assert manifest.status == "completed"
    # Fallback does not acquire a stylizer GPU lease and forwards clean_studio to Img23D.
    assert [owner for owner, action in lease_mgr.history if action == "enter"] == [
        "plan_llm",
        "img23d",
        "cycles_bake",
    ]
    assert img23d.calls[0]["image_path"] == raw_img
    assert img23d.calls[0]["stylize_input"] == "clean_studio"
    turns = RunStore.resume(cfg.artifacts_dir, "run_pixar_fallback_01").load_turns()
    assert any(
        t.role == "tool" and "clean_studio_fallback" in t.prompt_summary
        for t in turns
    )


@pytest.mark.asyncio
async def test_stylize_input_pixar_external_cmd_routes_stylized_image(tmp_path: Path) -> None:
    import sys

    ext_script = tmp_path / "ext_stylizer.py"
    ext_script.write_text(
        "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                "from PIL import Image",
                "in_p, out_p, prompt_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])",
                "assert in_p.is_file() and prompt_p.is_file()",
                "out_p.parent.mkdir(parents=True, exist_ok=True)",
                "Image.new('RGB', (32, 32), (229, 231, 235)).save(out_p, format='PNG')",
            ]
        ),
        encoding="utf-8",
    )

    cfg = _make_config(tmp_path).model_copy(
        update={
            "stylizer": StylizerConfig(
                pixar_backend="external_cmd",
                external_cmd=f'"{sys.executable}" "{ext_script}" {{input}} {{output}} {{prompt_file}}',
                fallback_to_clean_studio=False,
            )
        }
    )
    lease_mgr = TrackingGpuLeaseManager()

    spec = AssetSpec(
        name="kurta_pixar",
        prompt="young Indian man in cream kurta",
        asset_type="prop_organic",
        pipeline_route="img23d",
        poly_budget_tris=15000,
        export_formats=["glb"],
    )
    llm = FakeLlmClient(lease_mgr, responses=[spec])
    blender = FakeBlenderSupervisor(
        lease_mgr,
        llm,
        qa_sequence=[_make_qa_report(score=95.0, passed=True)],
    )
    img23d = FakeImg23dRunner(lease_mgr, llm, tmp_path / "img_out")

    pipeline = ProductionPipeline(
        cfg,
        llm_client=llm,  # type: ignore[arg-type]
        blender=blender,  # type: ignore[arg-type]
        img23d=img23d,  # type: ignore[arg-type]
        gpu_lease=lease_mgr,
    )

    raw_img = _write_dummy_png(tmp_path / "kurta_raw.jpg")
    manifest = await pipeline.run_img23d(
        image_path=raw_img,
        prompt="young Indian man in cream kurta",
        stylize_input="pixar",
        skip_vlm=True,
        run_id="run_pixar_ext_01",
    )

    assert manifest.status == "completed"
    stylized_out = img23d.calls[0]["image_path"]
    assert stylized_out != raw_img
    assert Path(stylized_out).name == "kurta_raw_pixar.png"
    assert Path(stylized_out).is_file()
    # Since external pixar already stylized the image, worker receives stylize_input='none'.
    assert img23d.calls[0]["stylize_input"] == "none"
    base_step = [s for s in manifest.steps if s.stage == "base_gen"][0]
    assert base_step.artifacts.get("stylized_image") == str(stylized_out)


def test_cli_doctor_and_bench_smoke(tmp_path: Path) -> None:
    toml_path = tmp_path / "harness.toml"
    blender_exe = tmp_path / "blender.exe"
    llama_exe = tmp_path / "llama-server.exe"
    coder = tmp_path / "coder.gguf"
    vlm = tmp_path / "vlm.gguf"
    mmproj = tmp_path / "mmproj.gguf"
    img_py = tmp_path / "python.exe"
    img_repo = tmp_path / "img23d"
    img_repo.mkdir()
    for file_p in (blender_exe, llama_exe, coder, vlm, mmproj, img_py):
        file_p.write_text("stub", encoding="utf-8")

    toml_path.write_text(
        "\n".join(
            [
                f"workspace_dir = '{tmp_path.as_posix()}'",
                f"artifacts_dir = '{(tmp_path / 'artifacts').as_posix()}'",
                f"conversations_dir = '{(tmp_path / 'conversations').as_posix()}'",
                f"scratch_dir = '{(tmp_path / 'scratch').as_posix()}'",
                f"benchmarks_dir = '{(tmp_path / 'benchmarks').as_posix()}'",
                f"blender_exe = '{blender_exe.as_posix()}'",
                f"blender_cfg_dir = '{(tmp_path / 'cfg').as_posix()}'",
                f"llama_server_exe = '{llama_exe.as_posix()}'",
                f"models_dir = '{tmp_path.as_posix()}'",
                f"coder_model = '{coder.as_posix()}'",
                f"vlm_model = '{vlm.as_posix()}'",
                f"vlm_mmproj = '{mmproj.as_posix()}'",
                f"img23d_python = '{img_py.as_posix()}'",
                f"img23d_repo_root = '{img_repo.as_posix()}'",
                "default_model_tier = 'low'",
                "",
                "[models.low]",
                "backend = 'ollama'",
                "model = 'gemma4:e2b'",
                "supports_vision = true",
                "allow_exec_bpy = false",
                "",
                "[models.high]",
                "backend = 'llama_server'",
                f"model = '{coder.as_posix()}'",
                f"vlm_model = '{vlm.as_posix()}'",
                f"vlm_mmproj = '{mmproj.as_posix()}'",
                "supports_vision = true",
                "allow_exec_bpy = true",
            ]
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    with (
        patch("harness.cli.query_vram_mb", return_value=(6144, 500, 5644)),
        patch("harness.cli.query_system_ram_mb", return_value=(32768, 24000)),
    ):
        doc_res = runner.invoke(cli_app, ["doctor", "--config", str(toml_path)])

    assert doc_res.exit_code == 0, doc_res.output
    assert "Harness Environment Doctor" in doc_res.output
    assert "5644 MB free" in doc_res.output
    assert "Model Tier: low" in doc_res.output
    assert "Model Tier: high" in doc_res.output
    assert "Stylizer" in doc_res.output
    assert "Conversations" in doc_res.output

    fake_report = BenchmarkReport(
        schema_version=SCHEMA_VERSION,
        bench_id="bench_low_test",
        model_tier="low",
        cases=[
            BenchmarkCaseResult(
                schema_version=SCHEMA_VERSION,
                case_id="bench_01_procedural_crate",
                run_id="run_b1",
                model_tier="low",
                model_id="gemma4:e2b",
                passed=True,
                qa_score=92.5,
                active_elapsed_s=1.25,
                cooldown_wait_s=0.0,
                peak_vram_mb=2400,
                peak_gpu_temp_c=60,
            )
        ],
        pass_rate=1.0,
        avg_qa_score=92.5,
        total_active_s=1.25,
        total_cooldown_s=0.0,
    )
    with patch("harness.cli.BenchmarkRunner.run", new=AsyncMock(return_value=fake_report)) as mock_run:
        bench_res = runner.invoke(
            cli_app,
            [
                "bench",
                "--config",
                str(toml_path),
                "--model-tier",
                "low",
                "--case",
                "bench_01_procedural_crate",
                "--skip-vlm",
            ],
        )

    assert bench_res.exit_code == 0, bench_res.output
    assert "bench_low_test" in bench_res.output
    assert "92.5" in bench_res.output
    mock_run.assert_awaited_once()
