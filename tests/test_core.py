"""Unit tests for harness.config, harness.schemas, harness.gpu_lease, and harness.artifacts."""

from __future__ import annotations

import asyncio
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from harness.artifacts import RunStore
from harness.config import HarnessConfig, ModelProfile, StylizerConfig, load_config
from harness.gpu_lease import (
    GpuLeaseManager,
    Win32JobObject,
    query_gpu_temp_c,
    query_system_ram_mb,
)
from harness.schemas import (
    SCHEMA_VERSION,
    AgentAction,
    AssetSpec,
    BenchmarkCaseResult,
    BenchmarkCaseSpec,
    BenchmarkReport,
    ConversationTurn,
    Img23dRequest,
    QaReport,
    StylizerRequest,
    StylizerResult,
    VisualCritique,
    flatten_json_schema,
)


def _walk_schema(node: Any):
    if isinstance(node, dict):
        yield node
        for val in node.values():
            yield from _walk_schema(val)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_schema(item)


class TestFlattenJsonSchema:
    @pytest.mark.parametrize(
        "model_cls",
        [
            AssetSpec,
            QaReport,
            VisualCritique,
            AgentAction,
            Img23dRequest,
            StylizerRequest,
            StylizerResult,
            ConversationTurn,
            BenchmarkCaseSpec,
            BenchmarkCaseResult,
            BenchmarkReport,
        ],
    )
    def test_no_refs_or_defs_and_schema_version(self, model_cls: type) -> None:
        schema = flatten_json_schema(model_cls)
        assert "$defs" not in schema
        assert "definitions" not in schema
        assert "schema_version" in schema["properties"]
        ver_prop = schema["properties"]["schema_version"]
        assert ver_prop.get("const") == SCHEMA_VERSION or ver_prop.get("default") == SCHEMA_VERSION

        for node in _walk_schema(schema):
            assert "$ref" not in node, f"Found unflattened $ref in {node}"
            assert "$defs" not in node
            assert "definitions" not in node

    def test_img23d_request_stylize_input_schema(self) -> None:
        schema = flatten_json_schema(Img23dRequest)
        assert schema["additionalProperties"] is False
        stylize_prop = schema["properties"]["stylize_input"]
        assert stylize_prop["enum"] == ["none", "clean_studio", "pixar"]
        assert stylize_prop["default"] == "none"

        req = Img23dRequest(image_path=Path("in.png"), out_dir=Path("out"))
        assert req.schema_version == SCHEMA_VERSION
        assert req.stylize_input == "none"

        s_req = StylizerRequest(image_path="in.png", out_dir="out", mode="pixar")
        assert s_req.schema_version == SCHEMA_VERSION
        assert s_req.bg_hex == "#E5E7EB"
        s_res = StylizerResult(output_image_path="out.png", mode="pixar", backend="external_cmd")
        assert s_res.schema_version == SCHEMA_VERSION

    def test_strict_additional_properties_and_open_dict_preserved(self) -> None:
        action_schema = flatten_json_schema(AgentAction)
        assert action_schema["additionalProperties"] is False

        props = action_schema["properties"]
        # op_params: dict[str, Any] must remain open for arbitrary op kwargs.
        assert props["op_params"]["type"] == "object"
        assert props["op_params"]["additionalProperties"] is True

        # op_name: str | None should collapse cleanly to ["string", "null"].
        assert props["op_name"]["type"] == ["string", "null"]

    def test_nested_models_and_nullable_submodel(self) -> None:
        qa_schema = flatten_json_schema(QaReport)
        assert qa_schema["additionalProperties"] is False

        topo_schema = qa_schema["properties"]["topology"]
        assert topo_schema["type"] == "object"
        assert topo_schema["additionalProperties"] is False
        assert "triangle_count" in topo_schema["properties"]

        rigging_schema = qa_schema["properties"]["rigging"]
        assert "anyOf" in rigging_schema
        non_null_branches = [
            b for b in rigging_schema["anyOf"] if b.get("type") != "null"
        ]
        assert len(non_null_branches) == 1
        assert non_null_branches[0]["type"] == "object"
        assert non_null_branches[0]["additionalProperties"] is False
        assert "bone_count" in non_null_branches[0]["properties"]


class TestHarnessConfig:
    def test_load_toml_and_env_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        toml_path = tmp_path / "harness.toml"
        toml_path.write_text(
            "\n".join(
                [
                    'workspace_dir = "F:/custom/ws"',
                    'artifacts_dir = "F:/custom/artifacts"',
                    "vram_budget_mb = 5100",
                    'default_engine = "unity"',
                    'ollama_url = "http://127.0.0.1:11434"',
                ]
            ),
            encoding="utf-8",
        )

        monkeypatch.setenv("HARNESS_VRAM_BUDGET_MB", "4800")
        monkeypatch.setenv("HARNESS_DEFAULT_ENGINE", "unreal_dx")
        monkeypatch.setenv("HARNESS_OLLAMA_URL", "null")

        cfg = load_config(toml_path)
        assert isinstance(cfg, HarnessConfig)
        assert cfg.workspace_dir == Path("F:/custom/ws")
        assert cfg.artifacts_dir == Path("F:/custom/artifacts")
        assert cfg.vram_budget_mb == 4800
        assert cfg.default_engine == "unreal_dx"
        assert cfg.ollama_url is None

    def test_missing_explicit_config_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "does_not_exist.toml")

    def test_model_profile_resolution_and_legacy_fallback(self, tmp_path: Path) -> None:
        # Empty models dict falls back cleanly to legacy coder_model / vlm_model.
        legacy_cfg = HarnessConfig()
        fallback = legacy_cfg.resolve_model_profile()
        assert isinstance(fallback, ModelProfile)
        assert fallback.name == "low"
        assert fallback.backend == "llama_server"
        assert fallback.model == str(legacy_cfg.coder_model)
        assert fallback.vlm_model == str(legacy_cfg.vlm_model)
        assert fallback.allow_exec_bpy is True

        toml_path = tmp_path / "harness_profiles.toml"
        toml_path.write_text(
            "\n".join(
                [
                    'default_model_tier = "low"',
                    'conversations_dir = "F:/ws/conversations"',
                    'scratch_dir = "F:/ws/scratch"',
                    'benchmarks_dir = "F:/ws/benchmarks"',
                    "[models.low]",
                    'backend = "ollama"',
                    'model = "gemma4:e2b"',
                    'vlm_model = "gemma4:e2b"',
                    "supports_vision = true",
                    "ctx_size = 4096",
                    "ngl = 99",
                    "min_free_vram_mb = 2800",
                    "allow_exec_bpy = false",
                    "[models.high]",
                    'backend = "llama_server"',
                    'model = "F:/models/gguf/coder.gguf"',
                    'vlm_model = "F:/models/gguf/vlm.gguf"',
                    'vlm_mmproj = "F:/models/gguf/mmproj.gguf"',
                    "ctx_size = 8192",
                    "ngl = 26",
                    "min_free_vram_mb = 4400",
                    "allow_exec_bpy = true",
                ]
            ),
            encoding="utf-8",
        )
        cfg = load_config(toml_path)
        assert cfg.conversations_dir == Path("F:/ws/conversations")
        assert cfg.scratch_dir == Path("F:/ws/scratch")
        assert cfg.benchmarks_dir == Path("F:/ws/benchmarks")

        low = cfg.resolve_model_profile()
        assert low.name == "low"
        assert low.backend == "ollama"
        assert low.model == "gemma4:e2b"
        assert low.allow_exec_bpy is False

        high = cfg.resolve_model_profile("high")
        assert high.name == "high"
        assert high.backend == "llama_server"
        assert high.ctx_size == 8192
        assert high.allow_exec_bpy is True

        with pytest.raises(KeyError):
            cfg.resolve_model_profile("ultra")

    def test_stylizer_config_toml_loading(self, tmp_path: Path) -> None:
        default_cfg = HarnessConfig()
        assert isinstance(default_cfg.stylizer, StylizerConfig)
        assert default_cfg.stylizer.pixar_backend == "external_cmd"
        assert default_cfg.stylizer.fallback_to_clean_studio is True
        assert default_cfg.stylizer.min_free_vram_mb == 3800

        toml_path = tmp_path / "harness_stylizer.toml"
        toml_path.write_text(
            "\n".join(
                [
                    "[stylizer]",
                    'pixar_backend = "local_diffusers"',
                    'external_cmd = "python stylize.py --in {input} --out {output}"',
                    'local_model_dir = "F:/models/stylizer/pixar"',
                    "fallback_to_clean_studio = false",
                    "min_free_vram_mb = 4100",
                ]
            ),
            encoding="utf-8",
        )
        cfg = load_config(toml_path)
        assert cfg.stylizer.pixar_backend == "local_diffusers"
        assert cfg.stylizer.external_cmd == "python stylize.py --in {input} --out {output}"
        assert cfg.stylizer.local_model_dir == Path("F:/models/stylizer/pixar")
        assert cfg.stylizer.fallback_to_clean_studio is False
        assert cfg.stylizer.min_free_vram_mb == 4100


class TestRunStore:
    def test_checkpoint_monotone_rollback_and_resume(self, tmp_path: Path) -> None:
        spec = AssetSpec(
            name="sci_fi_crate",
            prompt="A weathered sci-fi metal storage crate",
            asset_type="prop_hard_surface",
            pipeline_route="procedural_bpy",
            dimensions_m=[1.2, 0.8, 0.6],
        )

        store = RunStore.create(tmp_path, run_id="run_001", spec=spec)
        assert store.manifest_path.is_file()
        assert store.spec_path.is_file()

        idx1, step1 = store.next_step_dir("plan_asset")
        assert idx1 == 1
        assert step1.name == "step_001_plan_asset"
        store.mark_stage_completed("plan_asset")

        ckpt1 = store.checkpoint_path("base_v1")
        ckpt1.write_text("blend1", encoding="utf-8")
        assert store.record_qa(72.5, ckpt1) is True
        assert store.best_blend_path == ckpt1
        assert store.manifest.best_qa_score == 72.5

        ckpt2 = store.checkpoint_path("repair_v2")
        ckpt2.write_text("blend2", encoding="utf-8")
        assert store.record_qa(89.0, ckpt2) is True
        assert store.best_blend_path == ckpt2
        assert store.manifest.best_qa_score == 89.0

        # Regression must NOT overwrite best_blend_path / best_qa_score.
        ckpt3 = store.checkpoint_path("repair_v3_bad")
        ckpt3.write_text("blend3", encoding="utf-8")
        assert store.record_qa(64.0, ckpt3) is False
        assert store.best_blend_path == ckpt2
        assert store.manifest.best_qa_score == 89.0
        assert store.latest_blend_path == ckpt3

        # Equal score should also return False (not strictly better).
        ckpt4 = store.checkpoint_path("repair_v4_tie")
        assert store.record_qa(89.0, ckpt4) is False
        assert store.best_blend_path == ckpt2

        store.finalize(status="completed", exports={"glb": str(tmp_path / "out.glb")})

        resumed = RunStore.resume(tmp_path, "run_001")
        assert resumed.manifest.status == "completed"
        assert resumed.manifest.completed_stages == ["plan_asset"]
        assert resumed.manifest.step_counter == 1
        assert resumed.best_blend_path == ckpt2
        assert resumed.manifest.best_qa_score == 89.0
        assert resumed.spec is not None
        assert resumed.spec.name == "sci_fi_crate"

    def test_conversations_and_scratch_persistence_with_resume(
        self, tmp_path: Path
    ) -> None:
        artifacts_root = tmp_path / "artifacts"
        conversations_root = tmp_path / "conversations"
        scratch_root = tmp_path / "scratch"

        store = RunStore.create(
            artifacts_root,
            run_id="run_conv_01",
            conversations_dir=conversations_root,
            scratch_dir=scratch_root,
        )
        assert store.conversations_dir == conversations_root / "run_conv_01"
        assert store.scratch_dir == scratch_root / "run_conv_01"
        assert store.renders_dir.is_dir()
        assert store.img23d_raw_dir.is_dir()
        assert store.tmp_scripts_dir.is_dir()
        assert store.textures_dir.is_dir()
        assert store.history_path.is_file()

        t1 = store.append_turn(
            ConversationTurn(
                stage="plan",
                role="assistant",
                model_tier="low",
                model_id="gemma4:e2b",
                prompt_summary="Planned wooden_crate",
                payload={"name": "wooden_crate"},
                elapsed_s=1.25,
            )
        )
        t2 = store.append_turn(
            ConversationTurn(
                stage="geo_qa",
                role="qa",
                prompt_summary="Initial QA check",
                qa_score_before=75.0,
                qa_score_after=98.0,
                vram_peak_mb=2400,
                elapsed_s=0.4,
            )
        )
        assert t1.turn_index == 1
        assert t2.turn_index == 2

        summary_path = store.write_summary_md()
        assert summary_path.is_file()
        summary_text = summary_path.read_text(encoding="utf-8")
        assert "gemma4:e2b" in summary_text
        assert "75.0 -> 98.0" in summary_text

        # Resume without passing conversations_dir/scratch_dir explicitly.
        resumed = RunStore.resume(artifacts_root, "run_conv_01")
        assert resumed.conversations_dir == conversations_root / "run_conv_01"
        assert resumed.scratch_dir == scratch_root / "run_conv_01"
        loaded_turns = resumed.load_turns()
        assert [t.turn_index for t in loaded_turns] == [1, 2]
        assert loaded_turns[0].model_id == "gemma4:e2b"

        t3 = resumed.append_turn(
            ConversationTurn(
                stage="export",
                role="tool",
                prompt_summary="Exported glb",
            )
        )
        assert t3.turn_index == 3


class TestWin32JobObject:
    @pytest.mark.skipif(sys.platform != "win32", reason="Win32 Job Object test")
    def test_job_object_kills_assigned_subprocess_on_close(self) -> None:
        proc = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        job = Win32JobObject()
        try:
            assert job.is_open
            job.assign_pid(proc.pid)
            assert proc.poll() is None
        finally:
            job.close()

        # Idempotent second close must be a safe no-op.
        job.close()
        assert not job.is_open

        ret = proc.wait(timeout=3.0)
        assert ret is not None


class TestGpuLeaseManager:
    async def test_exclusive_serialization_and_reclaim_polling(self) -> None:
        vram_readings = iter(
            [
                (6144, 3000, 3144),  # Below 4400 -> triggers on_reclaim
                (6144, 1200, 4944),  # Reclaimed!
                (6144, 1200, 4944),  # Second consumer
            ]
        )
        reclaim_called = 0

        def fake_vram() -> tuple[int, int, int]:
            return next(vram_readings)

        async def on_reclaim() -> None:
            nonlocal reclaim_called
            reclaim_called += 1

        mgr = GpuLeaseManager(
            vram_query_fn=fake_vram,
            poll_interval_s=0.01,
            temp_query_fn=lambda: 60,
        )
        events: list[str] = []

        async def worker_a() -> None:
            async with mgr.acquire(
                "llm", min_free_vram_mb=4400, timeout_s=1.0, on_reclaim=on_reclaim
            ) as lease:
                assert lease.owner == "llm"
                assert lease.vram_free_mb == 4944
                assert mgr.current_owner == "llm"
                events.append("a_start")
                await asyncio.sleep(0.05)
                events.append("a_end")

        async def worker_b() -> None:
            await asyncio.sleep(0.01)
            lease = await mgr.acquire("img23d", min_free_vram_mb=4000, timeout_s=1.0)
            try:
                assert mgr.current_owner == "img23d"
                events.append("b_start")
                await asyncio.sleep(0.01)
                events.append("b_end")
            finally:
                lease.release()

        await asyncio.gather(worker_a(), worker_b())

        assert reclaim_called == 1
        assert events == ["a_start", "a_end", "b_start", "b_end"]
        assert not mgr.is_locked
        assert mgr.current_owner is None

    async def test_timeout_releases_lock_cleanly(self) -> None:
        mgr = GpuLeaseManager(
            vram_query_fn=lambda: (6144, 5000, 1144),
            poll_interval_s=0.01,
        )
        with pytest.raises(TimeoutError):
            async with mgr.acquire("vlm", min_free_vram_mb=4400, timeout_s=0.04):
                pass

        assert not mgr.is_locked
        assert mgr.current_owner is None

    async def test_thermal_cooldown_hysteresis_and_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Verify query_gpu_temp_c parses nvidia-smi output and handles failure cleanly.
        monkeypatch.setattr(
            "harness.gpu_lease._run_nvidia_smi_query", lambda fields: ["73"]
        )
        assert query_gpu_temp_c() == 73

        def _raise_err(fields: str) -> list[str]:
            raise RuntimeError("no gpu")

        monkeypatch.setattr("harness.gpu_lease._run_nvidia_smi_query", _raise_err)
        assert query_gpu_temp_c() is None

        # Hysteresis: 85C (>82C) -> 74C (still >68C cooldown target) -> 67C (granted).
        temps = iter([85, 74, 67])
        mgr = GpuLeaseManager(
            vram_query_fn=lambda: (6144, 500, 5644),
            temp_query_fn=lambda: next(temps),
            poll_interval_s=0.01,
        )
        async with mgr.acquire(
            "img23d",
            min_free_vram_mb=4000,
            timeout_s=1.0,
            max_temp_c=82,
            cooldown_target_c=68,
        ) as lease:
            assert lease.gpu_temp_c == 67

        # Timeout while overheating must release the lock cleanly.
        hot_mgr = GpuLeaseManager(
            vram_query_fn=lambda: (6144, 500, 5644),
            temp_query_fn=lambda: 88,
            poll_interval_s=0.01,
        )
        with pytest.raises(TimeoutError, match="cooldown"):
            async with hot_mgr.acquire(
                "cycles",
                min_free_vram_mb=4000,
                timeout_s=0.04,
                max_temp_c=82,
                cooldown_target_c=68,
            ):
                pass
        assert not hot_mgr.is_locked
        assert hot_mgr.current_owner is None

    def test_query_system_ram_mb(self) -> None:
        total_mb, free_mb = query_system_ram_mb()
        assert total_mb > 0
        assert 0 < free_mb <= total_mb
