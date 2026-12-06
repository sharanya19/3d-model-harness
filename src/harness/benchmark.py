"""Minimal expandable 3-case evaluation benchmark suite for the 3D asset harness."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import time
import tomllib
from typing import Any, Callable, Iterator
import uuid

from harness.artifacts import RunManifest, RunStore
from harness.blender.supervisor import BlenderSupervisor
from harness.config import HarnessConfig, ModelProfile
from harness.gpu_lease import GpuLeaseManager, query_gpu_temp_c, query_vram_mb
from harness.pipeline import ProductionPipeline
from harness.schemas import (
    SCHEMA_VERSION,
    AssetSpec,
    BenchmarkCaseResult,
    BenchmarkCaseSpec,
    BenchmarkReport,
)


DEFECTIVE_CUBE_BPY_CODE = """\
import bpy
import bmesh

obj = bpy.data.objects["defective_cube"]
obj.scale = (1.5, 0.8, 1.2)
mesh = obj.data
while len(mesh.uv_layers) > 0:
    mesh.uv_layers.remove(mesh.uv_layers[0])

bm = bmesh.new()
bm.from_mesh(mesh)
bm.faces.ensure_lookup_table()
if len(bm.faces) > 0:
    bm.faces[0].normal_flip()
if len(bm.faces) > 1:
    bm.faces[1].normal_flip()
bm.verts.new((2.5, 2.5, 2.5))
bm.verts.new((-2.5, -2.5, 2.5))
bm.to_mesh(mesh)
bm.free()
mesh.update()
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _escape_md_cell(text: str) -> str:
    return text.replace("\n", " ").replace("|", "\\|")


def _invoke_factory(factory: Callable[..., Any], config: HarnessConfig) -> Any:
    """Invoke a 0-arg or 1-arg `(config)` factory callable."""
    try:
        sig = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(config)

    params = list(sig.parameters.values())
    if not params:
        return factory()
    has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    has_pos = any(
        p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        for p in params
    )
    if has_var_pos or has_pos:
        return factory(config)
    return factory()


async def _call_with_supported_kwargs(
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Call an async/sync method passing only keyword args accepted by its signature."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        filtered = kwargs
    else:
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if accepts_var_kw:
            filtered = kwargs
        else:
            filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}

    result = fn(*args, **filtered)
    if inspect.isawaitable(result):
        return await result
    return result


def load_benchmark_cases(cases_path: Path) -> list[BenchmarkCaseSpec]:
    """Load and validate ``BenchmarkCaseSpec`` entries from ``benchmarks/cases.toml``."""
    path = Path(cases_path)
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark cases file not found: {path}")

    with path.open("rb") as fh:
        raw = tomllib.load(fh)

    raw_cases = raw.get("cases")
    specs: list[BenchmarkCaseSpec] = []

    if isinstance(raw_cases, list):
        for item in raw_cases:
            if not isinstance(item, dict):
                raise ValueError(f"Invalid benchmark case entry: {item!r}")
            specs.append(BenchmarkCaseSpec.model_validate(item))
    elif isinstance(raw_cases, dict):
        for case_id, item in raw_cases.items():
            if not isinstance(item, dict):
                raise ValueError(f"Invalid benchmark case entry for {case_id!r}")
            entry = dict(item)
            entry.setdefault("case_id", str(case_id))
            specs.append(BenchmarkCaseSpec.model_validate(entry))
    else:
        for key, item in raw.items():
            if key == "schema_version":
                continue
            if isinstance(item, dict):
                entry = dict(item)
                entry.setdefault("case_id", str(key))
                specs.append(BenchmarkCaseSpec.model_validate(entry))

    if not specs:
        raise ValueError(f"No benchmark cases defined in {path}")
    return specs


def render_benchmark_markdown(report: BenchmarkReport) -> str:
    """Render a Markdown comparison scoreboard for a ``BenchmarkReport``."""
    passed_count = sum(1 for c in report.cases if c.passed)
    total_count = len(report.cases)
    lines = [
        f"# Benchmark Report: `{report.bench_id}`",
        "",
        f"- **Schema Version:** `{report.schema_version}`",
        f"- **Timestamp (UTC):** `{report.timestamp_utc}`",
        f"- **Model Tier:** `{report.model_tier}`",
        f"- **Pass Rate:** `{report.pass_rate * 100:.1f}%` ({passed_count}/{total_count})",
        f"- **Average QA Score:** `{report.avg_qa_score:.2f}` / 100",
        f"- **Total Active Time:** `{report.total_active_s:.2f}s`",
        f"- **Total Cooldown Wait:** `{report.total_cooldown_s:.2f}s`",
        "",
        "## Case Results",
        "",
        (
            "| Case ID | Run ID | Model | Passed | QA Score | VLM Score | "
            "Repairs | Rollbacks | Active (s) | Cooldown (s) | Peak VRAM (MB) | "
            "Peak Temp (C) | Output / Error |"
        ),
        (
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"
        ),
    ]

    if not report.cases:
        lines.append("| _none_ | - | - | - | - | - | - | - | - | - | - | - | - |")
    else:
        for c in report.cases:
            vlm_display = str(c.vlm_score) if c.vlm_score is not None else "-"
            temp_display = (
                f"{c.peak_gpu_temp_c}" if c.peak_gpu_temp_c is not None else "-"
            )
            passed_display = "PASS" if c.passed else "FAIL"
            detail = c.error or c.export_path or "-"
            lines.append(
                f"| `{_escape_md_cell(c.case_id)}` | `{_escape_md_cell(c.run_id or '-')}` | "
                f"`{_escape_md_cell(c.model_id or '-')}` | {passed_display} | "
                f"{c.qa_score:.1f} | {vlm_display} | {c.repair_attempts} | "
                f"{c.rollbacks} | {c.active_elapsed_s:.2f} | {c.cooldown_wait_s:.2f} | "
                f"{c.peak_vram_mb} | {temp_display} | `{_escape_md_cell(detail)}` |"
            )

    return "\n".join(lines) + "\n"


class _CaseTelemetryCollector:
    """Collects VRAM, GPU temperature, and cooldown wait telemetry during one case."""

    def __init__(self, gpu_lease: Any | None = None) -> None:
        self.gpu_lease = gpu_lease
        self.peak_vram_mb: int = 0
        self.peak_gpu_temp_c: int | None = None
        self.cooldown_wait_s: float = 0.0

    def record_vram(self, vram_mb: int | float | None) -> None:
        if vram_mb is None:
            return
        self.peak_vram_mb = max(self.peak_vram_mb, int(round(float(vram_mb))))

    def record_temp(self, temp_c: int | float | None) -> None:
        if temp_c is None:
            return
        val = int(round(float(temp_c)))
        if self.peak_gpu_temp_c is None or val > self.peak_gpu_temp_c:
            self.peak_gpu_temp_c = val

    def probe_system_gpu(self) -> None:
        """Probe GPU metrics safely via the lease's probe hooks or nvidia-smi."""
        if isinstance(self.gpu_lease, GpuLeaseManager):
            vram_fn = self.gpu_lease._vram_query_fn
            temp_fn = self.gpu_lease._temp_query_fn
            if vram_fn is not None:
                with suppress(Exception):
                    _total, used, _free = vram_fn()
                    self.record_vram(used)
            if temp_fn is not None:
                with suppress(Exception):
                    self.record_temp(temp_fn())
            if vram_fn is not None or temp_fn is not None:
                return

        with suppress(Exception):
            _total, used, _free = query_vram_mb()
            self.record_vram(used)
        with suppress(Exception):
            self.record_temp(query_gpu_temp_c())

    @contextmanager
    def observe(self) -> Iterator[None]:
        """Instrument ``gpu_lease.acquire`` (and ``_probe_temp``) for the duration of a case."""
        lease_mgr = self.gpu_lease
        if lease_mgr is None or not callable(getattr(lease_mgr, "acquire", None)):
            self.probe_system_gpu()
            try:
                yield
            finally:
                self.probe_system_gpu()
            return

        orig_acquire = lease_mgr.acquire
        orig_probe_temp = getattr(lease_mgr, "_probe_temp", None)
        collector = self
        saw_overheat = False

        def _record_lease(lease: Any) -> None:
            collector.record_vram(getattr(lease, "vram_used_mb", None))
            collector.record_temp(getattr(lease, "gpu_temp_c", None))

        class _TrackedPendingLease:
            def __init__(self, inner: Any, max_temp_c: int | None) -> None:
                self._inner = inner
                self._max_temp_c = max_temp_c

            def __await__(self) -> Any:
                async def _await_inner() -> Any:
                    nonlocal saw_overheat
                    t0 = time.monotonic()
                    lease = await self._inner
                    dt = time.monotonic() - t0
                    _record_lease(lease)
                    if saw_overheat:
                        collector.cooldown_wait_s += dt
                        saw_overheat = False
                    return lease

                return _await_inner().__await__()

            async def __aenter__(self) -> Any:
                nonlocal saw_overheat
                t0 = time.monotonic()
                lease = await self._inner.__aenter__()
                dt = time.monotonic() - t0
                _record_lease(lease)
                if saw_overheat:
                    collector.cooldown_wait_s += dt
                    saw_overheat = False
                return lease

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
                return await self._inner.__aexit__(exc_type, exc, tb)

        def _wrapped_acquire(*args: Any, **kwargs: Any) -> Any:
            nonlocal saw_overheat
            max_temp_c = kwargs.get("max_temp_c", 82)
            if callable(orig_probe_temp):

                async def _check_overheat_probe() -> int | None:
                    nonlocal saw_overheat
                    temp_val = await orig_probe_temp()
                    collector.record_temp(temp_val)
                    if (
                        max_temp_c is not None
                        and temp_val is not None
                        and temp_val > max_temp_c
                    ):
                        saw_overheat = True
                    return temp_val

                lease_mgr._probe_temp = _check_overheat_probe

            pending = orig_acquire(*args, **kwargs)
            return _TrackedPendingLease(pending, max_temp_c)

        lease_mgr.acquire = _wrapped_acquire
        try:
            yield
        finally:
            lease_mgr.acquire = orig_acquire
            if orig_probe_temp is not None:
                lease_mgr._probe_temp = orig_probe_temp
            if self.peak_vram_mb == 0 or self.peak_gpu_temp_c is None:
                self.probe_system_gpu()


class BenchmarkRunner:
    """Runs the sequential 3-case benchmark suite and writes JSON + Markdown reports."""

    def __init__(
        self,
        config: HarnessConfig,
        pipeline_factory: Callable[..., Any] | None = None,
        blender_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.config = config
        self._pipeline_factory = pipeline_factory
        self._blender_factory = blender_factory

    def _make_pipeline(self) -> Any:
        if self._pipeline_factory is not None:
            return _invoke_factory(self._pipeline_factory, self.config)
        return ProductionPipeline(self.config)

    def _make_blender(self) -> Any:
        if self._blender_factory is not None:
            return _invoke_factory(self._blender_factory, self.config)
        return BlenderSupervisor(self.config, cpu_only=True)

    def _create_run_store(
        self,
        *,
        run_id: str,
        spec: AssetSpec | None = None,
    ) -> RunStore:
        return RunStore.create(
            self.config.artifacts_dir,
            run_id=run_id,
            spec=spec,
            conversations_dir=self.config.conversations_dir,
            scratch_dir=self.config.scratch_dir,
        )

    def _load_existing_store(self, run_id: str) -> RunStore | None:
        manifest_path = Path(self.config.artifacts_dir) / run_id / "manifest.json"
        if not manifest_path.is_file():
            return None
        return RunStore.resume(
            self.config.artifacts_dir,
            run_id=run_id,
            conversations_dir=self.config.conversations_dir,
            scratch_dir=self.config.scratch_dir,
        )

    async def run(
        self,
        model_tier: str | None = None,
        case_ids: list[str] | None = None,
        img23d_backend_override: str | None = None,
        skip_vlm: bool | None = None,
        cases_path: Path | None = None,
    ) -> BenchmarkReport:
        """Execute selected benchmark cases strictly sequentially and persist reports."""
        effective_tier = model_tier or self.config.default_model_tier
        profile = self.config.resolve_model_profile(effective_tier)
        resolved_cases_path = (
            Path(cases_path)
            if cases_path is not None
            else Path(self.config.benchmarks_dir) / "cases.toml"
        )
        all_cases = load_benchmark_cases(resolved_cases_path)

        if case_ids:
            by_id = {c.case_id: c for c in all_cases}
            missing = [cid for cid in case_ids if cid not in by_id]
            if missing:
                raise ValueError(f"Unknown benchmark case ID(s): {missing}")
            selected_cases = [by_id[cid] for cid in case_ids]
        else:
            selected_cases = all_cases

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        bench_id = f"bench_{effective_tier}_{stamp}_{uuid.uuid4().hex[:6]}"

        results: list[BenchmarkCaseResult] = []
        # Strictly sequential execution — never launch cases concurrently on 6 GB VRAM.
        for case in selected_cases:
            case_result = await self._run_single_case(
                bench_id=bench_id,
                case=case,
                effective_tier=effective_tier,
                profile=profile,
                img23d_backend_override=img23d_backend_override,
                skip_vlm_override=skip_vlm,
            )
            results.append(case_result)

        total_cases = len(results)
        pass_rate = (
            round(sum(1 for r in results if r.passed) / total_cases, 4)
            if total_cases
            else 0.0
        )
        avg_qa_score = (
            round(sum(r.qa_score for r in results) / total_cases, 2)
            if total_cases
            else 0.0
        )
        total_active_s = round(sum(r.active_elapsed_s for r in results), 3)
        total_cooldown_s = round(sum(r.cooldown_wait_s for r in results), 3)

        report = BenchmarkReport(
            schema_version=SCHEMA_VERSION,
            bench_id=bench_id,
            timestamp_utc=_utc_now_iso(),
            model_tier=effective_tier,
            cases=results,
            pass_rate=pass_rate,
            avg_qa_score=avg_qa_score,
            total_active_s=total_active_s,
            total_cooldown_s=total_cooldown_s,
        )

        results_dir = Path(self.config.benchmarks_dir) / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / f"{bench_id}.json").write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )
        (results_dir / f"{bench_id}.md").write_text(
            render_benchmark_markdown(report),
            encoding="utf-8",
        )
        return report

    async def _run_single_case(
        self,
        *,
        bench_id: str,
        case: BenchmarkCaseSpec,
        effective_tier: str,
        profile: ModelProfile,
        img23d_backend_override: str | None,
        skip_vlm_override: bool | None,
    ) -> BenchmarkCaseResult:
        run_id = f"{bench_id}_{case.case_id}"
        effective_skip_vlm = (
            case.skip_vlm if skip_vlm_override is None else skip_vlm_override
        )
        pipeline = self._make_pipeline()
        collector = _CaseTelemetryCollector(getattr(pipeline, "gpu_lease", None))

        manifest: RunManifest | None = None
        error_msg: str | None = None
        start_t = time.monotonic()

        with collector.observe():
            try:
                if case.mode == "procedural":
                    manifest = await self._execute_procedural_case(
                        pipeline=pipeline,
                        case=case,
                        run_id=run_id,
                        effective_tier=effective_tier,
                        effective_skip_vlm=effective_skip_vlm,
                    )
                elif case.mode == "img23d":
                    manifest = await self._execute_img23d_case(
                        pipeline=pipeline,
                        case=case,
                        run_id=run_id,
                        effective_tier=effective_tier,
                        img23d_backend_override=img23d_backend_override,
                        effective_skip_vlm=effective_skip_vlm,
                    )
                elif case.mode == "qa_repair":
                    manifest = await self._execute_qa_repair_case(
                        pipeline=pipeline,
                        case=case,
                        run_id=run_id,
                        effective_tier=effective_tier,
                        effective_skip_vlm=effective_skip_vlm,
                    )
                else:
                    raise ValueError(f"Unsupported benchmark mode: {case.mode!r}")
            except Exception as exc:
                error_msg = str(exc)

        total_elapsed_s = max(0.0, time.monotonic() - start_t)
        cooldown_wait_s = round(min(total_elapsed_s, collector.cooldown_wait_s), 3)
        active_elapsed_s = round(max(0.0, total_elapsed_s - cooldown_wait_s), 3)

        store = self._load_existing_store(run_id)
        if manifest is None and store is not None:
            manifest = store.manifest

        qa_score = 0.0
        vlm_score: int | None = None
        repair_attempts = 0
        rollbacks = 0
        export_path: str | None = None
        conversation_log: str | None = None

        if manifest is not None:
            if manifest.best_qa_score is not None:
                qa_score = float(manifest.best_qa_score)
            if manifest.exports:
                export_path = manifest.exports.get("glb") or next(
                    iter(manifest.exports.values())
                )
            if manifest.error and error_msg is None:
                error_msg = manifest.error

            for step in manifest.steps:
                notes_lower = (step.notes or "").lower()
                if step.stage == "visual_qa" and step.status == "completed" and step.qa_score is not None:
                    vlm_score = int(round(step.qa_score))
                if "repair_" in notes_lower:
                    repair_attempts += 1
                if "rolled back" in notes_lower or "rollback" in notes_lower:
                    rollbacks += 1

        if store is not None:
            turns = store.load_turns()
            if turns or store.history_path.is_file():
                conversation_log = str(store.history_path)
            turn_repairs = 0
            turn_rollbacks = 0
            for turn in turns:
                collector.record_vram(turn.vram_peak_mb)
                if turn.stage in ("geo_qa", "visual_qa") and turn.role == "assistant":
                    turn_repairs += 1
                summary_lower = turn.prompt_summary.lower()
                if "rolled back" in summary_lower or "rollback" in summary_lower:
                    turn_rollbacks += 1
                if turn.role == "vlm" and turn.qa_score_after is not None and vlm_score is None:
                    vlm_score = int(round(turn.qa_score_after))
            repair_attempts = max(repair_attempts, turn_repairs)
            rollbacks = max(rollbacks, turn_rollbacks)

        passed = (
            error_msg is None
            and qa_score >= case.min_qa_score
            and (manifest is None or manifest.status != "failed")
        )

        return BenchmarkCaseResult(
            schema_version=SCHEMA_VERSION,
            case_id=case.case_id,
            run_id=run_id,
            model_tier=effective_tier,
            model_id=profile.model,
            passed=passed,
            qa_score=qa_score,
            vlm_score=vlm_score,
            repair_attempts=repair_attempts,
            rollbacks=rollbacks,
            active_elapsed_s=active_elapsed_s,
            cooldown_wait_s=cooldown_wait_s,
            peak_vram_mb=collector.peak_vram_mb,
            peak_gpu_temp_c=collector.peak_gpu_temp_c,
            export_path=export_path,
            conversation_log=conversation_log,
            error=error_msg,
        )

    async def _execute_procedural_case(
        self,
        *,
        pipeline: Any,
        case: BenchmarkCaseSpec,
        run_id: str,
        effective_tier: str,
        effective_skip_vlm: bool,
    ) -> RunManifest:
        entry = getattr(pipeline, "run", None) or getattr(pipeline, "run_generate")
        result = await _call_with_supported_kwargs(
            entry,
            case.prompt,
            engine=case.target_engine,
            poly_budget=case.poly_budget_tris,
            skip_vlm=effective_skip_vlm,
            model_tier=effective_tier,
            bare_first=case.bare_first,
            run_id=run_id,
        )
        return RunManifest.model_validate(result)

    async def _execute_img23d_case(
        self,
        *,
        pipeline: Any,
        case: BenchmarkCaseSpec,
        run_id: str,
        effective_tier: str,
        img23d_backend_override: str | None,
        effective_skip_vlm: bool,
    ) -> RunManifest:
        if not case.image_path:
            raise ValueError(f"Benchmark case {case.case_id!r} requires image_path")
        image_path = Path(case.image_path)
        backend = (
            img23d_backend_override
            or case.img23d_backend
            or self.config.default_img23d_backend
        )
        prompt = case.prompt or f"bare prop from {image_path.name}"
        entry = getattr(pipeline, "run", None) or getattr(pipeline, "run_img23d")
        if getattr(pipeline, "run", None) is not None:
            result = await _call_with_supported_kwargs(
                entry,
                prompt,
                image_path=image_path,
                backend=backend,
                detail_backend=case.detail_backend,
                bare_first=case.bare_first,
                engine=case.target_engine,
                poly_budget=case.poly_budget_tris,
                skip_vlm=effective_skip_vlm,
                model_tier=effective_tier,
                run_id=run_id,
            )
        else:
            result = await _call_with_supported_kwargs(
                entry,
                image_path=image_path,
                prompt=prompt,
                backend=backend,
                detail_backend=case.detail_backend,
                bare_first=case.bare_first,
                engine=case.target_engine,
                poly_budget=case.poly_budget_tris,
                skip_vlm=effective_skip_vlm,
                model_tier=effective_tier,
                run_id=run_id,
            )
        return RunManifest.model_validate(result)

    async def _execute_qa_repair_case(
        self,
        *,
        pipeline: Any,
        case: BenchmarkCaseSpec,
        run_id: str,
        effective_tier: str,
        effective_skip_vlm: bool,
    ) -> RunManifest:
        spec = AssetSpec(
            schema_version=SCHEMA_VERSION,
            name="qa_repair_cube",
            prompt=(
                case.prompt
                or "Repair unapplied scale, flipped normals, loose vertices, and missing UV map"
            ),
            asset_type="prop_hard_surface",
            pipeline_route="procedural_bpy",
            target_engine=case.target_engine,
            dimensions_m=[1.0, 1.0, 1.0],
            poly_budget_tris=case.poly_budget_tris,
            require_watertight=case.require_watertight,
            bare_first=case.bare_first,
            generate_lods=False,
            export_formats=["glb"],
            pivot_mode="bottom_center",
        )
        store = self._create_run_store(run_id=run_id, spec=spec)
        seed_ckpt = store.checkpoint_path("qa_repair_seed")

        blender = self._make_blender()
        await blender.start()
        try:
            await blender.call("set_units_metric", {})
            await blender.call(
                "create_primitive",
                {
                    "primitive": "cube",
                    "name": "defective_cube",
                    "size": 1.0,
                    "scale": [1.5, 0.8, 1.2],
                    "apply_scale": False,
                },
            )
            exec_res = await blender.call(
                "exec_bpy",
                {"code": DEFECTIVE_CUBE_BPY_CODE},
            )
            if isinstance(exec_res, dict) and exec_res.get("ok") is False:
                raise RuntimeError(
                    f"Failed to seed defective cube: {exec_res.get('message') or exec_res}"
                )
            await blender.save_checkpoint(seed_ckpt)
        finally:
            await blender.stop()

        run_options = {
            "prompt": spec.prompt,
            "image_path": None,
            "backend": case.img23d_backend,
            "delight": False,
            "engine": case.target_engine,
            "poly_budget": case.poly_budget_tris,
            "skip_vlm": effective_skip_vlm,
            "rig": False,
            "export_formats": ["glb"],
            "model_tier": effective_tier,
            "bare_first": case.bare_first,
            "detail_backend": None,
        }
        (store.run_dir / "run_options.json").write_text(
            json.dumps(run_options, indent=2),
            encoding="utf-8",
        )

        store.record_step(
            "base_gen",
            status="completed",
            checkpoint_path=seed_ckpt,
            notes="seeded defective cube (unapplied scale, flipped normals, loose verts, missing UVs)",
        )
        store.mark_stage_completed("plan")
        store.mark_stage_completed("base_gen")
        store.mark_stage_completed("productionize")

        resume_fn = getattr(pipeline, "resume_run", None)
        if callable(resume_fn):
            result = await _call_with_supported_kwargs(
                resume_fn,
                store.run_id,
                skip_vlm=effective_skip_vlm,
                model_tier=effective_tier,
            )
            return RunManifest.model_validate(result)

        # Fallback for minimal mocked pipelines exposing only _stage_geo_qa.
        qa_stage_fn = getattr(pipeline, "_stage_geo_qa")
        qa_report = await _call_with_supported_kwargs(
            qa_stage_fn,
            store=store,
            spec=spec,
            rig=False,
        )
        store.finalize(status="completed" if qa_report.passed else "degraded")
        return store.manifest
