# Benchmark Suite Upgrade (`harness bench`)

* **Author:** sharanya
* **Status:** Proposed
* **Date:** 2026-12-06

---

## Overview

This design upgrades the Local 3D Asset Production Harness evaluation suite (`harness bench`) so geometry quality, tool-call reliability, and visual prompt adherence are measured accurately across configured model tiers (`[models.low]`, `[models.high]`, and future tiers).

The scope is limited to upgrading `harness bench` schemas, runner telemetry, pass gating, CLI/Markdown reports, and `benchmarks/cases.toml`.

## The Problem

Auditing `src/harness/benchmark.py`, `src/harness/schemas.py`, `benchmarks/cases.toml`, and the baseline `bench_low_20261206_080345_355f28` run (1/3 pass rate, 69.98 average QA score on `gemma-4-E2B-it-Q4_K_M`) exposed four measurement blind spots:

1. **Permissive `degraded` status allows unverified passes.**
   `BenchmarkRunner._run_single_case()` (`src/harness/benchmark.py`) currently passes any case where `error_msg is None`, `qa_score >= case.min_qa_score`, and `manifest.status != "failed"`. Because `status == "degraded"` is allowed to pass and `skip_vlm = true` is set on every case in `benchmarks/cases.toml`, `bench_01_procedural_crate` scored a `91.0` pass even though the model emitted plain 1-meter cubes, invoked an unknown `scale_length` op twice, and exited early with `finish`.
2. **Visual prompt faithfulness is unmeasured.**
   Every case in `benchmarks/cases.toml` disables Stage-5 Vision-Language Model (VLM) critique (`skip_vlm = true`), and `BenchmarkRunner` does not gate pass/fail on `VisualCritique.passed` or a minimum `vlm_score`.
3. **Turn telemetry already logged in `history.jsonl` is discarded.**
   `RunStore.append_turn()` already persists `_llm_meta.retries_used`, `role="tool"` `"ok"` outcomes, and initial `role="qa"` scores. `BenchmarkRunner` ignores these fields, so reports omit `llm_retries`, `tool_failures`, and per-run `qa_delta` (`final - initial`).
4. **No evaluation split filtering or recent feature coverage.**
   `benchmarks/cases.toml` contains only three cases with no `split` (`eval` vs. `holdout`) metadata or CLI filtering, and no coverage for the `stylize_input` preprocessing path added in commit `65aeca1` (*zero-overlap UV cascade and pluggable Pixar input stylizer*).

## Goals

* **Reject `degraded` and unverified passes in `harness bench`:** Default `require_non_degraded = true` on `BenchmarkCaseSpec` (requiring `manifest_status == "completed"` when enabled; note this tightens pass/fail behavior for existing TOML files that omit the field) and enforce `vlm_passed is True` and `vlm_score >= min_vlm_score` (default `80`) whenever VLM critique runs.
* **Surface guarded turn-level telemetry without modifying `pipeline.py`:** Consolidate `manifest.steps` and `RunStore.load_turns()` (`history.jsonl`) parsing into one helper in `src/harness/benchmark.py` to record `manifest_status`, `initial_qa_score`, `qa_delta`, `vlm_passed`, `llm_retries`, and `tool_failures`.
* **Support declarative splits and `stylize_input` in `benchmarks/cases.toml`:** Add `split` (`eval` | `holdout`), `stylize_input` (sharing `StylizeInputMode`), `min_vlm_score`, and `require_non_degraded` to `BenchmarkCaseSpec`, with `--split` filtering in `harness bench`.
* **Preserve backward-compatible schema versioning:** Keep `schema_version = "1.0"` with defaults on all new fields so existing TOML files and serialized JSON reports validate without migration.

## Non-Goals

* **No separate offline VLM benchmark command (`harness bench-vlm`):** Kept out of this change so the existing end-to-end `harness bench` runner, gating, and telemetry land first.
* **No changes to `ProductionPipeline` (`src/harness/pipeline.py`):** `BenchmarkRunner` consumes only the fields already recorded in `RunManifest` and `conversations/<run_id>/history.jsonl`.
* **No changes to `ModelProfile`, `harness.toml`, or `LocalLlmClient`:** Model loading, fine-tuning/LoRA wiring, and `GpuLeaseManager` (single-consumer GPU mutex and thermal hysteresis manager) policies remain untouched.

## Open Questions

None.

## Critical User Journeys (CUJs)

### CUJ 1: Running Strict End-to-End `harness bench` with VLM Gating

* **Given**: `benchmarks/cases.toml` configured with `require_non_degraded = true`, `skip_vlm = false`, and `min_vlm_score = 80` on visual-audited cases.
* **When**: The operator runs `uv run harness bench --model-tier low` (or `--model-tier high`).
* **Then**: `BenchmarkRunner` fails any case that finishes `degraded`, fails VLM critique, or scores below `min_vlm_score`, and writes `.json` and `.md` reports to `benchmarks/results/`.

### CUJ 2: Inspecting Turn-Level Agent Failure Telemetry

* **Given**: A completed `harness bench` run across one or more cases.
* **When**: The operator opens the generated Markdown and JSON reports under `benchmarks/results/`.
* **Then**: Each case row and the aggregate report show `manifest_status`, `initial_qa_score`, `qa_delta`, `vlm_passed`, `vlm_score`, `llm_retries`, and `tool_failures` derived from `RunManifest` and `history.jsonl`.

### CUJ 3: Running Filtered Benchmark Splits & Stylized Img23D Cases

* **Given**: `benchmarks/cases.toml` populated with `split` (`eval` and `holdout`) and an `img23d` case exercising `stylize_input = "clean_studio"`.
* **When**: The operator runs `uv run harness bench --model-tier low --split eval` (or runs all splits without `--split`).
* **Then**: `BenchmarkRunner` executes only cases matching the requested split, forwards `stylize_input` into both `pipeline.run` and `pipeline.run_img23d`, and includes a per-split Markdown summary table whenever multiple splits are present in the report.

## Technical Plan (Architecture)

The upgrade extends `BenchmarkRunner` in place while keeping `ProductionPipeline`, `ModelProfile`, `LocalLlmClient`, and `harness.toml` unchanged. Key domain terms used below: `tier1_op` (typed Blender JSON-RPC mesh/UV/transform handlers), `exec_bpy` (sandboxed raw Blender Python execution), `stylize_input` (pre-Img23D image conditioning mode), and `qa_repair` (seeded defective-mesh GeoQA repair benchmark mode).

```text
benchmarks/cases.toml
  (split="eval"|"holdout", stylize_input, min_vlm_score=80, require_non_degraded=true)
        |
        v
harness bench [--model-tier ...] [--case ...] [--split eval|holdout]
        |
        v
BenchmarkRunner.run()
  +-- Filter cases by case_id and split (error on unknown or empty intersection)
  +-- For each case (sequential, GpuLeaseManager isolated):
        |-- procedural  -> pipeline.run / run_generate
        |-- img23d      -> pipeline.run / run_img23d (stylize_input=case.stylize_input)
        +-- qa_repair   -> seeded defective cube + GeoQA repair loop
        |
        v
  _extract_run_telemetry(manifest, turns)   [single consolidated pass]
        |-- manifest_status, initial_qa_score, qa_score, qa_delta
        |-- vlm_passed, vlm_score
        +-- repair_attempts, rollbacks, llm_retries, tool_failures, peak_vram_mb
        |
        v
  Strict Pass Predicate
    (error is None AND qa_score >= min_qa_score
     AND (manifest_status == "completed" if require_non_degraded else manifest_status != "failed")
     AND (effective_skip_vlm OR (vlm_passed is True AND vlm_score >= min_vlm_score)))
        |
        v
  BenchmarkReport -> benchmarks/results/<bench_id>.{json,md}
```

### 1. Backward-Compatible Schema Extensions (`src/harness/schemas.py`)

Share a single `StylizeInputMode = Literal["none", "clean_studio", "pixar"]` type alias across `Img23dRequest`, `StylizerRequest`, and `BenchmarkCaseSpec`. Retain `schema_version = "1.0"` with backward-compatible defaults on all additions:

* **`BenchmarkCaseSpec` additions**:
  * `split: Literal["eval", "holdout"] = "eval"`
  * `stylize_input: StylizeInputMode = "none"`
  * `min_vlm_score: int | None = 80`
  * `require_non_degraded: bool = True`
* **`BenchmarkCaseResult` additions** (reusing existing `vlm_score: int | None = None` and `rollbacks: int = 0`):
  * `split: Literal["eval", "holdout"] = "eval"`
  * `manifest_status: str = ""`
  * `initial_qa_score: float | None = None`
  * `qa_delta: float | None = None`
  * `vlm_passed: bool | None = None`
  * `llm_retries: int = 0`
  * `tool_failures: int = 0`
* **`BenchmarkReport` additions** (with exact aggregate formulas):
  * `avg_vlm_score: float | None = None`: mean of `[c.vlm_score for c in results if c.vlm_score is not None]` rounded to 2 decimals, or `None` when no case produced a `vlm_score`.
  * `total_llm_retries: int = 0`: `sum(c.llm_retries for c in results)`.
  * `total_tool_failures: int = 0`: `sum(c.tool_failures for c in results)`.

### 2. Consolidated Run Telemetry Extraction (`src/harness/benchmark.py`)

Replace the two overlapping `manifest.steps` and `store.load_turns()` loops in `BenchmarkRunner._run_single_case()` with one helper, `_extract_run_telemetry(manifest: RunManifest | None, turns: list[ConversationTurn])`, using guarded lookups against actual `ProductionPipeline` turn payloads:

* **Manifest fields**: Read `manifest_status` (`manifest.status`), `qa_score` (`float(manifest.best_qa_score)` when `is not None`, else `0.0`), `export_path`, `error`, and step-level `repair_attempts`, `rollbacks`, and fallback `vlm_score`.
* **Initial QA & Delta**: Record `initial_qa_score` from the first `role == "qa"` turn using explicit `is not None` checks (`qa_score_after` if `is not None` else `qa_score_before`) so a valid `0.0` score is preserved. Compute `qa_delta = round(qa_score - initial_qa_score, 2)` only when `initial_qa_score is not None` and `manifest is not None and manifest.best_qa_score is not None`.
* **LLM Retries**: Sum `int(meta.get("retries_used", 0))` across `assistant` and `vlm` turns where `_llm_meta` is a `dict`.
* **Tool Failures**: Increment `tool_failures` on `role == "tool"` turns where `"ok" in payload and payload["ok"] is False` (avoiding false positives on `StylizerResult` and `Img23dResult` turns that omit `"ok"`).
* **VLM Critique**: From the latest `role == "vlm"` turn whose `payload` is non-empty and contains `"passed"` or `"overall_score"` (skipping `{}` payloads written when VLM is skipped), extract `vlm_passed` (`bool(payload["passed"])` when `"passed" in payload`) and `vlm_score` (`int(round(payload["overall_score"]))` when `"overall_score" in payload`), falling back to `turn.qa_score_after` or `manifest.steps` if absent.

### 3. Strict Pass Gating, `stylize_input` Forwarding, & Split Filtering (`src/harness/benchmark.py`)

* **Effective VLM Flag**: Compute `effective_skip_vlm = (case.skip_vlm if skip_vlm_override is None else skip_vlm_override) or (not profile.supports_vision)` to match `ProductionPipeline`, ensuring text-only tiers do not fail VLM gates.
* **Pass Predicate**: A case passes only when `error_msg is None`, `qa_score >= case.min_qa_score`, `manifest_status == "completed"` when `case.require_non_degraded` is `True` (else `manifest_status not in ("failed", "running")`), and—when `not effective_skip_vlm`—`vlm_passed is True` and `(case.min_vlm_score is None or (vlm_score is not None and vlm_score >= case.min_vlm_score))`.
* **`img23d` Stylizer Coverage**: In `_execute_img23d_case()`, pass `stylize_input=case.stylize_input` via `_call_with_supported_kwargs` in **both** the `pipeline.run(...)` branch and the `pipeline.run_img23d(...)` fallback branch.
* **Split Filtering**: Add `splits: Sequence[str] | None = None` to `BenchmarkRunner.run()`. Validate requested split names against `{"eval", "holdout"}`, filter after `case_ids` selection, and raise `ValueError` if any split is unknown or if the combined `--case` / `--split` filter yields zero cases.

### 4. CLI & Report Output (`src/harness/cli.py`, `src/harness/benchmark.py`)

* **`harness bench --split`**: Add repeatable `--split` (`list[str] | None = None`) in `src/harness/cli.py`, passing `splits=list(split) if split else None` to `BenchmarkRunner.run()`. Convert `ValueError` from invalid/empty filters into `typer.BadParameter` (non-zero exit code); exit `0` when the report writes cleanly.
* **Markdown Report (`render_benchmark_markdown`)**: Add `Split`, `Manifest`, `QA (Delta)` (e.g., `91.0 (+0.0)` or `91.0` when `qa_delta is None`), `VLM` (e.g., `84 (PASS)` / `62 (FAIL)` / `-`), `Retries`, and `Tool Fail` columns, plus overall `Avg VLM Score`, `Total LLM Retries`, and `Total Tool Failures` header bullets. When `len({c.split for c in report.cases}) > 1`, dynamically compute and render a `## Split Summary` table (`Split`, `Cases`, `Passed`, `Pass Rate`, `Avg QA`, `Avg VLM`) from `report.cases`.
* **Rich CLI Table (`_render_benchmark_report`)**: Keep the console table compact (10 columns) by combining `QA (Delta)` and `Retries/Fail` (e.g., `2 / 1`) alongside `Split`, `Status`, `VLM`, `Repairs`, `Rollbacks`, `Active (s)`, and `VRAM/Temp`.

## Alternatives Considered

### Alternative A: Build a Separate Offline Visual-Audit Runner (`harness bench-vlm`) in This Change

* **Pros**: Evaluates static contact sheets rapidly without running Blender generation, `img23d`, or Cycles baking.
* **Cons**: Introduces a new CLI entrypoint, artifact-discovery loader, and separate report contract before the existing `harness bench` suite closes hollow `degraded` passes and missing turn telemetry.
* **Trade-off**: Upgrading `harness bench` first keeps the change bounded to existing runner and schema surfaces; `harness bench-vlm` remains a clean follow-on once end-to-end baselines are trustworthy.

### Alternative B: Instrument `ProductionPipeline` to Emit Benchmark-Specific Counters

* **Pros**: Exposes internal loop counters directly on `RunManifest` without parsing `history.jsonl`.
* **Cons**: Couples production pipeline execution (`src/harness/pipeline.py`) to benchmark reporting, increasing blast radius and test surface for signals that `RunStore.append_turn()` already records.
* **Trade-off**: Deriving guarded metrics in `benchmark.py` leaves `ProductionPipeline` untouched and works retroactively on existing run logs, at the minor cost of dropping fragile unlogged counters (`exec_bpy_*`, `premature_finishes`).

### Alternative C: Enforce `require_non_degraded = true` Globally Without a Per-Case Flag

* **Pros**: Eliminates one configuration field from `BenchmarkCaseSpec`.
* **Cons**: Prevents unit tests or specialized diagnostic suites from opting into `degraded` tolerance when testing partial-repair scoring.
* **Trade-off**: Defaulting `require_non_degraded = true` keeps all live `benchmarks/cases.toml` cases strict while allowing targeted unit-test coverage of `require_non_degraded = false`.

---

## Non-Functional Requirements

* **Schema Backward Compatibility**: Retain `schema_version = "1.0"` with defaults on all new `BenchmarkCaseSpec`, `BenchmarkCaseResult`, and `BenchmarkReport` fields.
* **Zero GPU Overhead**: `_extract_run_telemetry()` runs on CPU in Python after each case completes and adds zero GPU lease time or VRAM usage.
* **Rollout & Rollback**: Changes are isolated to `schemas.py`, `benchmark.py`, `cli.py`, `benchmarks/cases.toml`, `tests/test_benchmark.py`, and READMEs. Reverting those files restores prior behavior with zero effect on `generate`, `img23d`, or `qa`.

## Risks & Mitigations

* **Thermal cooldown & runtime growth on 6 GB VRAM (`skip_vlm = false`):** Enabling VLM critique swaps `llama-server.exe` from the coder model to the multimodal projector (`mmproj`), which can trigger `GpuLeaseManager` `82°C` thermal hysteresis cooldowns (`68°C` target) and lengthen full-suite runs. *Mitigation:* `--split eval` / `--case` filtering and `--skip-vlm` CLI override allow fast iteration when thermal headroom is tight.
* **Small VLM score variance near `min_vlm_score = 80`:** Local 2B/3B VLMs (`gemma-4-E2B-it`, `Qwen2.5-VL-3B`) can exhibit ±5–10 point variance on borderline renders. *Mitigation:* Gate on both `VisualCritique.passed` and `min_vlm_score = 80`, and surface `vlm_score` explicitly in reports to spot borderline drift.
* **Missing external `img23d` input fixtures across environments:** `bench_02_img23d_bare_prop` references `F:\byte-dev-img2-3d\inputs\byte_rembg.png` outside the repo root. *Mitigation:* Use repo-local `F:\Ai model harness\inputs\byte_ref.jpg` for the new `bench_04_img23d_clean_studio` case and document fixture paths in `benchmarks/cases.toml`.

---

## Additional Resources

* [Project README](../../README.md) — CLI reference, global invariants, and test commands.
* [Local 3D Production Harness Design](./local_3d_production_harness.md) — Core 6-stage pipeline and `GpuLeaseManager` architecture.
* [Benchmark Cases](../../benchmarks/cases.toml) — Declarative TOML suite definitions.
* Baseline run artifact: `benchmarks/results/bench_low_20261206_080345_355f28.json` (1/3 pass on `gemma-4-E2B-it-Q4_K_M`, exposing the hollow `bench_01` pass and `bench_02`/`bench_03` repair failures).
* Recent pipeline update: commit `65aeca1` (zero-overlap UV cascade and pluggable `stylize_input` support).

## Future Improvements

* **Dedicated Offline Visual-Audit Runner (`harness bench-vlm`):** Re-score existing `contact_sheet.png` and `uv_layout.png` artifacts with VLM without re-running Blender or `img23d`.
* **Benchmark Regression Diff CLI:** Compare two `benchmarks/results/*.json` files from the CLI to highlight per-case QA, VLM, and tool-failure deltas.

---

## Detailed Implementation Plan

### Target Files to Modify

1. `src/harness/schemas.py`
2. `src/harness/benchmark.py`
3. `src/harness/cli.py`
4. `benchmarks/cases.toml`
5. `tests/test_benchmark.py`
6. `README.md` and `src/harness/README.md`

### Phase 1: Schemas & `benchmarks/cases.toml`

* **`src/harness/schemas.py`**:
  * Define `StylizeInputMode = Literal["none", "clean_studio", "pixar"]` and reuse it on `Img23dRequest.stylize_input`, `StylizerRequest.mode`, and `BenchmarkCaseSpec.stylize_input`.
  * Extend `BenchmarkCaseSpec` with `split: Literal["eval", "holdout"] = "eval"`, `stylize_input: StylizeInputMode = "none"`, `min_vlm_score: int | None = 80`, and `require_non_degraded: bool = True`.
  * Extend `BenchmarkCaseResult` with `split: Literal["eval", "holdout"] = "eval"`, `manifest_status: str = ""`, `initial_qa_score: float | None = None`, `qa_delta: float | None = None`, `vlm_passed: bool | None = None`, `llm_retries: int = 0`, and `tool_failures: int = 0`.
  * Extend `BenchmarkReport` with `avg_vlm_score: float | None = None`, `total_llm_retries: int = 0`, and `total_tool_failures: int = 0`.
* **`benchmarks/cases.toml`**:
  * Update `bench_01_procedural_crate`: set `split = "eval"`, `skip_vlm = false`, `min_vlm_score = 80`, `require_non_degraded = true`.
  * Update `bench_02_img23d_bare_prop`: set `split = "eval"`, `stylize_input = "none"`, `skip_vlm = false`, `min_vlm_score = 80`, `require_non_degraded = true` (keeps `image_path = 'F:\byte-dev-img2-3d\inputs\byte_rembg.png'`).
  * Update `bench_03_qa_repair_loop`: set `split = "eval"`, `skip_vlm = true`, `require_non_degraded = true`.
  * Add `bench_04_img23d_clean_studio`: `mode = "img23d"`, `split = "holdout"`, `prompt = "stylized studio prop reconstructed from reference image"`, `image_path = 'F:\Ai model harness\inputs\byte_ref.jpg'`, `img23d_backend = "triposr"`, `stylize_input = "clean_studio"`, `bare_first = true`, `target_engine = "gltf_opengl"`, `poly_budget_tris = 15000`, `require_watertight = false`, `min_qa_score = 75.0`, `skip_vlm = false`, `min_vlm_score = 80`, `require_non_degraded = true`.
* **Checkpoint 1**: Run `uv run --extra dev pytest tests/test_core.py -v` and verify `load_benchmark_cases(Path("benchmarks/cases.toml"))` parses all 4 cases cleanly.

### Phase 2: Runner Telemetry, Strict Gating, & `stylize_input` Forwarding

* **`src/harness/benchmark.py`**:
  * Add `_extract_run_telemetry(manifest: RunManifest | None, turns: list[ConversationTurn])` and remove the duplicate `manifest.steps` / `store.load_turns()` loops in `_run_single_case()`.
  * Apply guarded extraction for `initial_qa_score` (`is not None`, preserving `0.0`), `qa_delta`, `llm_retries`, `tool_failures` (`"ok" in payload and payload["ok"] is False`), and `vlm_passed`/`vlm_score` (skipping empty `{}` payloads).
  * Update `BenchmarkRunner._run_single_case()` pass predicate (`manifest_status == "completed"` when `require_non_degraded=True`, VLM gate using `effective_skip_vlm = (case.skip_vlm if skip_vlm_override is None else skip_vlm_override) or (not profile.supports_vision)`).
  * Update `BenchmarkRunner._execute_img23d_case()` to pass `stylize_input=case.stylize_input` via `_call_with_supported_kwargs` in both the `pipeline.run(...)` and `pipeline.run_img23d(...)` branches.
  * Update `BenchmarkRunner.run(..., splits: Sequence[str] | None = None)` to filter by `case.split`, raise `ValueError` on unknown splits or empty filtered case sets, and compute `avg_vlm_score`, `total_llm_retries`, and `total_tool_failures`.
* **Checkpoint 2**: Run `uv run --extra dev pytest tests/test_benchmark.py -v`.

### Phase 3: CLI & Report Rendering

* **`src/harness/benchmark.py`**:
  * Update `render_benchmark_markdown()` with `Split`, `Manifest`, `QA (Delta)`, `VLM`, `Retries`, and `Tool Fail` columns, report-level `Avg VLM Score` / `Total LLM Retries` / `Total Tool Failures` bullets, and a dynamic `## Split Summary` table when `len({c.split for c in report.cases}) > 1`.
* **`src/harness/cli.py`**:
  * Add repeatable `--split` (`list[str] | None = None`) to `bench()`, pass `splits=list(split) if split else None` to `BenchmarkRunner.run()`, and map `ValueError` to `typer.BadParameter`.
  * Update `_render_benchmark_report()` to keep the Rich console table compact (10 columns) with `Split`, `Status`, `QA (Delta)`, `VLM`, and `Retries/Fail`.
* **Checkpoint 3**: Run `uv run harness bench --help` and `uv run --extra dev pytest tests/test_cli.py -v` (or full `tests/`).

### Phase 4: Unit Tests & Documentation

* **`tests/test_benchmark.py`**:
  * Update existing `test_load_benchmark_cases_from_repo_toml` (assert 4 cases including `bench_04_img23d_clean_studio`, `split`, `stylize_input`, `min_vlm_score`, `require_non_degraded`) and `test_benchmark_runner_sequential_all_three_modes_and_outputs` (update `FakePipeline` to emit a `role="vlm"` turn when `not skip_vlm`, assert `stylize_input` forwarding and 4-case execution).
  * Add unit tests for `_extract_run_telemetry()` (including `0.0` initial QA score, `{}` skipped VLM payload, `StylizerResult` tool turns without `"ok"`, `_llm_meta.retries_used`, and `tool_failures`).
  * Add unit tests for pass gating (`degraded` fails with `require_non_degraded=True` and passes with `require_non_degraded=False`; `"running"` fails; VLM pass/fail/threshold; `supports_vision=False` skips VLM gate), `--split` filtering + empty-intersection error, `pipeline.run` vs `pipeline.run_img23d` `stylize_input` forwarding, and multi-split `render_benchmark_markdown()`.
* **`README.md` and `src/harness/README.md`**:
  * Update `README.md` (CLI Reference and `cases.toml` blueprint lines replacing "3-case" phrasing) and `src/harness/README.md` (`## Interface` and `## Invariants` for `BenchmarkRunner` and schemas).

### Verification Plan

* **Unit Tests**: Run `uv run --extra dev pytest` and confirm all unit tests pass with 0 failures.
* **TOML Validation**: Verify `load_benchmark_cases(Path("benchmarks/cases.toml"))` parses all 4 cases cleanly with valid `split`, `stylize_input`, `min_vlm_score`, and `require_non_degraded` fields.
* **CLI Smoke Check**: Run `uv run harness bench --help` to confirm `--split` is registered alongside existing flags (`--model-tier`, `--case`, `--img23d-backend`, `--skip-vlm/--no-skip-vlm`, `--cases-path`, `--config`).
* **End-to-End Local Verification**: Run `uv run harness bench --model-tier low --split eval` and confirm `.json` and `.md` reports under `benchmarks/results/` record guarded turn telemetry, reject `degraded` runs when `require_non_degraded = true`, and stay within `GpuLeaseManager` VRAM limits (`<= 6 GB`).

---

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
