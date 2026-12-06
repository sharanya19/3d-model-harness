# Design Documents Sitemap

| Design Document | Date | Author | Components | Description |
| :--- | :--- | :--- | :--- | :--- |
| [local_3d_production_harness.md](./local_3d_production_harness.md) | 2026-12-06 | sharanya | `harness-core`, `harness-llm`, `harness-blender`, `harness-img23d`, `blender_bridge`, `img23d_worker`, `benchmarks` | Python 3.12 + `uv` local 3D production asset harness with `low`/`high` model-tier switching (`gemma4:e2b` to larger models), versioned v1 JSON Schema contracts, Blender 4.3.2 framed IPC/QA, bare-first combined Image-to-3D, `conversations/` + `scratch/` logging, and 3-case benchmark runner. |
| [benchmark_upgrade.md](./benchmark_upgrade.md) | 2026-12-06 | sharanya | `benchmarks`, `harness-core`, `harness-cli`, `tests` | Standalone upgrade to `harness bench` adding strict `require_non_degraded` + `min_vlm_score = 80` pass gating, turn-level telemetry extraction from `history.jsonl` (`qa_delta`, retries, tool/`exec_bpy` failures, premature `finish`), `--split` filtering (`eval`/`holdout`/`real_input`), and `stylize_input` coverage. |
