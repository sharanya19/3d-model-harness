# Drift Report (2026-12-06)

Audit of all 11 documentation and EGM `README.md` files in `F:\Ai model harness` against the current codebase on disk.

## docs/designs/local_3d_production_harness.md
- **Status field stale (`Status: Proposed`)**: The design is implemented across `src/harness/`, `python/`, `benchmarks/`, and `tests/`.
- **`VisualCritique` and `VisualDefect` schema examples mismatch (`Boundary E`)**: Example JSON sets `VisualCritique.overall_score` to `8 // 1..10` and `VisualDefect` fields to `"region"` and `"issue"`; `src/harness/schemas.py` (`VisualCritique`, `VisualDefect`) and `src/harness/cli.py` use a `0..100` `overall_score` scale and `VisualDefect` fields `view`, `severity`, `category`, `description`, and `suggested_fix`.
- **`MaterialStats` field types mismatch (`Boundary D`)**: `QaReport.materials` example shows `missing_image_textures: []` and `non_color_colorspace_errors: []` as lists; `src/harness/schemas.py` (`MaterialStats`) defines both as `int` (`0` default) and `python/blender_bridge/qa_validate.py` sets both to `len(...)`.
- **`low` tier runtime config differs from `harness.toml`**: Design describes `[models.low]` primarily around `"gemma4:e2b"` (Ollama tag or GGUF) and `min_free_vram_mb` `2200–4400`; `harness.toml` configures `[models.low]` with `backend = "llama_server"`, `model = 'F:\models\gguf\gemma-4-E2B-it-Q4_K_M.gguf'`, `vlm_model = 'F:\models\gguf\gemma-4-E2B-it-Q4_K_M.gguf'`, `vlm_mmproj = 'F:\models\gguf\mmproj-gemma-4-E2B-it-f16.gguf'`, `ctx_size = 4096`, `ngl = 99`, `min_free_vram_mb = 2800`, and `allow_exec_bpy = false`.
- **Storage layout omits persisted run/benchmark files (`Section 5`)**: `src/harness/artifacts.py` (`RunStore`) also creates `artifacts/<run_id>/steps/` (`step_NNN_<stage>/`), `src/harness/pipeline.py` writes `artifacts/<run_id>/run_options.json`, and `src/harness/benchmark.py` (`BenchmarkRunner`) writes `benchmarks/results/<bench_id>.md` alongside `<bench_id>.json`.
- **Rigging gating & character dimension normalization (`src/harness/pipeline.py`)**: `auto_rig_humanoid`, `validate_qa(check_rigging=...)`, and `export_asset(include_armature=...)` now execute only when `rig=True` (explicit `--rig`, never automatically for `asset_type == "character_rigged"`), while `Face_Hero` protection and `target_height_m` normalization run when `rig or _is_character_spec(spec)`; `_normalize_dimensions_m` also swaps `[width_x_m, depth_y_m, height_z_m]` if a character spec places height at index `0`.
- **Blender bridge startup scene clearing, sandbox pre-imports, and hidden backup/LOD handling omitted**:
  - `python/blender_bridge/bridge.py` adds `--keep-default-scene` (`default=False`), built-in `clear_scene` RPC, and startup clearing; `src/harness/pipeline.py` calls `clear_scene` in `_stage_base_gen`, and `python/blender_bridge/ops_mesh.py` (`handle_import_asset`) adds `clear_scene: bool = False`.
  - `python/blender_bridge/sandbox.py` (`exec_sandboxed_bpy`) pre-populates `math`, `bpy`, `bmesh`, and `mathutils` in `exec_globals`.
  - `python/blender_bridge/ops_mesh.py` tags `*_highpoly` with `is_highpoly_backup = True` and LODs with `is_lod = True` (both hidden from viewport/render); `ops_render.py` and `qa_validate.py` auto-exclude `_Studio*`, `_Harness*`, `is_highpoly_backup`/`*_highpoly`, `is_lod`/`*_LOD[1-9]\d*$`, and `hide_render=True` meshes when `object_names` is omitted; `ops_bake.py` (`handle_bake_pbr_maps`) temporarily unhides `lowpoly`/`highpoly` and applies `_select_only(..., active=lowpoly)` + `temp_override` before restoring visibility in `finally:`.
  - `src/harness/pipeline.py` tracks `preferred_mesh_names` (excluding `"Cube"` when other candidates exist) and forwards `last_feedback` / `last_visual_feedback` across repair failures and rollbacks.
- **`img23d_worker` CUDA default-device isolation omitted**: `python/img23d_worker/worker.py` resets `torch.set_default_device(None)` around `mmgp.offload.profile` in `_run_standalone_delight`, `_run_hunyuan2mini`, and `_run_hunyuan_paint`, and wraps `_run_hunyuan_paint` monkeypatches in `try...finally:` restoration.
- **Verification test count & EGM doc list stale (`Section 16`, `Verification Plan`)**: Unit test count is `120` across 7 test files (`tests/test_*.py`) rather than `"existing 100 tests"`; Implementation Plan item 16 omits `src/README.md`, `src/harness/blender/README.md`, `python/README.md`, and `python/img23d_worker/README.md`.

## docs/designs/SITEMAP.md
No drift detected.

## README.md
- **Stage 5 & VRAM tuning notes omit configured `low` tier default**: Stage 5 hardcodes `VLM (Qwen2.5-VL-3B + mmproj)` and Tuning Notes list only `Qwen2.5-Coder-7B-Instruct-Q4_K_S.gguf` and `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` (`-c 8192 -ngl 26`), omitting `default_model_tier = "low"` in `harness.toml` (`gemma-4-E2B-it-Q4_K_M.gguf` + `mmproj-gemma-4-E2B-it-f16.gguf`, `ctx_size = 4096`, `ngl = 99`, `allow_exec_bpy = false`).
- **GPU VRAM threshold stated as single `4400` value (`Key Safety Guarantees`)**: Lists `min_free_vram_llm_mb = 4400`, which applies only to `[models.high]` (and legacy scalar fallback); `ProductionPipeline` passes `profile.min_free_vram_mb` (`2800` for `[models.low]`, `4400` for `[models.high]`) to `GpuLeaseManager.acquire`.
- **CLI Reference omits options**: `harness qa` omits `--out-dir` and `--config`; `harness generate`, `harness img23d`, `harness resume`, and `harness bench` omit `--config`.
- **Stage 5 diagram omits macro renders**: Lists `6 canonical views + wireframe + UV layout`, omitting macro detail views (`include_macro=True` passed by `ProductionPipeline` to `render_multiview`).
- **Development test command omits `dev` extra (`uv run pytest`)**: `pyproject.toml` declares `pytest` and `pytest-asyncio` under `[project.optional-dependencies].dev`, so `uv run pytest` requires `--extra dev` (unlike `F:\Ai model harness\.venv\Scripts\python.exe -m pytest tests/ -v` under System Verification).
- **Global Invariants omit recent runtime guards**: Does not note `sandbox.py` pre-populating `math`, `bpy`, `bmesh`, and `mathutils` in `exec_globals`; `bridge.py` startup `clear_scene` (`--keep-default-scene` opt-out); `ops_mesh.py`/`ops_render.py`/`qa_validate.py` hidden `is_highpoly_backup`/`is_lod` tagging & exclusion with temporary unhide in `ops_bake.py`; `rig=True`-only rigging gating; or `worker.py` `torch.set_default_device(None)` resets around `mmgp.offload.profile`.

## src/README.md
- **Overview omits Ollama backend**: States subprocess supervision of `"Blender, llama-server, and the Image-to-3D worker"`, omitting `ollama` backend support in `src/harness/llm/client.py`.
- **Subdirectories & Boundaries omits `BenchmarkRunner`**: Lists every major component of `src/harness` except `benchmark.py` (`BenchmarkRunner`, `load_benchmark_cases`, `render_benchmark_markdown`).

## src/harness/README.md
- **`cli.py` interface flags incomplete**: Lists `--model-tier`, `--bare-first/--no-bare-first`, `--detail-backend`, `--case`, and `--img23d-backend`, omitting `--config` (on `generate`, `img23d`, `qa`, `resume`, `bench`), `--out-dir` (on `qa`), and `--cases-path` (on `bench`).
- **`ProductionPipeline` invariants incomplete**: Does not note that `auto_rig_humanoid`, `validate_qa(check_rigging=...)`, and `export_asset(include_armature=...)` execute only when `rig=True` (never automatically for `character_rigged`), `_normalize_dimensions_m` axis swapping for character specs, `clear_scene` RPC calls in `_stage_base_gen` and `clear_scene=True`/`False` on `import_asset`, `preferred_mesh_names` selection (excluding `"Cube"` when candidates exist) persisted in `run_options.json`, `last_feedback` / `last_visual_feedback` forwarding on repair failures/rollbacks, `contact_sheet.png` output path (`store.run_dir / "contact_sheet.png"`), or `run_qa_only` defaulting `out_dir` under `config.scratch_dir`.

## src/harness/llm/README.md
- **Ollama URL fallback vs `__init__` validation asymmetry**: Invariants state `LocalLlmClient.start_profile` falls back to `http://127.0.0.1:11434` if `config.ollama_url` is unset, without noting that `LocalLlmClient.__init__` raises `ValueError` immediately if `config.backend == "ollama"` and `config.ollama_url` is empty.

## src/harness/blender/README.md
No drift detected.

## src/harness/img23d/README.md
No drift detected.

## python/README.md
No drift detected.

## python/blender_bridge/README.md
- **`bridge.py` startup clear & `clear_scene` handler omitted**: `parse_bridge_args` now defines `--keep-default-scene` (`default=False`), `build_builtin_handlers` / `handle_clear_scene` exposes `"clear_scene"`, and `main()` clears the default startup scene unless `--keep-default-scene` is set.
- **`sandbox.py` pre-populated globals omitted**: `exec_sandboxed_bpy` pre-populates `math`, `bpy`, `bmesh`, and `mathutils` in `exec_globals` alongside `rng` and `safe_path` so scripts can reference them without explicit `import` statements.
- **`ops_mesh.py` `clear_scene` and hidden backup/LOD tagging omitted**: `handle_import_asset` accepts `clear_scene: bool = False`; `_create_backup_object(..., tag_highpoly=True)` tags `dup["is_highpoly_backup"] = True` with `hide_viewport = True` and `hide_render = True`; `handle_generate_lods` tags `lod_obj["is_lod"] = True` with `hide_viewport = True` and `hide_render = True`; `_resolve_mesh_objects` excludes both (`exclude_highpoly_backups=True`, `exclude_lods=True`) by default.
- **`ops_bake.py` temporary unhiding & selection override omitted**: `handle_bake_pbr_maps` temporarily clears `hide_viewport`, `hide_render`, `hide_select`, and `hide_get()` on `lowpoly` and `highpoly` (calling `view_layer.update()`) and applies `_select_only(bake_selection, active=lowpoly)` + `temp_override` for `Selected to Active` baking, restoring original visibility in `finally:`.
- **`ops_render.py` & `qa_validate.py` auto-mesh exclusion omitted**: Both modules filter `_collect_target_meshes` through `_is_excluded_auto_mesh` when `object_names` is omitted, skipping `_Studio*`, `_Harness*`, `is_highpoly_backup`/`*_highpoly`, `is_lod`/`*_LOD[1-9]\d*$`, and `hide_render=True` objects.
- **`ops_render.py` `include_macro` default**: `handle_render_multiview` defaults `include_macro` to `False` (`bool(opts.get("include_macro", False))`), rendering macro panels only when requested by the caller.

## python/img23d_worker/README.md
- **`torch.set_default_device(None)` resets omitted**: `_run_standalone_delight`, `_run_hunyuan2mini`, and `_run_hunyuan_paint` reset `torch.set_default_device(None)` around `mmgp.offload.profile` so a CUDA default device does not leak into `EulerAncestralDiscreteScheduler.__init__`.
- **`_run_hunyuan_paint` `try...finally:` restoration omitted**: `_run_hunyuan_paint` wraps its `DiffusionPipeline.from_pretrained` and `torch.load` monkeypatches in a `try...finally:` block guaranteeing restoration of `DiffusionPipeline.from_pretrained`, `torch.load`, and `torch.set_default_device(None)`.
