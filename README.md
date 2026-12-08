# Local 3D Asset Production Harness

A deterministic, VRAM-safe Python harness for generating, cleaning, retopologizing, UV-unwrapping, baking, validating, and exporting production-ready 3D assets on a single **6 GB VRAM GPU** (NVIDIA RTX 4050 Laptop GPU) using:

- **Blender 4.3.2 LTS** (headless TCP JSON-RPC daemon in CPU-only mode + short-lived isolated Cycles GPU worker)
- **Local LLM / VLM via `llama.cpp` (`llama-server.exe`)** with strict GBNF JSON-schema decoding
- **Local Image-to-3D** (`Hunyuan3D-2mini-paint`, `Hunyuan3D-2mini`, `TripoSR`) via isolated one-shot subprocesses

---

## Architecture Overview

The harness orchestrates a **6-stage finite state machine** (`ProductionPipeline`) coordinated by an exclusive **`GpuLeaseManager`** and `Win32JobObject` process isolation so that **only one CUDA consumer ever occupies VRAM at a time**:

```
Stage 1: Plan (plan_asset)
  [GpuLease] -> Coding LLM -> AssetSpec (spec.json) -> stop LLM

Stage 2: Base Generation
  Route A (procedural_bpy):
    CPU-only BlenderSupervisor + [GpuLease] Coding LLM loop (AgentAction: tier1_op | exec_bpy | finish)
  Route B (img23d / hybrid):
    [GpuLease] -> Img23dRunner isolated subprocesses (hunyuan2mini -> --paint-only --base-mesh for 2-step paint) -> release lease -> import raw mesh into CPU Blender

Stage 3: Productionization
  CPU Blender: set_units_metric -> normalize_transform_pivot -> cleanup_mesh
               -> retopo_mesh(keep_highpoly=True, hidden *_highpoly) -> unwrap_pack_uvs(shape_method="CONVEX", timeout_s=300) -> checkpoint
  [GpuLease] -> Isolated GPU Blender Cycles: bake_pbr_maps (1 map at a time) -> release lease
  CPU Blender: optional delight_albedo_cpu -> build_pbr_material
               -> optional auto_rig_humanoid (when --rig) -> optional hidden LODs

Stage 4: Deterministic Geometric QA & Monotone Repair Loop
  CPU Blender: validate_qa (excludes *_highpoly & *_LOD*, 0 LLM cost) -> record (score, checkpoint) in RunStore
  If failed & budget remains: [GpuLease] Coding LLM repair -> apply -> validate_qa
  Monotone guard: if repair worsens qa.score, auto-rollback to store.best_blend_path

Stage 5: Multi-View Render + Jev Adversarial Review & Deterministic Defect-to-Tool Loop (unless --skip-vlm)
  CPU Blender: render 6 canonical views + macro_detail + wireframe + UV layout -> stitch_contact_sheet (<= 1344x896)
  [GpuLease] -> Somi d1-omni-600M v2 Jev 4-persona review ([models.somi_d1_omni]) + per-tile Pixel Audit + Reference Faithfulness (reusing d1-omni's built-in 94M vision tower) -> strict abstain->passed=False gate -> release lease
  If failed & budget remains (up to 3 loops): deterministic Defect-to-Tool Router (repaint_hunyuan_isolated | reorient_canonical | delight_and_dilate_uv | cleanup_mesh) -> re-render & track best_visual_blend_path

Stage 6: Export & Manifest Finalization
  Export .glb / .fbx / .usd with engine normal convention (gltf_opengl | unreal_dx | unity | godot)
  Write artifacts/<run_id>/manifest.json (status: "completed" | "degraded", best_visual_score, failed_gates)
```

### Key Safety Guarantees

- **Zero VRAM Overlap**: `GpuLeaseManager` enforces sequential acquisition with `nvidia-smi` free-VRAM polling (`ModelProfile.min_free_vram_mb`: `2800` for `[models.low]`, `4400` for `[models.high]` / legacy `min_free_vram_llm_mb = 4400`, and `min_free_vram_img23d_mb = 4000`).
- **Leak-Free Process Teardown**: Every `llama-server.exe`, isolated Cycles `blender.exe`, and `img23d_worker` subprocess is bound to a `Win32JobObject` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), guaranteeing immediate GPU memory reclamation even on timeouts or crashes.
- **CPU-Only Persistent Blender**: The main `BlenderSupervisor` runs with `CUDA_VISIBLE_DEVICES=""` so Blender never holds CUDA contexts while LLMs or Image-to-3D are active.
- **Hardened `exec_bpy` Sandbox**: Tier-2 Blender scripting validates the Python AST (`bpy`, `bmesh`, `mathutils`, `math`, `itertools` only; no `_`-prefixed attributes, no `os`/`subprocess`/`open`, and `sys.settrace` loop/wall-clock limits).
- **Monotone QA Gate**: Every repair checkpoint is scored; regressions automatically roll back to the highest-scoring `.blend` checkpoint.

---

## 6 GB VRAM & Disk Tuning Notes

- **Models (tuned for 6 GB RTX 4050 + 32 GB System RAM)**:
  - **Default `[models.low]` Tier (`default_model_tier = "low"`)**: `gemma-4-E2B-it-Q4_K_M.gguf` + `mmproj-gemma-4-E2B-it-f16.gguf` (`-fa on -ctk q8_0 -ctv q8_0 -c 4096 -ngl 99 --parallel 1`, `min_free_vram_mb = 2800`, `allow_exec_bpy = false`).
  - **`[models.somi_d1_omni]` Fast Stage-5 Visual Auditor Tier**: Pairs `gemma-4-E2B-it-Q4_K_M.gguf` (coder/planner) with our fine-tuned **`LiquidAI/d1-omni-600M` v2** single-pass multimodal decision model (`0.32s`, `1.37 GB` VRAM, `76.25%` blind eval acc, `100%` real orientation acc) + deterministic `10 ms` pixel checks (`missing_material`, `glare_blowout`, `uv_border_flash`). Pretrained decision weights & model cards: [`nikeshthapa255/somi-adversarial-review-decision`](https://huggingface.co/nikeshthapa255/somi-adversarial-review-decision) (and GGUF VLM: [`nikeshthapa255/somi-adversarial-review`](https://huggingface.co/nikeshthapa255/somi-adversarial-review)).
  - **`[models.high]` Tier**: `Qwen2.5-Coder-7B-Instruct-Q4_K_S.gguf` (~4.3–4.5 GB) + `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf` (~2.5–3.0 GB total) with `-fa on -ctk q8_0 -ctv q8_0 -c 8192 -ngl 26 --parallel 1` (`min_free_vram_mb = 4400`, `allow_exec_bpy = true`). Contact sheets are capped at `<= 1344x896` so image tokens stay comfortably within context.
  - **Image-to-3D**: `Hunyuan3D-2mini-paint` / `Hunyuan3D-2mini` / `TripoSR` run via `F:\byte-dev-img2-3d\.venv\Scripts\python.exe` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and exit before Cycles baking begins.
- **Drive Placement**: All models (`F:\models\gguf`), caches (`F:\byte-dev-img2-3d\.cache`), temp files (`F:\tmp`), and run artifacts (`F:\Ai model harness\artifacts`) live on `F:\` to avoid filling `C:\`.

---

## Quickstart

### Option A — Interactive Colab / Studio Notebook (Recommended)

Open the minimal 4-cell Google Drive Colab notebook powered by [`src/harness/studio.py`](./src/harness/studio.py) (**3D Harness Studio** — 1-click setup, presets + 3-model selectors, `Hunyuan3D-2.1 Full PBR` (`768 px` paint + `spandrel` RealESRGAN) / `Hunyuan3D-2.0 Octree 512` / `TRELLIS` / `Hunyuan3D-2mini` / `TripoSR`, `INPUT_IMAGE_SIZE` selector, vision auto-prompting, 3-loop Somi Jev review, and opt-in Cell 4 download):
- **[Open `3d_harness_studio.ipynb` in Google Colab](https://colab.research.google.com/drive/1bJIAoiKOZxqnsl3qx2tSKbwxWW-yVXGm)**

### Option B — Local CLI (`uv`)

Activate or run with the project's `uv` environment in `F:\Ai model harness`:

```powershell
# 1. Verify tools, GGUF models, GPU VRAM, RAM, and disk space
uv run harness doctor

# 2. Generate a 3D asset from a text prompt (procedural / hybrid)
uv run harness generate "stylized wooden treasure chest with iron bands" `
  --engine gltf_opengl `
  --poly-budget 15000 `
  --format glb

# 3. Generate a production-ready 3D asset from an input image
uv run harness img23d "F:\Ai model harness\inputs\chair.png" `
  --prompt "mid-century oak armchair" `
  --backend hunyuan2mini_paint `
  --delight `
  --engine unreal_dx `
  --poly-budget 12000

# 4. Run standalone geometric QA + contact sheet render on an existing mesh or .blend
uv run harness qa "F:\Ai model harness\artifacts\run_001\exports\asset.glb" `
  --poly-budget 15000 `
  --watertight

# 5. Resume an interrupted or failed run from its last completed stage
uv run harness resume <run_id>
```

---

## CLI Reference

| Command | Purpose |
| --- | --- |
| `harness doctor` | Checks Blender 4.3.2, `llama-server.exe`, GGUF/`[models.*]` tiers, `[stylizer]` config, `conversations/`/`scratch/`/`benchmarks/` dirs, `img23d` venv, GPU VRAM (`nvidia-smi`), system RAM, and `C:\`/`F:\` free space (`--probe-versions`, `--config`). |
| `harness generate "<prompt>"` | Full 6-stage text-to-3D pipeline (`--model-tier low\|high`, `--engine`, `--poly-budget`, `--skip-vlm`, `--rig`, `--format`, `--config`). |
| `harness img23d <image_path>` | Image-to-3D pipeline with productionization, baking, QA, VLM critique, and export (`--backend`, `--detail-backend`, `--bare-first/--no-bare-first`, `--delight`, `--octree-res auto\|256\|384`, `--stylize-input none\|clean_studio\|pixar`, `--model-tier`, `--prompt`, `--engine`, `--poly-budget`, `--skip-vlm`, `--rig`, `--format`, `--config`). |
| `harness qa <mesh_or_blend_path>` | Standalone deterministic geometric QA + multi-view contact sheet render (`--poly-budget`, `--watertight/--no-watertight`, `--out-dir`, `--config`). |
| `harness resume <run_id>` | Resumes a saved run from `artifacts/<run_id>/manifest.json` (`--model-tier`, `--skip-vlm/--no-skip-vlm`, `--config`). |
| `harness bench --model-tier low\|high` | Runs the sequential evaluation benchmark suite (`--case`, `--split eval\|holdout`, `--img23d-backend`, `--skip-vlm/--no-skip-vlm`, `--cases-path`, `--config`) with strict non-degraded & VLM pass gating and writes turn-telemetry reports to `benchmarks/results/`. |

---

## Development & Tests

Run the fast, pure-Python unit test suite (no GPU, LLM, or Blender required):

```powershell
uv run --extra dev pytest
```

---

## EGM Repository Blueprint

### Subdirectories & System Boundaries
- [src](./src/README.md): Host-side `harness` package (`ProductionPipeline`, `BenchmarkRunner`, `GpuLeaseManager`, `Win32JobObject`, `RunStore` managing `artifacts/`, `conversations/`, and `scratch/`, `HarnessConfig`/`ModelProfile`/`StylizerConfig`, versioned `schemas`, `cli`, and `llm`/`blender`/`img23d` adapters including `ImageStylizer`).
- [python](./python/README.md): External-runtime worker packages (`blender_bridge` JSON-RPC server + sandbox + Tier-1 handlers, and `img23d_worker` one-shot CUDA CLI).
- [Design Document (`local_3d_production_harness.md`)](./docs/designs/local_3d_production_harness.md): Architecture, v1 model-tier switching (`low`/`high`), bare-first Img23D, `conversations/` + `scratch/` layout, and benchmark design.
- [Designs Sitemap](./docs/designs/SITEMAP.md): Index of repository design documents.
- [Benchmark Cases (`cases.toml`)](./benchmarks/cases.toml): Declarative evaluation benchmark suite (`bench_01_procedural_crate`, `bench_02_img23d_bare_prop`, `bench_03_qa_repair_loop`, `bench_04_img23d_clean_studio`) across `eval` and `holdout` splits.
- [Hardware Limits & Profiles (`HARDWARE_LIMITS_AND_PROFILES.md`)](./docs/HARDWARE_LIMITS_AND_PROFILES.md): Empirically measured RTX 4050 6 GB telemetry, hard limits, `F:\` isolation, and copy-paste CLI golden recipes.
- [Lessons Learned (`6e5f1cf8`)](./docs/LESSONS_LEARNED_6e5f1cf8.md): Measured RTX 4050 6 GB VRAM recipes, failure modes, and mandatory design rules from prior production runs.

### Global Invariants
- **Single-Consumer GPU Lease (`[src/harness/gpu_lease.py:GpuLeaseManager.acquire]`)**: Only one CUDA workload (`plan_llm`, `stylizer` when `ImageStylizer.requires_gpu("pixar")` is `True`, `img23d`, `img23d_detail`, `base_gen_llm`, `cycles_bake`, `geo_repair_llm`, `vlm_critique`, `visual_repair_llm`) holds VRAM at a time, gated by `nvidia-smi` free-VRAM thresholds (`ModelProfile.min_free_vram_mb` for LLM/VLM, `StylizerConfig.min_free_vram_mb` for local diffusers stylization) and thermal hysteresis (`82` C max, `68` C cooldown target).
- **Job-Object Process Teardown (`[src/harness/gpu_lease.py:Win32JobObject]`)**: All spawned `llama-server.exe`, headless `blender.exe`, and `img23d_worker` processes bind to `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`.
- **Model-Tier & Sandbox Guard (`[src/harness/config.py:HarnessConfig.resolve_model_profile]`, `[src/harness/pipeline.py:ProductionPipeline._apply_agent_action]`, `[python/blender_bridge/sandbox.py:exec_sandboxed_bpy]`)**: `low`/`high` tiers switch via `[src/harness/llm/client.py:LocalLlmClient.start_profile]`; when `ModelProfile.allow_exec_bpy` is `False`, `exec_bpy` is rejected before reaching Blender; when `True`, Tier-2 `exec_bpy` code is AST-validated (`bpy`, `bmesh`, `mathutils`, `math`, `itertools` only; no `_`-prefixed attributes), receives pre-populated `math`/`bpy`/`bmesh`/`mathutils` globals, and runs under a `sys.settrace` deadline.
- **Authenticated CPU/GPU Blender Split (`[src/harness/blender/supervisor.py:BlenderSupervisor]`, `[python/blender_bridge/bridge.py:BlenderBridgeServer]`, `[python/blender_bridge/ops_mesh.py:handle_retopo_mesh]`, `[python/blender_bridge/ops_mesh.py:handle_unwrap_pack_uvs]`, `[python/blender_bridge/ops_bake.py:handle_bake_pbr_maps]`, `[python/blender_bridge/qa_validate.py:handle_validate_qa]`)**: The persistent Blender bridge runs with `CUDA_VISIBLE_DEVICES=""`, clears default startup objects on boot (unless `--keep-default-scene` is set), and authenticates 4-byte `<I` length-prefixed JSON-RPC frames with `BLENDER_BRIDGE_TOKEN`; `*_highpoly` backups and `*_LOD*` meshes are tagged and hidden from viewport/render and auto-excluded by `qa_validate.py` and `ops_render.py`; `handle_retopo_mesh` checks QuadriFlow `ret == {"FINISHED"}` and `tris <= 1.15x target_tris` before falling back to `_run_decimate_collapse` + `_cleanup_after_decimate`; `handle_unwrap_pack_uvs` cascades through `smart_project` -> `conformal_fallback` -> `lightmap_fallback` / `_assign_disjoint_face_grid_uvs` so `uv_overlap_faces_after == 0`; `validate_qa` supports `check_primary_dim_only`/`primary_dim_axis` for `img23d` silhouettes; and isolated Cycles bakes temporarily unhide `lowpoly`/`highpoly` and restore visibility in `finally:`.
- **Rigging, Bare-First, Stylizer & Monotone Repair Gate (`[src/harness/pipeline.py:ProductionPipeline]`, `[src/harness/img23d/stylizer.py:ImageStylizer]`, `[python/blender_bridge/ops_mesh.py:handle_import_asset]`, `[src/harness/artifacts.py:RunStore.record_qa]`, `[python/img23d_worker/worker.py:apply_cutout_hygiene]`, `[python/img23d_worker/worker.py:apply_clean_studio_stylization]`)**: `auto_rig_humanoid` and rigging checks execute only when `rig=True` (`--rig`); bare-first meshes without vertex colors or custom materials receive a neutral mid-gray `Principled BSDF` via `apply_default_base_color`, while character/organic assets bake with `roughness_base=0.72, metallic_base=0.0` + `matte_fabric` + `lock_agx=True` and trigger CPU albedo delighting automatically when `_albedo_has_specular_hotspots` exceeds `5%`; `ImageStylizer` routes `--stylize-input pixar` across `[stylizer].external_cmd`, `local_diffusers` (`worker.py --stylize-only`), or `clean_studio_fallback`; `worker.py` runs `apply_cutout_hygiene` (largest foreground component, 1-2 px erosion/defringe, `#E5E7EB` pad), optional `apply_clean_studio_stylization`, resets `torch.set_default_device(None)` around `mmgp.offload.profile`, and restores `_run_hunyuan_paint` monkeypatches in `finally:`; `_stage_geo_qa` rejects premature `finish` while violations remain, deduplicates repeated repair actions, and rolls back to `store.best_blend_path` whenever a candidate repair lowers `qa.score`.
- **Turn & Scratch Separation (`[src/harness/artifacts.py:RunStore]`)**: Every run persists `history.jsonl` + `summary.md` under `conversations/<run_id>/` and transient renders, raw Img23D outputs, and temp scripts under `scratch/<run_id>/`, keeping `artifacts/<run_id>/` clean for checkpoints, baked textures, and final exports.

### Global Side Effects
- Creates and updates run directories under `HarnessConfig.artifacts_dir`, turn logs under `HarnessConfig.conversations_dir`, transient renders/raw meshes/scripts under `HarnessConfig.scratch_dir`, and benchmark reports under `HarnessConfig.benchmarks_dir / "results"`.
- Spawns local subprocesses (`blender.exe`, `llama-server.exe`, `nvidia-smi`, and `img23d_python`), opens loopback TCP/HTTP sockets, and pins caches/temp files to `F:\` (`F:\tmp`, `<img23d_repo_root>/.cache`).

### System Verification
- Run: `F:\Ai model harness\.venv\Scripts\python.exe -m pytest tests/ -v`
