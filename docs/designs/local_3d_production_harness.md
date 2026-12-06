# Local 3D Production Asset Harness (Python + Blender + Local LLM/VLM + Image-to-3D)

*   **Author:** sharanya
*   **Status:** Implemented
*   **Date:** 2026-12-06

--------------------------------------------------------------------------------

## Overview

This document defines the architecture and implementation specification for a local, Python-orchestrated 3D asset production harness running on Windows 11 with a single consumer GPU (NVIDIA RTX 4050 Laptop, 6 GB VRAM, 31.73 GB RAM, `F:\` primary storage). The harness coordinates headless Blender 4.3.2, interchangeable local language and vision-language models across `low` (configured with `gemma-4-E2B-it-Q4_K_M.gguf` via `llama-server`, and supporting Ollama tags such as `gemma4:e2b`) and `high` (`Qwen2.5-Coder-7B-Instruct-Q4_K_S.gguf` + `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf`) tiers, and local Image-to-3D generators (`Hunyuan3D-2mini-paint`, `Hunyuan3D-2mini`, `TripoSR`) behind a single versioned interaction schema to turn text prompts or reference images into engine-ready 3D assets (`.glb`, `.fbx`, `.usd`) that pass deterministic geometric checks and multi-view visual inspection.

## The Problem

Generating 3D assets locally from text or reference images fails to produce engine-ready output for six reasons:

1.  **Raw Image-to-3D meshes are unusable in production**: Models such as `TripoSR` and `Hunyuan3D-2mini` output dense, unstructured triangle soup (50k–1M+ faces) with arbitrary scale, off-center pivots, non-manifold edges, vertex-only colors or fragmented UVs, and baked-in lighting shadows.
2.  **Model lock-in breaks iteration across hardware tiers**: Hardcoding prompt formats, tool payloads, or backend CLI flags prevents switching cleanly between fast low-VRAM models (`gemma-4-E2B-it` / `gemma4:e2b`, `TripoSR`) and higher-capacity models (`Qwen2.5-Coder-7B`, `Hunyuan3D-2mini + Paint`, or future generators).
3.  **Unconstrained local LLM code generation breaks Blender scenes**: Local models emit malformed JSON or hallucinated `bpy` APIs, leave loose geometry or unapplied transforms behind, leave default startup objects in the scene, and can execute unsafe Python when given unconstrained `exec` access.
4.  **Concurrent GPU workloads OOM on 6 GB VRAM**: Running an LLM, a VLM, Image-to-3D diffusion, and Cycles GPU baking without strict process teardown causes out-of-memory crashes, PCIe spilling, zombie CUDA contexts, and laptop GPU thermal throttling above 82°C.
5.  **Static renders hide production defects**: Experience from prior Image-to-3D character work (`6e5f1cf8`) showed that canonical static angles miss UV-border blink flashes, neck-turn shading seams, lip/tongue clipping, fused accessories (glasses), and facial decimation damage.
6.  **System drive exhaustion on `C:\`**: Default Rust, MSVC, Hugging Face, PyTorch, `uv`, and Blender caches target `C:\` (~17–20 GB free), risking build and pagefile failures unless isolated onto `F:\` (~138+ GB free).

The harness solves this by running a deterministic 6-stage state machine in Python 3.12 (`uv`) backed by one provider-agnostic interaction schema (`SCHEMA_VERSION = "1.0"`), an exclusive GPU lease with Win32 Job Object teardown, a bare-asset-first generation pass with optional secondary detail Image-to-3D backends, typed Blender mesh/retopo/bake/QA operators alongside a restricted AST sandbox, persistent `conversations/` and `scratch/` folders for full chat/run history, and deterministic geometric + VLM critique gates with automatic `.blend` rollback.

## Goals

*   **G1 — Engine-ready production output (`gltf_opengl` default)**: Default to `.glb` with `+Y` OpenGL MikkTSpace tangents (with `unreal_dx` `-Y`, `unity`, `godot`, `.fbx`, and `.usd` selectable), metric scale (`1 BU = 1 m`), applied transforms, defined pivot (`bottom_center` or `centroid`), manifold topology within a configurable triangle budget, non-overlapping `[0, 1]` UVs, `Non-Color`-verified PBR maps (`Albedo`, `Normal`, `AO`, `Roughness`, `Metallic`, `ORM`), and optional hidden LOD1/LOD2 meshes + explicit `--rig` 4-bone-limited humanoid rigs.
*   **G2 — Model-tier switching and versioned provider-agnostic schema**: Support switching between `low` (`gemma-4-E2B-it-Q4_K_M.gguf` or Ollama `gemma4:e2b`) and `high` (`Qwen2.5-Coder-7B` + `Qwen2.5-VL-3B`) tiers, as well as combining `hunyuan2mini_paint` and `triposr`, through one consistent versioned interaction schema (canonical JSON Schema / Pydantic v2 contract, protobuf-compatible field layout) so swapping providers requires zero pipeline changes.
*   **G3 — Bare-asset-first Image-to-3D and combined backend workflow**: Generate bare base geometry first (stripped of detachable accessories, assigning a neutral mid-gray `Principled BSDF` base color when untextured) before attaching separate hard-surface accessories or running a secondary `detail_backend` pass.
*   **G4 — Zero-OOM, thermally bounded 6 GB VRAM execution**: Enforce strictly sequential GPU stages (`nvidia-smi` free-VRAM gate `>= ModelProfile.min_free_vram_mb` for LLM/VLM and `>= 4000 MiB` for Img23D/Cycles, thermal ceiling `<= 82°C` with `<= 68°C` cool-down hysteresis, `CUDA_VISIBLE_DEVICES=""` on the persistent Blender daemon, and `Win32JobObject` `KILL_ON_JOB_CLOSE` process teardown).
*   **G5 — Full `F:\` disk isolation and reuse of existing local tooling**: Reuse installed Blender 4.3.2 and `F:\byte-dev-img2-3d\.venv` without mutating that virtual environment; store `.venv`, `llama-server`, GGUF weights, caches, and run data strictly on `F:\`.
*   **G6 — Deterministic geometric QA, `6e5f1cf8` guardrails, and bounded visual repair**: Catch topology, normal, transform, UV, material colorspace, and bone-weight defects deterministically at zero LLM cost; protect hero vertex groups (`Face_Hero`) from global decimation; preserve per-loop UVs during welding; exclude hidden `*_highpoly` backups and `*_LOD*` meshes from QA/renders; lock `AgX - Medium High Contrast` + fast EEVEE Next defaults; include wireframe, UV layout, and macro panels in VLM contact sheets; and cap repair loops at 3–4 iterations with monotone `.blend` rollback.
*   **G7 — Persistent `conversations/`, `scratch/`, and resumable checkpoints**: Log full chat/turn history (user prompts, LLM/VLM requests and responses, tool calls, QA diffs) under `conversations/<run_id>/`, isolate temporary renders/scripts/intermediate meshes under `scratch/<run_id>/`, and persist final outputs and `.blend` checkpoints under `artifacts/<run_id>/` so any run can be audited or resumed via `harness resume <run_id>`.
*   **G8 — Minimal expandable evaluation benchmark**: Include a 3-case repeatable benchmark suite (`harness bench`) measuring QA pass rate, `qa.score`, repair iterations, rollbacks, active wall time, cooldown wait time, peak VRAM, and peak GPU temperature across `low` and `high` model tiers and Image-to-3D backends.

## Non-Goals

*   **NG1 — No Rust/MSVC build toolchain**: The orchestrator is written in Python 3.12 (`uv`), avoiding VS C++ Build Tools (~8.5 GB) and Cargo compilation load on CPU, RAM, and `C:\`.
*   **NG2 — No cloud API dependency for core generation**: Core LLM, VLM, Image-to-3D, and Blender stages run locally without external inference APIs.
*   **NG3 — No concurrent multi-model GPU residency**: Running LLM, VLM, Image-to-3D, and Cycles simultaneously on a single 6 GB GPU is out of scope.
*   **NG4 — No full editorial video/animation suite**: Scene editing, lip-sync audio pipelines, and automatic unrequested rigging on character prompts are out of scope (humanoid rigging with 4-bone weight limits runs only when explicitly requested via `--rig`).
*   **NG5 — No mutation of `F:\byte-dev-img2-3d\.venv`**: The harness invokes that environment as a read-only subprocess runtime.

## Open Questions

*   None currently open. (Protobuf `.proto` export is parked under Future Improvements; pure Pydantic v2 flattened JSON Schema is the canonical v1 interaction contract.)

## Critical User Journeys (CUJs)

### CUJ 1: Text-to-Production-3D Asset (`harness generate`)

*   **Given**: `harness doctor` passes (Blender 4.3.2, configured `low`/`high` `ModelProfile` tiers, and free VRAM meeting the tier threshold on `F:\`).
*   **When**: The user runs `harness generate "weathered wooden crate with iron corner brackets" --model-tier low --poly-budget 8000`.
*   **Then**:
    1.  The harness initializes `conversations/<run_id>/` (`history.jsonl`, `summary.md`), `scratch/<run_id>/` (`renders/`, `img23d_raw/`, `tmp_scripts/`), and `artifacts/<run_id>/` (`manifest.json`, `spec.json`, `run_options.json`, `steps/`, `checkpoints/`, `textures/`, `exports/`).
    2.  The active LLM plans an `AssetSpec` through the versioned interaction schema (with Z-up `[width_x_m, depth_y_m, height_z_m]` bounds) and builds bare base geometry via Tier-1 typed Blender ops (and sandboxed `exec_bpy` when `profile.allow_exec_bpy` is `True`).
    3.  Blender normalizes metric scale/pivot, cleans geometry, unwraps/packs UVs, bakes PBR maps (`+Y` OpenGL normals by default) in an isolated Cycles GPU pass, and runs `validate_qa`.
    4.  If geometric QA fails, the LLM repairs defects up to `max_geo_qa_repairs` with exact prior failure/rollback feedback and automatic rollback if `qa.score` drops; every turn is appended to `conversations/<run_id>/history.jsonl`.
    5.  Blender renders canonical views + macro + wireframe + UV layout into `scratch/<run_id>/renders/` and stitches a `<= 1344x896` contact sheet at `artifacts/<run_id>/contact_sheet.png`; the VLM inspects it under an exclusive GPU lease.
    6.  A clean `.glb` with MikkTSpace tangents and finalized `manifest.json` + `summary.md` are written, and VRAM returns to idle baseline.

### CUJ 2: Bare-First Image-to-Production-3D Asset (`harness img23d`)

*   **Given**: A reference image on disk and `F:\byte-dev-img2-3d\.venv` with cached `Hunyuan3D-2mini`/`Paint` and `TripoSR` weights.
*   **When**: The user runs `harness img23d input.png --backend hunyuan2mini_paint --detail-backend triposr --bare-first --poly-budget 15000`.
*   **Then**:
    1.  The isolated `img23d_worker` runs background removal (`bria-rmbg`), optional delighting, and bare-asset 3D reconstruction using the configured backend(s) through the versioned `Img23dRequest`/`Img23dResult` contract, resetting `torch.set_default_device(None)` around `mmgp.offload.profile` and exiting after each call to free 100% of CUDA VRAM.
    2.  Headless Blender clears the startup scene, imports the bare base mesh (`clear_scene=True`, assigning a neutral mid-gray `Principled BSDF` base color if untextured via `apply_default_base_color`), normalizes scale/pivot, cleans topology while preserving UVs, retopologizes (with QuadriFlow collapse fallback, optional `Face_Hero` protection, and hidden `is_highpoly_backup` storage), unwraps UVs, triangulates (`FIXED`) for tangent parity, and bakes sequential Cycles PBR maps (`Albedo`, `Normal`, `AO`, `ORM`) plus optional CPU de-lighting, explicit `--rig` rigging, and hidden `is_lod` LODs.
    3.  Deterministic geometric QA and VLM critique validate the asset, logging full history to `conversations/<run_id>/` before exporting `.glb` (`gltf_opengl` default).

### CUJ 3: Standalone Asset QA, History Audit & Resume (`harness qa` / `harness resume`)

*   **Given**: An existing `.glb`/`.fbx`/`.blend` file or an interrupted run under `artifacts/<run_id>/` with chat logs in `conversations/<run_id>/`.
*   **When**: The user runs `harness qa asset.glb --poly-budget 12000` or `harness resume <run_id> --model-tier high`.
*   **Then**:
    1.  `harness qa` runs deterministic `validate_qa` and exports multi-view + macro + wireframe + UV layout images + `contact_sheet.png` into `scratch/qa_<stem>_<timestamp>/` (or `--out-dir`), printing structured violations and score without loading an LLM.
    2.  `harness resume` loads `manifest.json`, `run_options.json`, `conversations/<run_id>/history.jsonl`, and the highest-scoring `.blend` checkpoint, allowing the user to switch model tiers (e.g. `--model-tier high`) at the next incomplete stage.

### CUJ 4: Model & Backend Evaluation Benchmark (`harness bench`)

*   **Given**: `harness doctor` passes and `benchmarks/cases.toml` defines 3 seed cases.
*   **When**: The user runs `harness bench --model-tier low` and `harness bench --model-tier high`.
*   **Then**:
    1.  Each case executes strictly sequentially under `GpuLeaseManager` thermal and VRAM gates.
    2.  `BenchmarkRunner` writes `benchmarks/results/<bench_id>.json` and `benchmarks/results/<bench_id>.md` recording pass/fail, `qa.score`, `vlm_score`, repair attempts, rollbacks, active wall time, cooldown wait time, peak VRAM, and peak GPU temperature.

## Technical Plan (Architecture)

### 1. High-Level System Architecture & Pipeline Flowchart

```mermaid
flowchart TD
    Start["User Input (CLI or harness bench)"] --> Init["Initialize RunStore: conversations, scratch, artifacts"]
    Init --> PlanLease["Acquire GpuLease (VRAM at least tier min, Temp at most 82C)"]
    PlanLease --> Plan["Stage 1: Plan AssetSpec v1 via ModelProfile (low or high)"]
    Plan --> ReleasePlan["Release GpuLease and Log ConversationTurn"]
    ReleasePlan --> Route{"pipeline_route?"}

    Route -- "procedural_bpy" --> ProcLease["Acquire GpuLease (Coding Profile)"]
    ProcLease --> ProcGen["Stage 2A: Clear Scene + AgentAction Loop (Tier-1 Ops / Sandboxed exec_bpy)"]
    ProcGen --> ReleaseProc["Release GpuLease and Save Checkpoint"]

    Route -- "img23d or hybrid" --> ImgLease["Acquire GpuLease (Img23D One-Shot Worker)"]
    ImgLease --> ImgGen["Stage 2B: Bare-First Img23D (hunyuan2mini_paint or triposr, mmgp profile 4)"]
    ImgGen --> ImgExit["Worker Exit (0 MiB VRAM) + clear_scene and import_asset"]
    ImgExit --> DetailCheck{"detail_backend configured?"}
    DetailCheck -- "Yes" --> ImgLease2["Acquire GpuLease -> Secondary Img23D Pass -> Import"]
    DetailCheck -- "No" --> Prod["Stage 3: CPU Blender Productionize"]
    ImgLease2 --> Prod
    ReleaseProc --> Prod

    Prod --> ProdSteps["Normalize Metric and Pivot -> Cleanup -> Retopo (QuadriFlow / Decimate) -> UV Pack"]
    ProdSteps --> BakeLease["Acquire GpuLease -> Isolated Cycles Child (Unhide Backups, Bake, Restore) -> JobObject Kill"]
    BakeLease --> PostBake["CPU Albedo Delight -> PBR Material (AgX) -> Rig (when --rig) and Hidden LODs"]
    PostBake --> GeoQA["Stage 4: Deterministic validate_qa (Excludes Backups and LODs, 0 LLM Cost)"]

    GeoQA --> GeoCheck{"qa.passed?"}
    GeoCheck -- "No and repairs below max" --> GeoRepair["Acquire GpuLease -> Coding LLM Repair (with last_feedback) -> Re-Validate"]
    GeoRepair --> Rollback{"score improved?"}
    Rollback -- "No" --> Restore["Rollback to store.best_blend_path"]
    Rollback -- "Yes" --> SaveBest["Record store.best_blend_path"]
    Restore --> GeoQA
    SaveBest --> GeoQA

    GeoCheck -- "Yes or budget hit" --> Render["Stage 5: Fast EEVEE Next Multi-View + Macro + Wireframe + UV -> Contact Sheet"]
    Render --> VlmCheck{"skip_vlm or no vision?"}
    VlmCheck -- "No" --> VlmLease["Acquire GpuLease (VLM Profile) -> VisualCritique v1 -> Release"]
    VlmLease --> VlmPass{"critique.passed?"}
    VlmPass -- "No and visual_repairs below max" --> VisRepair["Acquire GpuLease -> Coding LLM Visual Repair -> Re-Run Stage 4"]
    VisRepair --> GeoQA
    VlmPass -- "Yes or budget hit" --> Export["Stage 6: Export .glb (MikkTSpace +Y Default) / .fbx / .usd + Finalize manifest.json"]
    VlmCheck -- "Yes" --> Export
```

### 2. End-to-End Runtime Sequence Diagram (Strict Sequential GPU Leasing)

```mermaid
sequenceDiagram
    autonumber
    participant User as CLI / BenchmarkRunner
    participant Pipe as ProductionPipeline (FSM)
    participant Lease as GpuLeaseManager (nvidia-smi + JobObj)
    participant LLM as LocalLlmClient (llama-server / Ollama)
    participant Img as Img23dRunner (worker.py)
    participant Bl as BlenderSupervisor (CPU Daemon + Isolated Cycles)
    participant Store as RunStore (conversations, scratch, artifacts)

    User->>Pipe: Run request (prompt / image, model_tier, bare_first, backends)
    Pipe->>Store: init_run() -> create conversations, scratch, artifacts

    rect rgb(235, 245, 255)
        Note over Pipe,LLM: Stage 1 - Plan (Exclusive GPU Lease)
        Pipe->>Lease: acquire("plan_llm", profile.min_free_vram_mb, max_temp_c=82)
        Lease-->>Pipe: GpuLease granted
        Pipe->>LLM: start_profile(profile, role="coder") + chat_json(AssetSpec v1)
        LLM-->>Pipe: AssetSpec (schema_version="1.0") + last_call_meta
        Pipe->>LLM: stop_model() (Win32JobObject kill / keep_alive=0)
        Pipe->>Lease: release()
        Pipe->>Store: save spec.json + append_turn(ConversationTurn)
    end

    rect rgb(245, 240, 255)
        Note over Pipe,Img: Stage 2B - Bare-First Image-to-3D (If img23d or hybrid)
        Pipe->>Lease: acquire("img23d", min_free_vram=4000, max_temp_c=82)
        Lease-->>Pipe: GpuLease granted
        Pipe->>Img: generate(Img23dRequest v1 -> scratch/run_id/img23d_raw/)
        Img-->>Pipe: IMG23D_RESULT (Img23dResult v1, peak_vram_mb) + Process Exit (0 MiB)
        Pipe->>Lease: release()
        Pipe->>Bl: call("clear_scene") + call("import_asset", {path, clear_scene: true, apply_default_base_color: bare_first})
        Bl-->>Pipe: preferred_mesh_names + raw stats
    end

    rect rgb(235, 250, 240)
        Note over Pipe,Bl: Stage 3 - Productionize (CPU Blender + Isolated Cycles GPU)
        Pipe->>Bl: call(normalize -> cleanup_mesh -> retopo_mesh -> unwrap_pack_uvs)
        Bl-->>Pipe: lowpoly + hidden highpoly backup checkpoint saved
        Pipe->>Lease: acquire("cycles_bake", min_free_vram=4000)
        Pipe->>Bl: run_isolated_cycles_op(blend, "bake_pbr_maps", {target_engine})
        Bl-->>Pipe: Albedo/Normal(+Y or -Y)/AO/ORM PNGs + Child JobObject Kill (0 MiB)
        Pipe->>Lease: release()
        Pipe->>Bl: call(delight_albedo_cpu -> build_pbr_material -> rig if rig=True / hidden LODs)
        Bl-->>Pipe: productionized mesh checkpoint
    end

    rect rgb(255, 248, 235)
        Note over Pipe,Store: Stage 4 - Deterministic Geometric QA and Monotone Rollback
        Pipe->>Bl: call("validate_qa", {poly_budget_tris, require_watertight, check_rigging: rig})
        Bl-->>Pipe: QaReport (schema_version="1.0", passed, score, violations)
        Pipe->>Store: record_qa(score, checkpoint_path) + append_turn(qa_delta)
        opt not qa.passed and repairs below max_geo_qa_repairs
            Pipe->>Lease: acquire("geo_repair_llm")
            Pipe->>LLM: chat_json(AgentAction v1 with violations and last_feedback)
            LLM-->>Pipe: AgentAction (tier1_op or sandboxed exec_bpy if allow_exec_bpy)
            Pipe->>LLM: stop_model()
            Pipe->>Lease: release()
            Pipe->>Bl: execute AgentAction -> re-run validate_qa
            alt score regressed
                Pipe->>Bl: load_checkpoint(store.best_blend_path)
            end
        end
    end

    rect rgb(255, 240, 245)
        Note over Pipe,LLM: Stage 5 - Multi-View Render and VLM Visual Critique
        Pipe->>Bl: call("render_multiview", {include_wireframe: true, include_macro: true}) + export_uv_layout
        Bl-->>Pipe: scratch/run_id/renders/*.png -> stitched max 1344x896 contact_sheet.png
        Pipe->>Lease: acquire("vlm_critique")
        Pipe->>LLM: start_profile(profile, role="vlm") + critique_renders(VisualCritique v1)
        LLM-->>Pipe: VisualCritique (passed, overall_score, defects[])
        Pipe->>LLM: stop_model()
        Pipe->>Lease: release()
        Pipe->>Store: append_turn(vlm_critique)
    end

    Pipe->>Bl: call("export_asset", {format: "glb", export_tangents: true, include_armature: rig})
    Bl-->>Pipe: artifacts/run_id/exports/name.glb
    Pipe->>Store: finalize manifest.json (completed or degraded) + write summary.md
    Pipe-->>User: RunManifest (exports, best_qa_score, conversation log)
```

### 3. Boundary Schema Contracts (`schema_version = "1.0"`)

All inter-component payloads share a single versioned Pydantic v2 contract in `src/harness/schemas.py` (`SCHEMA_VERSION = "1.0"`). Every schema sent to an LLM/VLM passes through `flatten_json_schema()` to inline `$defs`/`$ref`, convert nullable primitives to `["<type>", "null"]`, and enforce `additionalProperties: false` on structured objects while leaving open `dict[str, Any]` fields (`AgentAction.op_params`) unconstrained for deterministic `llama-server` GBNF and Ollama decoding.

#### Boundary A — Configuration & Provider Selection (`CLI / Config -> Pipeline / LocalLlmClient`)

| Schema | Field | Type | Constraints / Purpose |
| :--- | :--- | :--- | :--- |
| `ModelProfile` | `name` | `str` | Profile identifier (`"low"`, `"high"`, or custom). |
| | `backend` | `"llama_server" \| "ollama"` | Inference driver selected without changing pipeline logic. |
| | `model` | `str` | GGUF path on `F:\models\gguf\` (e.g., `gemma-4-E2B-it-Q4_K_M.gguf` in `harness.toml` `[models.low]`) or Ollama tag (e.g., `"gemma4:e2b"`). |
| | `vlm_model` | `str \| None` | Optional separate VLM GGUF/tag (falls back to `model` if multimodal). |
| | `vlm_mmproj` | `str \| None` | Multimodal projector GGUF path for `llama-server --mmproj`. |
| | `supports_vision` | `bool` | Enables Stage 5 VLM critique under this profile (default `True`). |
| | `ctx_size` / `ngl` | `int` / `int` | Context window (`4096` default, `8192` on `[models.high]`) and GPU layers (`99` on `[models.low]`, `26` on `[models.high]`). |
| | `min_free_vram_mb` | `int` | Pre-flight `nvidia-smi` gate before launching (`2800` on `[models.low]`, `4400` on `[models.high]`). |
| | `allow_exec_bpy` | `bool` | `False` on `[models.low]` to enforce Tier-1 typed ops; `True` on `[models.high]`. |

#### Boundary B — Planning & Agentic Execution (`Pipeline <-> LocalLlmClient`)

```json
// AssetSpec (Stage 1 output — flattened JSON Schema)
{
  "schema_version": "1.0",
  "name": "wooden_crate",
  "prompt": "weathered wooden crate with iron corner brackets",
  "asset_type": "prop_hard_surface",          // prop_hard_surface | prop_organic | character_rigged | environment
  "pipeline_route": "procedural_bpy",         // procedural_bpy | img23d | hybrid
  "target_engine": "gltf_opengl",             // gltf_opengl (+Y) | unreal_dx (-Y) | unity | godot
  "dimensions_m": [0.8, 0.8, 0.8],            // [width_x_m, depth_y_m, height_z_m] Blender Z-up metric bounds
  "poly_budget_tris": 4000,
  "require_watertight": true,
  "bare_first": true,
  "generate_lods": true,
  "export_formats": ["glb"],
  "material_hints": ["aged_pine_wood", "rusted_iron"],
  "parts": ["main_box", "slats", "corner_brackets"],
  "pivot_mode": "bottom_center"               // bottom_center | centroid
}
```

```json
// AgentAction (Stage 2A / Stage 4 / Stage 5 repair turn — flattened JSON Schema)
{
  "schema_version": "1.0",
  "thought": "Normals are inverted on 12 faces; run Tier-1 cleanup_mesh.",
  "action_type": "tier1_op",                  // tier1_op | exec_bpy | finish
  "op_name": "cleanup_mesh",                  // required when action_type == "tier1_op"
  "op_params": {"object_name": "wooden_crate", "preserve_uv_seams": true},
  "bpy_code": null                            // allowed only when action_type == "exec_bpy" and profile.allow_exec_bpy
}
```

#### Boundary C — Image-to-3D Subprocess Contract (`Pipeline <-> Img23dRunner <-> worker.py`)

```json
// Img23dRequest (CLI args / JSON contract passed to worker.py)
{
  "schema_version": "1.0",
  "image_path": "F:\\Ai model harness\\inputs\\prop.png",
  "out_dir": "F:\\Ai model harness\\scratch\\run_001\\img23d_raw\\primary",
  "backend": "hunyuan2mini_paint",            // hunyuan2mini_paint | hunyuan2mini | triposr
  "remove_bg": true,
  "delight": false,
  "bare_first": true,
  "stylize_input": "none",                    // none | clean_studio | pixar
  "octree_res": 256,                          // 256 | 384
  "seed": 42
}

// IMG23D_RESULT stdout line (Img23dResult parsed by Img23dRunner)
{
  "schema_version": "1.0",
  "mesh_path": "F:\\Ai model harness\\scratch\\run_001\\img23d_raw\\primary\\prop_hunyuan2mini_painted.glb",
  "texture_paths": ["F:\\Ai model harness\\scratch\\run_001\\img23d_raw\\primary\\prop_albedo_1024.png"],
  "cutout_path": "F:\\Ai model harness\\scratch\\run_001\\img23d_raw\\primary\\prop_cutout.png",
  "backend": "hunyuan2mini_paint",
  "elapsed_s": 112.4,
  "peak_vram_mb": 2254.0,
  "warnings": []
}
```

#### Boundary D — Framed Blender IPC & Deterministic QA (`Pipeline <-> BlenderSupervisor <-> bridge.py`)

*   **Wire Framing**: 4-byte unsigned little-endian payload length (`struct.pack("<I", len(utf8_bytes))`, max `64 MiB`) followed by UTF-8 JSON-RPC 2.0:
    *   Request: `{"jsonrpc": "2.0", "id": "<uuid>", "method": "<handler>", "params": {...}, "token": "<env BLENDER_BRIDGE_TOKEN>"}`
    *   Response: `{"jsonrpc": "2.0", "id": "<uuid>", "result": {...}}` or `{"jsonrpc": "2.0", "id": "<uuid>", "error": {"code": -32000, "message": "...", "data": {...}}}` (`-32001` on auth mismatch).

```json
// QaReport (returned by validate_qa handler — zero LLM cost)
{
  "schema_version": "1.0",
  "passed": true,
  "asset_name": "wooden_crate",
  "object_count": 1,
  "topology": {
    "vertex_count": 1240, "edge_count": 2480, "face_count": 1242,
    "triangle_count": 2484, "quad_count": 1242, "ngon_count": 0,
    "non_manifold_edge_count": 0, "boundary_edge_count": 0, "wire_edge_count": 0,
    "loose_vertex_count": 0, "loose_face_count": 0, "zero_area_face_count": 0,
    "duplicate_vertex_clusters": 0
  },
  "normals": {"flipped_or_inconsistent_faces": 0, "winding_volume_sign": 1.0},
  "transform_and_scale": {
    "unapplied_transforms": false, "dimensions_meters": [0.8, 0.8, 0.8],
    "min_z_meters": 0.0, "pivot_at_bottom_center": true, "has_nan_or_inf_coords": false
  },
  "uvs": {
    "has_uv_map": true, "uv_layer_count": 1, "missing_uv_faces": 0,
    "out_of_bounds_loops": 0, "has_uv_overlap": false, "uv_coverage_ratio": 0.78
  },
  "materials": {
    "material_slot_count": 1, "empty_material_slots": 0, "unassigned_faces": 0,
    "uses_principled_bsdf": true, "missing_image_textures": 0, "non_color_colorspace_errors": 0
  },
  "rigging": null,
  "violations": [],
  "score": 100.0
}
```

#### Boundary E — Visual QA Critique & Conversation History (`VlmReviewer / RunStore`)

```json
// VisualCritique (Stage 5 VLM output over <=1344x896 contact sheet)
{
  "schema_version": "1.0",
  "passed": true,
  "overall_score": 85,                        // 0..100
  "summary": "Proportions match 0.8m crate spec; clean bevels and UV layout.",
  "defects": [
    {
      "view": "MACRO_DETAIL",                 // FRONT | BACK | LEFT | RIGHT | TOP | HERO_3Q | WIREFRAME | MACRO_DETAIL | UV | GENERAL
      "severity": "minor",                    // critical | major | minor
      "category": "uv",
      "description": "Slight UV seam visible on bevel edge.",
      "suggested_fix": "Increase island margin to 0.02 and re-bake normal map."
    }
  ]
}

// ConversationTurn (appended per step to conversations/<run_id>/history.jsonl)
{
  "schema_version": "1.0",
  "turn_index": 4,
  "timestamp_utc": "2026-12-06T08:00:00Z",
  "stage": "geo_qa",
  "role": "assistant",                        // user | system | assistant | tool | qa | vlm
  "model_tier": "low",
  "model_id": "gemma-4-E2B-it-Q4_K_M.gguf",
  "prompt_summary": "Repair 2 flipped normals reported by validate_qa",
  "payload": {"action_type": "tier1_op", "op_name": "cleanup_mesh"},
  "qa_score_before": 78.0,
  "qa_score_after": 100.0,
  "vram_peak_mb": 2650,
  "elapsed_s": 1.84
}
```

#### Boundary F — Evaluation Benchmark Contract (`benchmarks/cases.toml -> BenchmarkRunner -> results/`)

| Schema | Key Fields | Purpose |
| :--- | :--- | :--- |
| `BenchmarkCaseSpec` | `schema_version`, `case_id`, `mode` (`"procedural" \| "img23d" \| "qa_repair"`), `prompt`, `image_path`, `img23d_backend`, `detail_backend`, `bare_first`, `target_engine`, `poly_budget_tris`, `require_watertight`, `min_qa_score`, `skip_vlm` | Declarative case definition loaded from `benchmarks/cases.toml`. |
| `BenchmarkCaseResult` | `schema_version`, `case_id`, `run_id`, `model_tier`, `model_id`, `passed`, `qa_score`, `vlm_score`, `repair_attempts`, `rollbacks`, `active_elapsed_s`, `cooldown_wait_s`, `peak_vram_mb`, `peak_gpu_temp_c`, `export_path`, `conversation_log`, `error` | Single-case telemetry & pass/fail verdict. |
| `BenchmarkReport` | `schema_version`, `bench_id`, `timestamp_utc`, `model_tier`, `cases: list[BenchmarkCaseResult]`, `pass_rate`, `avg_qa_score`, `total_active_s`, `total_cooldown_s` | Persisted to `benchmarks/results/<bench_id>.json` + rendered Markdown scoreboard `<bench_id>.md`. |

### 4. 6-Stage Production State Machine & Resource Control

1.  **Exclusive `GpuLeaseManager` (`src/harness/gpu_lease.py`)**:
    *   Enforces a single async lock across all GPU consumers (`plan_llm`, `base_gen_llm`, `img23d`, `img23d_detail`, `cycles_bake`, `geo_repair_llm`, `vlm_critique`, `visual_repair_llm`).
    *   Before granting a lease, checks `nvidia-smi` for `free_vram_mb >= min_free_vram_mb` and `gpu_temp_c <= 82°C` (entering a cool-down wait until `<= 68°C` if exceeded).
    *   Binds every spawned process (`llama-server.exe`, `blender.exe`, `python.exe` for `img23d_worker`) to a Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) so timeouts, exceptions, or Ctrl-C reclaim 100% of CUDA memory immediately. For Ollama, sends `keep_alive: 0` on release.
2.  **Blender IPC & Headless Main-Thread Pump (`src/harness/blender/` & `python/blender_bridge/`)**:
    *   Persistent Blender 4.3.2 daemon runs with `-b --factory-startup --disable-autoexec` and `CUDA_VISIBLE_DEVICES=""` (0 MB CUDA VRAM). On startup, `bridge.py` clears Blender's default `Cube`, `Light`, and `Camera` objects unless `--keep-default-scene` is passed, and exposes a `clear_scene` RPC handler.
    *   Transport uses 4-byte little-endian (`<I`) length-prefixed JSON-RPC 2.0 over `127.0.0.1:0` (64 MiB frame cap) with `BLENDER_BRIDGE_TOKEN` passed strictly via environment variable.
    *   In `-b` mode, a daemon socket thread pushes requests into `queue.Queue` and the main thread drains it directly (avoiding `-b` `bpy.app.timers` hangs).
    *   **Tier-1 Typed Ops** (`ops_mesh.py`, `ops_bake.py`, `ops_render.py`, `qa_validate.py`) handle `clear_scene` + `apply_default_base_color` on `import_asset`/`cleanup_mesh`, metric/pivot normalization, UV-preserving cleanup, hero-protected decimation (`Face_Hero`), QuadriFlow with `ret != {"FINISHED"}`, `tris > 1.15x target_tris`, volume, and manifold fallback to `_run_decimate_collapse` + `_cleanup_after_decimate`, hidden `is_highpoly_backup` (`*_highpoly`) and `is_lod` (`*_LOD1`/`_LOD2`) tagging and default exclusion, zero-overlap UV packing (`smart_project` -> `conformal_fallback` -> `lightmap_fallback` / `_assign_disjoint_face_grid_uvs` verified by `_count_overlapping_uv_faces`), `Triangulate FIXED` parity, sequential Cycles GPU baking (in a short-lived GPU child via `run_isolated_cycles_op` that temporarily clears `hide_viewport`/`hide_render`/`hide_select`/`hide_get()` on `lowpoly`/`highpoly` and restores visibility in `finally:`), CPU albedo delighting, PBR material presets (`matte_fabric`, `cornea_glass`, `AgX`), explicit `--rig` (`rig=True`) 4-bone-limited humanoid rigging, fast EEVEE Next renders (`~0.55 s/frame`, `include_macro=False` default, auto-excluding backups/LODs/`_Studio*`/`_Harness*`/`hide_render=True`), and deterministic QA scoring (auto-excluding backups/LODs/`_Studio*`/`_Harness*`/`hide_render=True`, with optional `check_primary_dim_only`/`primary_dim_axis`).
    *   **Tier-2 AST Sandbox** (`sandbox.py`) restricts `exec_bpy` to 5 modules (`bpy`, `bmesh`, `mathutils`, `math`, `itertools`), pre-populates `math`, `bpy`, `bmesh`, and `mathutils` in `exec_globals` alongside `rng` and `safe_path`, rejects all `_`-prefixed attributes and banned builtins (`getattr`, `eval`, `exec`, `open`, `__import__`, `type`, `object`), blocks dangerous `bpy` operators/handlers, restricts file paths to `workspace_dir`, and enforces a `sys.settrace` deadline.
3.  **Monotone Quality Gate, Axis Normalization, Stylizer & Isolated Img23D Teardown**:
    *   `validate_qa` computes a continuous `0..100` score and explicit violation list at zero LLM cost (supporting `check_primary_dim_only` and `primary_dim_axis` on `img23d`/`hybrid` silhouettes).
    *   `ProductionPipeline` persists `preferred_mesh_names` (excluding `"Cube"` when candidates exist) in `run_options.json`, normalizes swapped character `[width_x_m, depth_y_m, height_z_m]` bounds via `_normalize_dimensions_m`, resolves `--octree-res auto` via `_resolve_octree_res` (`384` for `head`/`bust`/`portrait`/`face`, else `256`), invokes `ImageStylizer.stylize(StylizerRequest(...))` when `--stylize-input pixar` is selected (acquiring `gpu_lease` only when `requires_gpu("pixar")` is `True`, otherwise running `external_cmd` or `clean_studio_fallback`), bakes character/organic meshes with matte PBR defaults (`roughness_base=0.72`, `metallic_base=0.0`, `material_preset="matte_fabric"`, `lock_agx=True`) and auto-triggers `delight_albedo_cpu` when `_albedo_has_specular_hotspots` exceeds `5%`, gates `auto_rig_humanoid` / `validate_qa(check_rigging=...)` / `export_asset(include_armature=...)` strictly on `rig=True`, bounds repair loops (`max_geo_qa_repairs=4`, `max_visual_qa_repairs=3`), rejects premature `finish` while violations remain, deduplicates repeated repair actions via `_action_signature`, injects a `Violation -> Tier-1 Op` routing table in `_build_geo_repair_messages`, forwards `last_feedback` / `last_visual_feedback` across failures and rollbacks, and rolls back automatically to `store.best_blend_path` if `qa.score` drops.
    *   In `python/img23d_worker/worker.py`, `apply_cutout_hygiene` isolates the largest connected foreground component, erodes/decontaminates 1-2 px border halos, and pads onto `#E5E7EB` before reconstruction (with optional 0-VRAM `apply_clean_studio_stylization` or `--stylize-only` + `--stylize-model-dir` `STYLIZER_RESULT` emission); `_run_standalone_delight`, `_run_hunyuan2mini`, and `_run_hunyuan_paint` reset `torch.set_default_device(None)` around `mmgp.offload.profile` so CUDA default devices do not leak into `EulerAncestralDiscreteScheduler.__init__`, and `_run_hunyuan_paint` wraps `DiffusionPipeline.from_pretrained` and `torch.load` monkeypatches in `try...finally:` restoration.

### 5. Storage Layout (`conversations/`, `scratch/`, `artifacts/`, `benchmarks/`)

All run state resides on `F:\Ai model harness\` (never `C:\`):

```text
F:\Ai model harness\
├── conversations/<run_id>/
│   ├── history.jsonl          # Append-only turn log (role, stage, model_tier, prompt, response, tool_calls, qa_delta, vram_mb, elapsed_s)
│   └── summary.md             # Human-readable turn & decision transcript
├── scratch/<run_id>/
│   ├── renders/               # Individual canonical/macro/wireframe/UV PNGs before stitching
│   ├── img23d_raw/            # Raw cutouts, primary/detail uncleaned GLBs, and albedo PNGs
│   └── tmp_scripts/           # Intermediate exec_bpy scripts (safe to prune)
├── artifacts/<run_id>/
│   ├── manifest.json          # Run state, model profiles used, stage progress, best_qa_score, status
│   ├── spec.json              # Canonical AssetSpec (schema_version="1.0")
│   ├── run_options.json       # Resolved CLI/run options and preferred_mesh_names
│   ├── steps/step_NNN_<stage>/ # Per-step artifacts and metadata
│   ├── checkpoints/           # Named .blend checkpoints (stage2_base.blend, stage3_prebake.blend, etc.)
│   ├── textures/              # Final baked Albedo, Normal, AO, ORM PNGs
│   ├── contact_sheet.png      # Final <=1344x896 multi-view + macro + wireframe sheet
│   └── exports/               # Final .glb (MikkTSpace +Y default), .fbx, .usd + LODs
└── benchmarks/
    ├── cases.toml             # Declarative benchmark suite (3 seed cases, expandable)
    └── results/
        ├── <bench_id>.json    # Machine-readable BenchmarkReport
        └── <bench_id>.md      # Markdown comparison scoreboard
```

### 6. Minimal Expandable Evaluation Benchmark (`harness bench`)

To evaluate `low` (`gemma-4-E2B-it`) against `high` (`Qwen2.5-Coder-7B` + `Qwen2.5-VL-3B`) and compare `triposr` vs `hunyuan2mini_paint` objectively, `benchmarks/cases.toml` defines 3 self-contained seed cases:

1.  **`bench_01_procedural_crate` (Text -> Procedural Hard-Surface Prop)**:
    *   *Task*: Generate a wooden crate with iron corner brackets (`gltf_opengl`, `poly_budget_tris=4000`, `require_watertight=True`, `min_qa_score=80.0`, `skip_vlm=True`).
    *   *Measures*: JSON schema compliance rate, Tier-1 vs `exec_bpy` error rate, `qa.score`, manifoldness, UV coverage, `.glb` export validity, active wall time, cooldown wait, peak VRAM.
2.  **`bench_02_img23d_bare_prop` (Image -> Bare-First Productionized `.glb`)**:
    *   *Task*: Run `F:\byte-dev-img2-3d\inputs\byte_rembg.png` through `triposr` (or overridden `--img23d-backend`), followed by Blender cleanup, retopo, UV pack, sequential Cycles bake, `validate_qa`, and `.glb` export (`min_qa_score=75.0`, `skip_vlm=True`).
    *   *Measures*: Post-productionization `qa.score`, polycount reduction, non-manifold elimination, UV coverage, bake integrity, peak VRAM and GPU temperature across stage handoffs.
3.  **`bench_03_qa_repair_loop` (Deterministic Defect Repair & Rollback)**:
    *   *Task*: Seed a synthetic `defective_cube` `.blend` with 4 injected defects (unapplied non-uniform scale `(1.5, 0.8, 1.2)`, 2 flipped face normals, 2 loose vertices, and removed UV layers) via `DEFECTIVE_CUBE_BPY_CODE`, and run the LLM `geo_qa` repair loop (`min_qa_score=85.0`, `skip_vlm=True`).
    *   *Measures*: Violations resolved per turn, final `qa.score`, rollback behavior on regressive edits, total tokens/latency.

## Non-Functional Requirements

*   **Security & Sandboxing**: Headless Blender launches with `--factory-startup --disable-autoexec` to block embedded `.blend` drivers/scripts. Auth tokens travel only via `BLENDER_BRIDGE_TOKEN` env var (never CLI arguments). `exec_bpy` passes AST allowlisting, restricted builtins, workspace path containment, and a `sys.settrace` step/time cutoff.
*   **Performance, VRAM & Thermal Safety**: Peak VRAM stays `<= 5300 MiB` on the 6 GB RTX 4050 (`gemma-4-E2B-it-Q4_K_M` ~2.96 GB file; `Qwen2.5-Coder-7B Q4_K_S` ~3.95 GB in VRAM with `-fa on -ctk q8_0 -ctv q8_0 -ngl 26`; `Hunyuan3D-2mini` ~2.3 GB under `mmgp profile=4`; `TripoSR` ~1.6 GB). Thermal hysteresis pauses new GPU leases above `82°C` until `<= 68°C`. Persistent Blender daemon uses `0 MiB` CUDA VRAM; EEVEE Next batch renders stay around `0.5–0.6 s/frame`.
*   **Disk Isolation (`F:\` Only)**: `UV_CACHE_DIR`, `HF_HOME`, `HY3DGEN_MODELS`, `TORCH_HOME`, `U2NET_HOME`, `BLENDER_USER_CONFIG`, `TMP`, `TEMP`, `conversations/`, `scratch/`, `benchmarks/`, and `artifacts/` all resolve to `F:\`, leaving `C:\` free space intact.
*   **Rollback & Recovery**: Every mutating Blender step can be rolled back to the highest-scoring `.blend` checkpoint in `artifacts/<run_id>/checkpoints/`, and interrupted runs resume cleanly from `manifest.json` + `run_options.json` + `conversations/<run_id>/history.jsonl`.

## Alternatives Considered

### Alternative A: Rust Orchestrator (`tokio` + `reqwest` + `schemars`)

*   **Pros**: Single static binary, low idle RAM footprint, compile-time type safety for IPC framing and state transitions.
*   **Cons**: Requires installing Visual Studio C++ Build Tools + Windows SDK (~6.5–8.5 GB) and `rustup`/`cargo` on a machine with tight `C:\` space (~17–20 GB free) and adds heavy CPU/RAM compile load during rapid iteration. Still delegates actual Blender (`bpy`) and Image-to-3D (PyTorch) execution to Python subprocesses.
*   **Reason for Rejection**: Rejected by author: Python 3.12 and `uv` avoid MSVC/Cargo build overhead on CPU, RAM, and disk, and match the language used by both Blender and the local Image-to-3D runtime.
*   **Can Still Be Picked Up in Future If**: The harness needs single-binary distribution without a Python runtime, high-concurrency multi-worker orchestration, or a host with ample build-drive space and MSVC/Cargo installed.

### Alternative B: Protobuf (`.proto`) as Single Source of Truth for Interaction Schemas

*   **Pros**: Language-neutral binary/JSON serialization, strict field numbering for long-term backwards compatibility, ready for non-Python services (Rust/Go/C++) without rewriting DTOs.
*   **Cons**: Adds `protoc` toolchain setup and code-generation build steps, and requires generating flattened JSON Schema anyway because `llama-server` GBNF and Ollama `format` consume JSON Schema directly.
*   **Reason for Rejection**: Rejected by author: pure Pydantic v2 models exporting `$ref`-flattened JSON Schema cover both LLM grammar enforcement and 3D backend contracts with lower setup cost; `.proto` generation is parked under Future Improvements.
*   **Can Still Be Picked Up in Future If**: Non-Python clients (Rust, C++, Go) or remote gRPC worker services need to share the exact wire contract and binary framing across languages.

### Alternative C: Persistent FastAPI/Uvicorn Image-to-3D Sidecar

*   **Pros**: Keeps PyTorch weights warm in VRAM across repeated calls, removing ~10–25s model reload time per job.
*   **Cons**: Requires installing `fastapi`/`uvicorn` into `F:\byte-dev-img2-3d\.venv` (violating non-goal NG5), and PyTorch's CUDA allocator retains ~300–600 MiB of cached VRAM contexts on Windows even after `torch.cuda.empty_cache()`, starving subsequent LLM/VLM or Cycles passes on a 6 GB RTX 4050.
*   **Reason for Rejection**: Rejected on 6 GB VRAM safety grounds: a one-shot CLI subprocess bound to a Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) guarantees 100% CUDA memory teardown on process exit without mutating `F:\byte-dev-img2-3d\.venv`.
*   **Can Still Be Picked Up in Future If**: The harness runs on a >=16 GB VRAM GPU (or dedicated second GPU) where a 300–600 MiB retained CUDA context does not crowd out LLM/VLM/Cycles stages, backed by a dedicated harness-owned ML `.venv`.

### Alternative D: Unframed TCP JSON on Fixed Port `9876` (`blender-mcp` Pattern)

*   **Pros**: Directly compatible with the `addon.py` script in `byte-dev-blender-mcp` with zero framing code.
*   **Cons**: Calling `recv(8192)` until `json.loads()` succeeds breaks under TCP stream coalescing or large scene payloads; fixed port `9876` collides when running isolated Cycles bake subprocesses alongside the main daemon; lacks per-session authentication and bundles 8,500+ lines of unrelated cloud APIs.
*   **Reason for Rejection**: Rejected in favor of a lean `bridge.py` using 4-byte little-endian (`<I`) length-prefixed JSON-RPC 2.0 (64 MiB cap) on `127.0.0.1:0` with an environment-variable auth token (`BLENDER_BRIDGE_TOKEN`).
*   **Can Still Be Picked Up in Future If**: An external tool or interactive GUI session strictly requires attaching to an unmodified `byte-dev-blender-mcp` instance on `:9876` (as an optional adapter alongside the framed bridge).

### Alternative E: 16–24 GB Native PBR Image-to-3D Models (`TRELLIS.2`, `Hunyuan3D 2.1`) and 11B+ Vision Models (`Llama 3.2 11B Vision`)

*   **Pros**: Native PBR map synthesis (`Albedo`, `Roughness`, `Metallic`, `Opacity`) and higher single-pass visual reasoning capacity.
*   **Cons**: `TRELLIS.2` (16–24 GB VRAM), `Hunyuan3D 2.1` (10–24 GB VRAM), and `Llama 3.2 11B Vision` (~6.85 GB with `mmproj`) exceed the 4.8–5.3 GiB usable VRAM ceiling of the RTX 4050 Laptop GPU, causing severe PCIe spill or OOM crashes.
*   **Reason for Rejection**: Rejected for current hardware: `gemma-4-E2B-it` (`low`), `Qwen2.5-Coder-7B Q4_K_S` + `Qwen2.5-VL-3B Q4_K_M` (`high`), and `Hunyuan3D-2mini`/`Paint` + `TripoSR` fit natively inside 6 GB VRAM while `ModelProfile` and `Img23dRequest` allow larger models on higher-VRAM GPUs.
*   **Can Still Be Picked Up in Future If**: Deployment moves to a 16–24 GB+ VRAM GPU (or multi-GPU / remote GPU worker) and licensing requirements permit the chosen weights (e.g., MIT for `TRELLIS.2` with non-commercial `nvdiffrast` replaced, or commercial terms for `Hunyuan3D 2.1`).

--------------------------------------------------------------------------------

### Additional Resources

*   [HARDWARE_LIMITS_AND_PROFILES.md](../HARDWARE_LIMITS_AND_PROFILES.md) — Empirically measured RTX 4050 6 GB telemetry, hard limits, `F:\` isolation, and copy-paste CLI golden recipes.
*   [LESSONS_LEARNED_6e5f1cf8.md](../LESSONS_LEARNED_6e5f1cf8.md) — Empirical failures, VRAM/thermal telemetry, and Blender 4.3.2 recipes extracted from conversation `6e5f1cf8-fec2-4fb7-82e1-432a77bbe558`.
*   [Design Documents Sitemap](./SITEMAP.md) — Index of repository design documents.
*   `F:\byte-dev-img2-3d\scripts\run_img2_3d.py` — Proven `mmgp profile=4` and `TripoSR` invocation flags for RTX 4050 6 GB.
*   `C:\Users\sharanya\Desktop\Nikesh\byte-dev-blender-mcp\tools\start_blender_mcp.py` — Reference headless `-b` main-thread `queue.Queue` pump pattern.

### Future Improvements

*   **Protobuf Contract Mirror (`.proto`)**: Export `schema_version = "1.0"` Pydantic models to `.proto` definitions if a future Rust/C++ client or remote worker pool consumes the harness over gRPC.
*   **Expanded Benchmark Suite**: Grow `benchmarks/cases.toml` beyond the initial 3 seed cases to cover rigged humanoid characters (checking `Face_Hero` preservation, `<= 4` bone weights, and posed blink/yaw macro panels), multi-part hard-surface assemblies, and `unreal_dx` `-Y` normal parity.
*   **Higher-VRAM Model Profiles**: Add `ultra` tier profiles (`Qwen2.5-Coder-14B/32B`, `TRELLIS.2`, `Hunyuan3D 2.1`) once deployed on a 16–24 GB GPU without changing pipeline logic.
*   **Bare-Asset Vision Pre-Check**: Optional VLM pre-pass on input images to warn when detachable props (glasses, hats) are detected before Image-to-3D generation.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### System Components & File Inventory

#### 1. `pyproject.toml` (Create)

*   **Type / Scope**: Python Package & Build Manifest
*   **Design**: Declare the `harness` (`0.1.0`) Hatchling package (`packages = ["src/harness"]`, `requires-python = ">=3.12"`), runtime dependencies (`pydantic>=2.9`, `httpx>=0.27`, `typer>=0.12`, `rich>=13.9`, `pillow>=10.4`, `numpy>=2.0`), `[project.optional-dependencies] dev` (`pytest>=8.3`, `pytest-asyncio>=0.24`), `[project.scripts] harness = "harness.cli:app"`, and `[tool.pytest.ini_options]` (`testpaths = ["tests"]`, `asyncio_mode = "auto"`).

#### 2. `harness.toml` (Create)

*   **Type / Scope**: Runtime Configuration
*   **Design**: Configure `F:\` directories (`workspace_dir`, `artifacts_dir`, `conversations_dir`, `scratch_dir`, `benchmarks_dir`, `blender_cfg_dir`, `models_dir`), tool executables (`blender_exe`, `llama_server_exe`, `img23d_python`, `img23d_repo_root`), VRAM/retry bounds (`vram_budget_mb = 5300`, `min_free_vram_llm_mb = 4400`, `min_free_vram_img23d_mb = 4000`, `max_bpy_syntax_retries = 3`, `max_geo_qa_repairs = 4`, `max_visual_qa_repairs = 3`, `max_total_wall_time_s = 900`), defaults (`default_engine = "gltf_opengl"`, `default_model_tier = "low"`, `default_img23d_backend = "hunyuan2mini_paint"`, `detail_img23d_backend = "triposr"`), `[models.low]` (`llama_server`, `gemma-4-E2B-it-Q4_K_M.gguf` + `mmproj-gemma-4-E2B-it-f16.gguf`, `supports_vision = true`, `ctx_size = 4096`, `ngl = 99`, `min_free_vram_mb = 2800`, `allow_exec_bpy = false`), `[models.high]` (`llama_server`, `Qwen2.5-Coder-7B-Instruct-Q4_K_S.gguf`, `Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf` + `mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf`, `supports_vision = true`, `ctx_size = 8192`, `ngl = 26`, `min_free_vram_mb = 4400`, `allow_exec_bpy = true`), and `[stylizer]` (`pixar_backend = "external_cmd"`, `fallback_to_clean_studio = true`, `min_free_vram_mb = 3800`, optional `external_cmd` / `local_model_dir`).

#### 3. `src/harness/__init__.py` & `src/harness/config.py` (Create)

*   **Type / Scope**: Package Metadata & Configuration Loader
*   **Design**: Export `__version__ = "0.1.0"` in `__init__.py`. In `config.py`, define `EngineConvention`, `ModelBackend`, `ModelProfile`, `StylizerConfig`, and `HarnessConfig` with `load_config(path: Path | None = None)` (reading `HARNESS_CONFIG`, `cwd`, or ancestor `harness.toml` files and applying `HARNESS_*` environment overrides) and `resolve_model_profile(tier: str | None = None) -> ModelProfile` (resolving configured `[models.<tier>]` profiles or synthesizing a fallback profile from top-level `coder_model`/`vlm_model`/`vlm_mmproj` fields when `models` is empty).

#### 4. `src/harness/schemas.py` (Create)

*   **Type / Scope**: Canonical v1 Interaction Schema Module
*   **Design**: Define `SCHEMA_VERSION = "1.0"`, `AssetSpec` (including `bare_first: bool = True`), `TopologyStats`, `NormalStats`, `TransformStats`, `UvStats`, `MaterialStats` (with integer `missing_image_textures` and `non_color_colorspace_errors` counts), `RiggingStats`, `QaReport`, `VisualDefect` (`view`, `severity`, `category`, `description`, `suggested_fix`), `VisualCritique` (`overall_score: int` on `0..100`), `AgentAction`, `Img23dRequest` (including `stylize_input: Literal["none", "clean_studio", "pixar"] = "none"` and `octree_res: int = 256`), `StylizerRequest`, `StylizerResult`, `ConversationTurn`, `BenchmarkCaseSpec`, `BenchmarkCaseResult`, and `BenchmarkReport`. Provide `flatten_json_schema()` to inline `$defs`/`$ref`, convert nullable unions to `["<type>", "null"]`, and set `additionalProperties: false` on structured objects while leaving open `dict[str, Any]` fields (`AgentAction.op_params`) unconstrained.

#### 5. `src/harness/artifacts.py` (Create)

*   **Type / Scope**: Run State, Conversation Logging & Scratch Management
*   **Design**: Implement `StepRecord`, `RunManifest`, and `RunStore` managing `artifacts/<run_id>/` (`manifest.json`, `spec.json`, `steps/step_NNN_<stage>/`, `checkpoints/`, `textures/`, `exports/`), `conversations/<run_id>/` (`history.jsonl`, `summary.md`), and `scratch/<run_id>/` (`renders/`, `img23d_raw/`, `tmp_scripts/`). Provide atomic JSON/Markdown writes (`_atomic_write_text`), `append_turn()`, `load_turns()`, `write_summary_md()`, `record_qa()` (monotone best-score checkpoint gate), `RunStore.create()`, and `RunStore.resume()`.

#### 6. `src/harness/gpu_lease.py` (Create)

*   **Type / Scope**: GPU Scheduling, Thermal Guard & Win32 Process Lifecycle
*   **Design**: Implement `Win32JobObject` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` on Win32, no-op on POSIX), `query_vram_mb()`, `query_gpu_temp_c()`, `query_system_ram_mb()`, `GpuLease`, and `GpuLeaseManager.acquire(owner, min_free_vram_mb=4000, timeout_s=60.0, on_reclaim=None, max_temp_c=82, cooldown_target_c=68)` as the exclusive async GPU gate across all pipeline and benchmark stages.

#### 7. `src/harness/llm/__init__.py`, `src/harness/llm/client.py`, & `src/harness/llm/vlm.py` (Create)

*   **Type / Scope**: Local LLM/VLM Client & Contact-Sheet Reviewer
*   **Design**: In `client.py` (re-exported by `__init__.py`), implement `LlmError`, `LlmStartupError`, `LlmResponseError`, `build_llama_server_command` (`-fa on -ctk q8_0 -ctv q8_0 --parallel 1`), `make_multimodal_message`, and `LocalLlmClient` with `start_profile(profile, role="coder"|"vlm")`, `start_model`, `stop_model` (terminating `llama-server.exe` + `Win32JobObject`, or sending Ollama `keep_alive: 0` eviction), and `chat_json` (truncation/parse retries and `last_call_meta` telemetry). Note that `LocalLlmClient.__init__` requires `config.ollama_url` if initialized directly with `backend="ollama"`, while `start_profile` falls back to `http://127.0.0.1:11434` when switching to an `ollama` profile. In `vlm.py`, implement `stitch_contact_sheet` (`<= 1344x896`), `encode_image_data_url`, and `VlmReviewer.critique_renders`.

#### 8. `src/harness/blender/__init__.py`, `src/harness/blender/protocol.py`, & `src/harness/blender/supervisor.py` (Create)

*   **Type / Scope**: Async Framed IPC & Headless Blender Supervisor
*   **Design**: In `protocol.py` (re-exported by `__init__.py`), implement `MAX_FRAME_BYTES` (64 MiB), `BlenderRpcError`, `encode_frame`, `read_frame`, `write_frame`, and `make_request`. In `supervisor.py`, implement `parse_bridge_ready_line` and `BlenderSupervisor` launching Blender with `-b --factory-startup --disable-autoexec`, `BLENDER_BRIDGE_TOKEN` env auth, `CUDA_VISIBLE_DEVICES=""` (`cpu_only=True`), `Win32JobObject` teardown, automatic crash recovery with `last_checkpoint_path` reload, and `run_isolated_cycles_op(...)` for short-lived GPU Cycles baking.

#### 9. `src/harness/img23d/__init__.py`, `src/harness/img23d/runner.py`, `src/harness/img23d/stylizer.py`, & `python/img23d_worker/worker.py` (Create)

*   **Type / Scope**: Isolated Local Image-to-3D Adapter, Stylizer & Worker
*   **Design**: Implement `Img23dBackend`, `Img23dError`, `Img23dResult` (`schema_version = "1.0"`), `parse_img23d_result`, and `Img23dRunner` (`build_command` with `--bare-first`/`--no-bare-first` and `--stylize-input`, `build_env` isolating HF/PyTorch/U2Net/pip/uv/tmp caches onto `F:\`, `generate`, and `generate_from_request`) alongside `ImageStylizer` (`PIXAR_APOSE_PROMPT_TEMPLATE`, `StylizerError`, `requires_gpu`, `stylize` routing `none`, `clean_studio`, `pixar` via `external_cmd`/`local_diffusers`/`clean_studio_fallback`) in `src/harness/img23d/`. Implement the one-shot CLI worker in `python/img23d_worker/worker.py` supporting `triposr`, `hunyuan2mini`, and `hunyuan2mini_paint` under `F:\byte-dev-img2-3d\.venv`, deterministic CPU cutout hygiene (`apply_cutout_hygiene`, `composite_studio_rgb`), `--stylize-input none|clean_studio|pixar` (`apply_clean_studio_stylization`), `--stylize-only`, `--stylize-model-dir`, and `STYLIZER_RESULT` emission, enforcing `< 4.0 GiB` CUDA memory limits, resetting `torch.set_default_device(None)` around `mmgp.offload.profile` in `_run_standalone_delight`/`_run_hunyuan2mini`/`_run_hunyuan_paint`, wrapping `_run_hunyuan_paint` monkeypatches in `try...finally:`, and emitting `IMG23D_RESULT {"schema_version": "1.0", ...}` to stdout.

#### 10. `python/blender_bridge/` (`__init__.py`, `bridge.py`, `sandbox.py`, `ops_mesh.py`, `ops_bake.py`, `ops_render.py`, `qa_validate.py`) (Create)

*   **Type / Scope**: Headless Blender 4.3.2 / 5.0+ Bridge Server, Sandbox & Tier-1 Handlers
*   **Design**:
    *   `bridge.py`: Dual-mode JSON-RPC 2.0 TCP server (`hmac.compare_digest` token auth, main-thread `queue.Queue` pump, `--keep-default-scene` flag, startup scene clearing, built-in `ping`, `get_scene_summary`, `save_checkpoint`, `load_file`, `exec_bpy`, `clear_scene`, and `shutdown` handlers).
    *   `sandbox.py` (re-exported by `__init__.py`): `SandboxViolation`, `validate_ast`, `SafeRng`, and `exec_sandboxed_bpy` enforcing the 5-module allowlist, forbidding `_`-prefixed attributes and dangerous builtins/`bpy` paths, pre-populating `math`, `bpy`, `bmesh`, and `mathutils` in `exec_globals`, and enforcing `sys.settrace` deadlines.
    *   `ops_mesh.py`: `set_units_metric`, `import_asset` (`clear_scene`, `apply_default_base_color`), `create_primitive`, `apply_bmesh_ops`, `add_modifier`, `apply_modifiers`, `normalize_transform_pivot`, `cleanup_mesh` (UV-preserving welding, `apply_default_base_color`), `retopo_mesh` (QuadriFlow checking `ret == {"FINISHED"}` and `tris <= 1.15x target_tris` plus volume/manifold checks with `_run_decimate_collapse` + `_cleanup_after_decimate` fallback, `Face_Hero` protection, hidden `is_highpoly_backup` tagging), `unwrap_pack_uvs` (zero-overlap cascade via `_count_overlapping_uv_faces`, `smart_project` -> `conformal_fallback` -> `lightmap_fallback` / `_assign_disjoint_face_grid_uvs`), and `generate_lods` (hidden `is_lod` tagging); `_resolve_mesh_objects` excludes backups and LODs by default.
    *   `ops_bake.py`: `bake_pbr_maps` (temporarily clearing `hide_viewport`/`hide_render`/`hide_select`/`hide_get()` on `lowpoly`/`highpoly` and restoring visibility in `finally:`, `Triangulate FIXED` parity, sequential `FLOAT32` map bakes with CPU fallback on OOM, ORM packing), `delight_albedo_cpu`, `build_pbr_material` (`matte_fabric`, `cornea_glass`, `AgX`), `auto_rig_humanoid` (4-bone weight limit), and `export_asset` (`.glb`/`.gltf`/`.fbx`/`.usd*`).
    *   `ops_render.py`: `render_multiview` (`include_macro=False` default, `AgX`, EEVEE Next with Cycles fallback) and `export_uv_layout` (with Pillow/stdlib PNG fallback), filtering auto-collected meshes via `_is_excluded_auto_mesh`.
    *   `qa_validate.py`: `validate_qa` deterministic scoring (`0..100`, capped at `99.9` with violations, optional `check_primary_dim_only`/`primary_dim_axis`), filtering auto-collected meshes via `_is_excluded_auto_mesh`.

#### 11. `src/harness/pipeline.py` (Create)

*   **Type / Scope**: 6-Stage Production State Machine
*   **Design**: Implement `PIPELINE_STAGES` and `ProductionPipeline` (`run`, `run_generate`, `run_img23d`, `resume_run`, `run_qa_only`, `plan_asset`). Wire `model_tier`, `bare_first`, optional `detail_backend`, `octree_res` (`_resolve_octree_res`), and `stylize_input` (`ImageStylizer.stylize` with `gpu_lease` gated on `requires_gpu`); clear Blender's startup scene before `base_gen` and pass `clear_scene=True`/`False` on `import_asset`; persist `preferred_mesh_names` (excluding `"Cube"` when candidates exist) in `run_options.json`; normalize swapped character `dimensions_m` via `_normalize_dimensions_m`; apply matte character/organic PBR (`roughness_base=0.72`, `metallic_base=0.0`, `material_preset="matte_fabric"`, `lock_agx=True`) and `_albedo_has_specular_hotspots` auto-delight; pass `check_primary_dim_only` on `img23d`/`hybrid` `validate_qa`; gate `auto_rig_humanoid` / `validate_qa(check_rigging=...)` / `export_asset(include_armature=...)` strictly on `rig=True`; respect `profile.allow_exec_bpy` and `profile.supports_vision`; reject premature `finish` while violations remain, deduplicate repair ops via `_action_signature`, inject `Violation -> Tier-1 Op` routing hints, and forward `last_feedback` / `last_visual_feedback` across repair failures and monotone rollbacks; route raw renders/meshes/scripts to `scratch/<run_id>/`; and append every turn to `conversations/<run_id>/history.jsonl` + `summary.md`.

#### 12. `src/harness/benchmark.py` & `benchmarks/cases.toml` (Create)

*   **Type / Scope**: Evaluation Benchmark Runner & Declarative Suite
*   **Design**: Define the 3 seed cases (`bench_01_procedural_crate`, `bench_02_img23d_bare_prop`, `bench_03_qa_repair_loop`) in `benchmarks/cases.toml`. Implement `DEFECTIVE_CUBE_BPY_CODE`, `load_benchmark_cases`, `render_benchmark_markdown`, and `BenchmarkRunner` in `src/harness/benchmark.py` to run selected cases sequentially under `GpuLeaseManager`, record active vs cooldown times, peak VRAM/temp, repair attempts, and rollbacks, and write `benchmarks/results/<bench_id>.json` and `<bench_id>.md`.

#### 13. `src/harness/cli.py` (Create)

*   **Type / Scope**: Typer CLI Entry Point
*   **Design**: Implement `app` (`harness`) with commands `doctor` (including `Stylizer` readiness row, `--config`, `--probe-versions`), `generate` (`--engine`, `--poly-budget`, `--model-tier`, `--skip-vlm`, `--rig`, `--format`, `--config`), `img23d` (`--prompt`, `--backend`, `--detail-backend`, `--bare-first/--no-bare-first`, `--delight`, `--octree-res`, `--stylize-input none|clean_studio|pixar`, `--engine`, `--poly-budget`, `--model-tier`, `--skip-vlm`, `--rig`, `--format`, `--config`), `qa` (`--poly-budget`, `--watertight/--no-watertight`, `--out-dir`, `--config`), `resume` (`--model-tier`, `--skip-vlm/--no-skip-vlm`, `--config`), and `bench` (`--model-tier`, `--case`, `--img23d-backend`, `--skip-vlm/--no-skip-vlm`, `--cases-path`, `--config`).

#### 14. Tests (`tests/test_core.py`, `tests/test_llm.py`, `tests/test_vlm.py`, `tests/test_blender_ipc.py`, `tests/test_sandbox.py`, `tests/test_img23d.py`, `tests/test_pipeline.py`, `tests/test_benchmark.py`) (Create)

*   **Type / Scope**: Pure-Python Unit & Contract Test Suite (132 Tests)
*   **Design**: Cover config loading (`StylizerConfig`, `ModelProfile` fallback) (`test_core.py`), v1 schema versions (`Img23dRequest.stylize_input`, `StylizerRequest`, `StylizerResult`) and `$ref`/`$defs` flattening (`test_core.py`), `RunStore` `conversations/` + `scratch/` persistence and monotone QA gate (`test_core.py`), `LocalLlmClient.start_profile` and `last_call_meta` (`test_llm.py`), contact sheet sizing and VLM review mocking (`test_vlm.py`), 4-byte length-prefixed JSON-RPC framing and supervisor lifecycle (`test_blender_ipc.py`), AST sandbox enforcement, pre-populated globals, and `clear_scene`/`--keep-default-scene` (`test_sandbox.py`), `Img23dRequest`/`Img23dResult`, `ImageStylizer` (`none`/`clean_studio`/`pixar`/fallback), cutout hygiene, `clean_studio` stylization, and worker CLI flags (`test_img23d.py`), `ProductionPipeline` stages, `allow_exec_bpy=False`, axis normalization, `rig=True` gating, matte character PBR, `check_primary_dim_only`, `_resolve_octree_res`, `stylize_input=pixar` routing, `finish`/duplicate-op repair guards, and CLI commands (`test_pipeline.py`), and sequential `BenchmarkRunner` modes and reports (`test_benchmark.py`).

#### 15. EGM & Repository Documentation (`README.md`, `src/README.md`, `src/harness/README.md`, `src/harness/llm/README.md`, `src/harness/blender/README.md`, `src/harness/img23d/README.md`, `python/README.md`, `python/blender_bridge/README.md`, `python/img23d_worker/README.md`, `docs/HARDWARE_LIMITS_AND_PROFILES.md`, `docs/LESSONS_LEARNED_6e5f1cf8.md`, `docs/designs/SITEMAP.md`) (Create)

*   **Type / Scope**: EGM Peanuts-and-Hay Contracts, Hardware Limits, Lessons Learned & Design Sitemap
*   **Design**: Author leaf Package (`Peanuts`) and Blueprint (`Hay`) `README.md` contracts grounded in `[file:symbol]` citations with verified relative links, capture empirical RTX 4050 6 GB limits and golden CLI presets in `docs/HARDWARE_LIMITS_AND_PROFILES.md` plus lessons from `6e5f1cf8` in `docs/LESSONS_LEARNED_6e5f1cf8.md`, and index design documents in `docs/designs/SITEMAP.md`.

### Verification Plan

*   **Syntax Compilation**: `F:\Ai model harness\.venv\Scripts\python.exe -m py_compile` across all `.py` files in `src/` and `python/` (exit code 0).
*   **Unit & Schema Contract Tests**: `F:\Ai model harness\.venv\Scripts\python.exe -m pytest tests/ -v` (`132` unit tests across 8 `tests/test_*.py` files passing).
*   **Environment & Profile Readiness**: `F:\Ai model harness\.venv\Scripts\harness.exe doctor` exits 0 with `[models.low]` (`gemma-4-E2B-it-Q4_K_M.gguf` + `mmproj`) and `[models.high]` (`Qwen2.5-Coder-7B` + `Qwen2.5-VL-3B`), Blender 4.3.2, `F:\byte-dev-img2-3d\.venv`, `conversations/`, `scratch/`, `benchmarks/`, and `F:\` disk/VRAM checks reporting `OK`.
*   **Serialized Hardware Evaluation Benchmark**: Run `F:\Ai model harness\.venv\Scripts\harness.exe bench --model-tier low`, verify `benchmarks/results/<bench_id>.json`, `benchmarks/results/<bench_id>.md`, `conversations/<run_id>/history.jsonl`, `conversations/<run_id>/summary.md`, and `scratch/<run_id>/` are generated, verify `nvidia-smi` returns to idle baseline VRAM (`<= 1000 MiB` used) and `0` lingering `blender.exe`/`llama-server.exe` processes after completion, and compare against `--model-tier high`.
*   **EGM Documentation Check**: Verify every directory `README.md` and design document matches disk state (`Interface`, `Invariants`, `Side Effects`, `[file:symbol]` citations, and resolvable relative links).

--------------------------------------------------------------------------------

*Drafted with EGM*
