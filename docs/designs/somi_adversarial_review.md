# Somi Adversarial Review (`somi-adversarial-review`) & Visual-Audit Benchmark Upgrade

*   **Author:** sharanya
*   **Status:** Proposed
*   **Date:** 2026-12-06

--------------------------------------------------------------------------------

## Overview

`somi-adversarial-review` is a custom fine-tuned variant of `google/gemma-4-E2B-it` built to serve as the dedicated Stage-5 Visual Auditor and adversarial reviewer for the Local 3D Asset Production Harness (`sharanya19/3d-model-harness`). It inspects rendered multi-view contact sheets and UV layouts against an asset specification and geometric QA summary, then outputs calibrated `VisualCritique` JSON reports.

To measure real weight-tuning gains before deploying locally on a 6 GB VRAM RTX 4050 GPU, this design also upgrades the harness evaluation suite with an offline visual-audit benchmark (covering unseen public 3D meshes, adversarial defect injections, and real local harness inputs) alongside end-to-end `harness bench` VLM gating.

## The Problem

Two gaps block reliable visual verification and model iteration today:

1. **The current benchmark hides visual failures.**
   In the baseline `gemma-4-E2B-it-Q4_K_M` benchmark run (`bench_low_20261206_080345_355f28`), `benchmarks/cases.toml` sets `skip_vlm = true` on all three cases and `benchmark.py` allows `status = "degraded"` runs to pass on geometry score alone. As a result, `bench_01_procedural_crate` scored a `91.0` pass even though the model emitted plain 1-meter cubes instead of a wooden crate with iron brackets. There are only three cases total, no held-out split, and no metrics for visual accuracy or defect-location recall.

2. **Stock small VLMs hallucinate on 3D contact sheets.**
   Inspection of four real local runs (`20261206_081310_7e0634`, `20261206_082603_20421c`, `20261206_102619_e0dd5c`, `20261206_103631_9d34a5`) showed `Qwen2.5-VL-3B-Instruct` repeatedly missing real defects or inventing false ones:
   * On `20261206_081310_7e0634`, the rendered asset was a plain white cube for a female character prompt, yet the VLM reported body-to-head proportion errors and clean wireframe topology instead of flagging a total prompt mismatch.
   * On `20261206_082603_20421c` and `20261206_103631_9d34a5`, the VLM reported missing arms and wristwatches that were clearly visible in the renders, while missing or under-weighting visible flaws (mid-thigh leg truncation, melted facial eyes, neck UV border flashes, and cloth skirt flare).

3. **Local 6 GB VRAM limits multimodal fine-tuning.**
   Gemma 4 E2B carries ~5.1B total parameters (including Per-Layer Embeddings and vision/audio towers), so standard 4-bit QLoRA with vision layers enabled exceeds 6 GB VRAM locally. Training must run on external GPU compute (such as Google Colab T4 16 GB) before exporting quantized artifacts back to `F:\models\gguf\` for local `llama-server.exe` evaluation.

## Goals

*   **Accurate Stage-5 Visual Auditing (`somi-adversarial-review`):** Train Vision + Language LoRA weights on `google/gemma-4-E2B-it` that classify pass/fail, locate defects by exact contact-sheet view label (`HERO_3Q`, `FRONT`, `BACK`, `LEFT`, `RIGHT`, `TOP`, `MACRO_DETAIL`, `WIREFRAME`, `UV`), and cover all seven `vlm.py` defect categories across both hard-surface props and organic/rigged characters.
*   **Benchmark-First Verification:** Upgrade the benchmark before promoting weights so every checkpoint is measured against stock `gemma-4-E2B-it` on:
    *   `VisualCritique` JSON schema validity rate (`>= 98%`),
    *   Pass/fail F1 and accuracy on unseen meshes and adversarial prompt-mismatch traps,
    *   Defect `view` recall and clean-view false-positive (hallucination) rate,
    *   Real local harness validation cases (`real_inputs_val`),
    *   End-to-end `harness bench` runs with VLM critique enabled (`skip_vlm = false`).
*   **Generalizable 3D Training Data:** Validate the Colab T4 training and evaluation pipeline on a 38-sample seed dataset first, then scale to 100–300 open-license public 3D meshes (GSO / Objaverse subset) rendered in Blender as clean and 3D-corrupted canonical contact sheets.
*   **Local 6 GB VRAM Parity:** Export winning checkpoints to `somi-adversarial-review-Q4_K_M.gguf` and `mmproj-somi-adversarial-review-f16.gguf` (or runtime GGUF LoRA during iteration) so local `llama-server.exe` inference fits within the existing `[models.low]` `2800` MB minimum free-VRAM gate on the RTX 4050.

## Non-Goals

*   **No Stage 1, Stage 2, or Stage 4 coding/repair fine-tuning:** Planning (`AssetSpec`) and Blender `tier1_op`/`exec_bpy` repair tuning are out of scope for `somi-adversarial-review`.
*   **No local 6 GB QLoRA training:** Weight updates run in Colab T4 (or equivalent >= 16 GB GPU), not on the local 6 GB RTX 4050, and not via `llama.cpp`'s `llama-finetune`.
*   **No automatic mesh repair inside the VLM:** `somi-adversarial-review` only outputs `VisualCritique` JSON; it does not emit `bpy` code or alter `.blend` files.
*   **No closed-license or scraped proprietary datasets:** Bulk dataset scaling uses open-license public 3D assets and local harness artifacts only.

## Open Questions

*   **Question 1:** Which specific open-license subset and license filter (e.g., Google Scanned Objects CC-BY-4.0 vs Objaverse CC0/CC-BY subset) will supply the 100–300 Blender-rendered training and held-out meshes?
*   **Question 2:** What minimum `VisualCritique.overall_score` threshold and critical-defect policy should gate `passed = true` in `harness bench` once `skip_vlm = false` is enabled?
*   **Question 3:** Should winning checkpoints deploy locally primarily as merged `Q4_K_M` + `mmproj` GGUFs or via `llama-server --lora` on top of stock `gemma-4-E2B-it-Q4_K_M.gguf` (pending a stability check of `--lora` + `--mmproj` in `llama.cpp`)?

## Critical User Journeys (CUJs)

### CUJ 1: Iterative Fine-Tuning & Adversarial Evaluation in Colab T4

*   **Given**: A versioned dataset archive (`train.jsonl`, held-out `eval.jsonl`, `real_inputs_val.jsonl`, and <=1024 px contact-sheet PNGs) uploaded to Google Drive and a T4 GPU runtime in Colab ([`somi-adversarial-review-tuining.ipynb`](https://drive.google.com/file/d/1NDnUuiW3HGeM8UEmjPpPbgjsqLSE4rVr/view?usp=drivesdk)).
*   **When**: The user or agent triggers `Runtime -> Run all` in [`somi-adversarial-review-tuining.ipynb`](https://drive.google.com/file/d/1NDnUuiW3HGeM8UEmjPpPbgjsqLSE4rVr/view?usp=drivesdk) to benchmark zero-shot `gemma-4-E2B-it`, trains Vision + Language LoRA adapters with `SFTTrainer` + `UnslothVisionDataCollator`, and re-evaluates both held-out and real-input splits.
*   **Then**: The notebook prints side-by-side Baseline vs `somi-adversarial-review` metrics (JSON validity, pass/fail accuracy, score MAE, defect view recall, clean-case hallucination rate) and saves the LoRA adapter to Google Drive.

### CUJ 2: Scaling Training & Benchmark Data from Public 3D Assets via Blender

*   **Given**: A curated list of 100–300 open-license public 3D meshes (props and characters) and Blender 4.3.2 LTS running in CPU mode.
*   **When**: The dataset builder imports each mesh, optionally applies controlled 3D defects (mesh tears, flipped normals, scale squash, UV island clipping, missing textures, high-poly decimation errors), renders canonical views into <=1344x896 contact sheets, and partitions unseen meshes into train and held-out eval splits.
*   **Then**: The resulting dataset covers all seven `vlm.py` defect classes with exact ground-truth view labels and zero mesh overlap between train and held-out benchmark cases.

### CUJ 3: Local 6 GB RTX 4050 Deployment & Harness Benchmark Verification

*   **Given**: A winning `somi-adversarial-review` checkpoint exported as `somi-adversarial-review-Q4_K_M.gguf` + `mmproj-somi-adversarial-review-f16.gguf` under `F:\models\gguf\` and registered in `harness.toml`.
*   **When**: The user runs `uv run harness bench` (with VLM gating enabled) or `uv run harness img23d` / `generate` on the RTX 4050 laptop.
*   **Then**: `GpuLeaseManager` acquires the VRAM lease within `min_free_vram_mb = 2800`, `somi-adversarial-review` catches true defects (such as hollow cubes, missing limbs, or UV flashes) without hallucinating defects on clean views, and the benchmark report records improved visual-audit pass/fail accuracy over stock `gemma-4-E2B-it`.

## Technical Plan (Architecture)

The system splits data generation, weight training, and local benchmark verification into three decoupled stages so 16 GB Colab T4 training never conflicts with the 6 GB RTX 4050 local inference ceiling.

```text
+-----------------------------------------------------------------------------+
| 1. LOCAL DATASET FACTORY (CPU Blender 4.3.2 + Pillow)                       |
|                                                                             |
|  Public 3D Meshes (100-300 GSO/Objaverse) + Real Harness Runs               |
|        |                                                                    |
|        +--> Clean Canonical Renders & Contact Sheets (<= 1344x896)          |
|        +--> Deterministic 3D Defect Operators (7 vlm.py defect classes)     |
|        |                                                                    |
|        v                                                                    |
|  Mesh-Disjoint Splits -> train.jsonl | eval.jsonl | real_inputs_val.jsonl   |
+--------------------------------------+--------------------------------------+
                                       | Upload zip to Google Drive
                                       v
+-----------------------------------------------------------------------------+
| 2. COLAB T4 TRAINING & EXPORT LOOP (16 GB VRAM, fp16)                       |
|                                                                             |
|  unsloth/gemma-4-E2B-it-unsloth-bnb-4bit (Vision + Language LoRA, r=16)     |
|        |                                                                    |
|        +--> Baseline Zero-Shot Eval (eval.jsonl + real_inputs_val.jsonl)    |
|        +--> SFTTrainer + UnslothVisionDataCollator (opt. Stage 2 DPO)       |
|        +--> Post-FT Eval & Before/After Diff Table                          |
|        |                                                                    |
|        v (winning checkpoint only)                                          |
|  Save LoRA to Drive -> Merge 16-bit -> convert_hf_to_gguf.py (text + mmproj)|
+--------------------------------------+--------------------------------------+
                                       | Download & llama-quantize.exe Q4_K_M
                                       v
+-----------------------------------------------------------------------------+
| 3. LOCAL 6 GB RTX 4050 VERIFICATION & RUNTIME                               |
|                                                                             |
|  F:\models\gguf\somi-adversarial-review-Q4_K_M.gguf + mmproj-...-f16.gguf   |
|        |                                                                    |
|        +--> GpuLeaseManager (min_free_vram_mb=2800) -> llama-server.exe     |
|        +--> Tier-1: harness bench-vlm (offline VisualCritique metrics)      |
|        +--> Tier-2: harness bench (end-to-end 6-stage runs, skip_vlm=false) |
+-----------------------------------------------------------------------------+
```

### 1. Public 3D Dataset & Blender Defect Factory (`scripts/build_visual_audit_dataset.py`)

An offline script invokes Blender 4.3.2 in CPU-only mode (`CUDA_VISIBLE_DEVICES=""`) over 100–300 open-license meshes from Google Scanned Objects / Objaverse plus existing local harness artifacts.

*   **Mesh-Disjoint Splitting**: Source asset IDs are partitioned up front into `train.jsonl` (~80%) and held-out `eval.jsonl` (~20%), ensuring no geometry in `eval.jsonl` appears during training. Real local harness runs stay in `real_inputs_val.jsonl`.
*   **Deterministic 3D Defect Operators (7 `vlm.py` Categories)**: Each clean mesh yields one passing contact sheet and one or more mutated variants whose exact ground-truth `VisualCritique` fields (`passed`, `overall_score`, `defects[].view`, `defects[].severity`, `defects[].category`) are computed from the applied mutation:
    1.  *Silhouette / Prompt Mismatch*: Swap the target mesh with an unrelated primitive (e.g., cube or sphere) while keeping the original `AssetSpec` prompt.
    2.  *Proportions*: Non-uniform scale distortion along one axis (e.g., `0.45x` X or Z) without normalization.
    3.  *Missing / Detached Parts*: Delete or translate away a labeled sub-mesh or lower-limb/cap region in edit mode.
    4.  *Surface Artifacts & Seam Splits*: Delete edge-loop face strips or inject non-manifold tears and inverted face normals on a targeted side.
    5.  *Texture / Glare Defects*: Override material roughness toward `0.05` with directional light glare, bake harsh shadow bands, or unbind image textures.
    6.  *UV Bleed / Distortion*: Shrink UV margin padding, force overlapping islands, or apply high-contrast untextured border strips on open boundaries.
    7.  *Wireframe Density*: Subdivide or skip decimation so triangle count exceeds `poly_budget_tris` visibly in the `WIREFRAME` tile.
*   **Prompt & Schema Parity**: Each JSONL record stores the exact `_SYSTEM_PROMPT` and `_build_critique_prompt()` text from `src/harness/llm/vlm.py` and validates `target_json` against `VisualCritique` in `src/harness/schemas.py`. Contact sheets are capped at `<= 1344x896` via `stitch_contact_sheet()`.

### 2. Colab T4 Fine-Tuning & Dual-GGUF Export ([`somi-adversarial-review-tuining.ipynb`](https://drive.google.com/file/d/1NDnUuiW3HGeM8UEmjPpPbgjsqLSE4rVr/view?usp=drivesdk))

Training runs on a 16 GB T4 GPU (`sm_75`) because fine-tuning Gemma 4 E2B's vision encoder alongside its ~5.1B total parameter footprint exceeds 6 GB VRAM locally.

*   **T4-Safe Training Configuration**: Loads `unsloth/gemma-4-E2B-it-unsloth-bnb-4bit` with `FastVisionModel` (`use_gradient_checkpointing="unsloth"`), attaches `r=16, lora_alpha=16` LoRA adapters across both vision and language modules (`finetune_vision_layers=True`, `finetune_language_layers=True`), and trains with `SFTTrainer` + `UnslothVisionDataCollator`, `fp16=True`, `bf16=False`, `optim="adamw_8bit"`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, and `max_length=2048`. Plain Python lists hold the PIL images so Hugging Face Arrow serialization does not strip multimodal tensors.
*   **Optional Stage-2 DPO Alignment**: If SFT alone still hallucinates missing parts on clean views or under-penalizes prompt mismatches, an offline DPO pass (`trl.DPOTrainer`) pairs ground-truth `VisualCritique` targets (`chosen`) against baseline hallucinated critiques (`rejected`).
*   **Dual-Artifact GGUF Export**: During fast iteration, only lightweight LoRA adapters save to Google Drive (`outputs/somi-adversarial-review-lora`). When a checkpoint beats baseline on the Colab eval tables, it is merged (`save_pretrained_merged(..., save_method="merged_16bit")`) and converted with upstream `ggml-org/llama.cpp/convert_hf_to_gguf.py` into **both**:
    *   `somi-adversarial-review-f16.gguf` -> quantized locally via `F:\tools\llama.cpp\llama-quantize.exe` to `somi-adversarial-review-Q4_K_M.gguf` (`~2.96 GB`), and
    *   `mmproj-somi-adversarial-review-f16.gguf` (`~0.94 GB`, via `--mmproj`), keeping fine-tuned vision-projector weights synchronized with the text decoder.

### 3. Tier-1 Offline Visual-Audit Benchmark (`src/harness/benchmark_vlm.py`)

To measure fine-tuning gains directly without waiting on full 3D generation runs, a dedicated offline visual-audit runner evaluates any configured `ModelProfile` against `eval.jsonl` and `real_inputs_val.jsonl`.

*   **Execution Path**: Acquires a `GpuLeaseManager` lease (`vlm_critique`), starts `llama-server.exe` via `LocalLlmClient.start_profile(profile, role="vlm")`, and calls `VlmReviewer.critique_renders()` under the production GBNF JSON-schema grammar.
*   **Metrics Reported (`VisualAuditBenchmarkReport`)**:
    *   `json_valid_pct`: Percentage of outputs matching `VisualCritique` without fallback repair.
    *   `passed_acc_pct` and `passed_f1`: Classification accuracy and F1 on `passed` across unseen meshes and adversarial traps.
    *   `score_mae`: Mean absolute error against reference `overall_score`.
    *   `defect_view_recall_pct`: Fraction of ground-truth defect `view` labels (`FRONT`, `RIGHT`, `MACRO_DETAIL`, etc.) present in `defects[].view`.
    *   `hallucination_rate_pct`: Percentage of clean passing cases (`gt.defects == []`) where the model falsely emits one or more defects.
    *   `peak_vram_mb` and `elapsed_s` per case.
*   **CLI Surface**: Exposed as `uv run harness bench-vlm --model-tier <tier> --dataset <path>`, writing JSON and Markdown comparison tables to `benchmarks/results/`.

### 4. Tier-2 End-to-End `harness bench` VLM Gating (`src/harness/benchmark.py`, `schemas.py`, `cases.toml`)

End-to-end production benchmarks must reject hollow geometry passes (such as plain cubes passing `bench_01_procedural_crate`).

*   **Schema Extensions (`src/harness/schemas.py`)**:
    *   `BenchmarkCaseSpec`: Add `min_vlm_score: int | None = None` and `require_non_degraded: bool = True`.
    *   `BenchmarkCaseResult`: Add `vlm_passed: bool | None = None`, `vlm_defect_count: int = 0`, and `manifest_status: str = ""`.
*   **Strict Pass Predicate (`src/harness/benchmark.py`)**: Update pass evaluation so a case passes only when `error_msg is None`, `qa_score >= case.min_qa_score`, `manifest.status != "failed"`, `not (case.require_non_degraded and manifest.status == "degraded")`, and—whenever `not effective_skip_vlm`—`vlm_passed is True` and (`case.min_vlm_score is None` or `vlm_score >= case.min_vlm_score`).
*   **Expanded `benchmarks/cases.toml`**: Enable `skip_vlm = false` on visual-audit benchmark cases and add adversarial prompt-mismatch and defect-seeded cases so `harness bench` catches visual regressions directly.

### 5. Local Model Profile & Optional Runtime LoRA Support (`config.py`, `client.py`, `harness.toml`)

*   **New Tier (`harness.toml`)**: Register `[models.somi_audit]` (and/or allow `[models.low]` and `[models.high]` to reference `vlm_model = "F:\\models\\gguf\\somi-adversarial-review-Q4_K_M.gguf"` and `vlm_mmproj = "F:\\models\\gguf\\mmproj-somi-adversarial-review-f16.gguf"`) with `ctx_size = 4096`, `ngl = 99`, and `min_free_vram_mb = 2800`.
*   **Optional Runtime LoRA Fields (`src/harness/config.py`, `src/harness/llm/client.py`)**: Add `vlm_lora: str | None = None` and `vlm_lora_scale: float = 1.0` to `ModelProfile` and forward `["--lora-scaled", vlm_lora, str(vlm_lora_scale)]` in `LocalLlmClient.start_profile(..., role="vlm")` when `vlm_lora` is set, enabling quick local A/B checks of exported GGUF LoRA adapters prior to full merge.

## Alternatives Considered

### Alternative A: Single Unified Gemma 4 E2B Model for All Harness Stages (1, 2, 4, and 5)

*   **Pros**: One GGUF model handles planning, Blender `tier1_op`/`exec_bpy` repairs, and Stage-5 visual auditing with fewer profile switches.
*   **Cons**: Mixing text-only JSON tool/code repair with multimodal contact-sheet auditing inside a ~2.3B active-parameter model risks multi-task interference and weakens both skills.
*   **Reason for Rejection**: Rejected by author: scoping `somi-adversarial-review` strictly to Stage-5 visual auditing prevents multi-task interference and allows targeted adversarial review tuning.

### Alternative B: Local 6 GB RTX 4050 QLoRA Training (`offload_embedding=True`) or Native `llama-finetune`

*   **Pros**: Runs 100% locally and offline with zero Google Drive or Colab transfers.
*   **Cons**: Standard Gemma 4 E2B 4-bit QLoRA requires 8–10 GB VRAM because of its ~5.1B total parameters (including Per-Layer Embeddings and vision towers). Fitting 6 GB VRAM locally requires freezing vision layers, offloading embeddings to system RAM, capping sequence length around `1024–2048`, and relying on version-locked Windows `triton-windows`. Native `llama-finetune` lacks Gemma 4 support and required backward-pass ops.
*   **Reason for Rejection**: Rejected by author: training on a 16 GB Colab T4 supports Vision + Language LoRA cleanly without local OOMs or Windows training toolchain fragility.

### Alternative C: Language-Only LoRA (Freezing the Vision Encoder)

*   **Pros**: Reuses the stock `mmproj-gemma-4-E2B-it-f16.gguf` file unchanged without re-exporting `--mmproj`.
*   **Cons**: Freezes visual feature extraction, limiting the model's ability to adapt to 3D wireframe density, thin UV border flashes, and small surface seam tears.
*   **Reason for Rejection**: Rejected by author: adapting both vision and language layers and exporting paired `Q4_K_M` text GGUF + `f16` `mmproj` improves visual defect detection while preserving the ~3.9 GB local VRAM footprint.

### Alternative D: Training Only on Existing Local Runs or 2D Pillow Overlays

*   **Pros**: Requires no external public 3D mesh downloads or headless Blender rendering runs.
*   **Cons**: Only four rendered runs exist locally, and 2D image overlays cannot synthesize true 3D multi-view defects such as flipped normals, non-manifold seam splits, uniform scale distortion across orthographic views, or high-poly wireframe density.
*   **Reason for Rejection**: Rejected by author: scaling to 100–300 open-license public 3D meshes rendered in Blender provides consistent 3D geometry defects while keeping real local runs as validation cases.

### Alternative E: Online Multi-Turn GRPO / RLVR as the Initial Training Stage

*   **Pros**: Optimizes directly against downstream reward signals and multi-turn critique trajectories.
*   **Cons**: Generating `>= 4` rollouts per prompt alongside multimodal encoding exceeds T4 iteration budgets and adds orchestration complexity (and fast vLLM rollouts are unsupported natively on Windows).
*   **Reason for Rejection**: Rejected by author: offline Vision SFT (followed by optional Stage-2 DPO on false-positive/missed-defect pairs) is simpler, fits T4 16 GB cleanly, and validates benchmark metrics first.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **VRAM & Thermal Compliance**: Local `llama-server.exe` inference for `somi-adversarial-review` must remain within `min_free_vram_mb = 2800` on the 6 GB RTX 4050 (`~2.96 GB` `Q4_K_M` text GGUF + `~0.94 GB` `f16` `mmproj`), acquired exclusively via `GpuLeaseManager` (`82 C` max / `68 C` cooldown hysteresis).
*   **Disk Placement**: All Hugging Face caches, Blender intermediate renders, GGUF exports, and dataset archives stay on `F:\` (`137.7 GB` free) or Colab/Google Drive rather than `C:\` (`18.9 GB` free).
*   **Data & Licensing Hygiene**: Public 3D training and benchmark meshes must use open licenses (CC0 / CC-BY). Colab notebooks load `HF_TOKEN` only from Colab Secrets if needed and never hardcode credentials.
*   **Rollout & Rollback**: Stock `[models.low]` (`gemma-4-E2B-it-Q4_K_M.gguf`) stays untouched as the baseline reference until `somi-adversarial-review` outperforms it on both `harness bench-vlm` and `harness bench`. Rolling back is a single tier selection or config line change in `harness.toml`.

--------------------------------------------------------------------------------

### Experiment Progress (Runs 4 & 5)

*   **Run 4 (Evidence-First JSON + 50/50 Adversarial Curated Dataset, `228` train / `56` eval):** Eliminated clean-mesh hallucinations (`100.0% -> 0.0%`), lifted defect-view precision (`24.0% -> 88.5%`), and improved pass/fail accuracy (`57.1% -> 73.2%`, Score MAE `24.46 -> 14.46`). Quantized locally to `somi-adversarial-review-Q4_K_M.gguf` (`3.19 GB`) + `mmproj-somi-adversarial-review-f16.gguf` (`940 MB`), running on RTX 4050 in `5.86s` at `62 C`.
*   **Run 5 (Stage-2 Continued LoRA + Img23D/TripoSR Defects, `316` train / `80` eval / `5` real inputs):** Lifted real local harness pass/fail accuracy from `20.0%` (`1/5`) to `60.0%` (`3/5`), catching `bench_02_img23d_bare_prop` (sideways, leg-truncated TripoSR mesh) and `real_04` while keeping held-out clean hallucinations at `5.0%`.

### Additional Resources

*   [Project README](../../README.md)
*   [Local 3D Production Harness Design](./local_3d_production_harness.md)
*   [Benchmark Upgrade Design](./benchmark_upgrade.md)
*   [Lessons Learned (RTX 4050 6 GB)](../LESSONS_LEARNED_6e5f1cf8.md)
*   [Benchmark Cases](../../benchmarks/cases.toml)
*   [Colab T4 Training Notebook (`somi-adversarial-review-tuining.ipynb`) — Google Drive](https://drive.google.com/file/d/1NDnUuiW3HGeM8UEmjPpPbgjsqLSE4rVr/view?usp=drivesdk) | [Open in Colab](https://colab.research.google.com/drive/1NDnUuiW3HGeM8UEmjPpPbgjsqLSE4rVr)
*   [Public Hugging Face Model (`nikeshthapa255/somi-adversarial-review`)](https://huggingface.co/nikeshthapa255/somi-adversarial-review)

### Future Improvements

*   **Gradient-Free Activation-Contrast Weight Patching (`arXiv:2611.21885`):** Apply bounded rank-1 `mlp.down_proj` edits orthogonalized against the clean-mesh subspace on layers `18..34` with paired rollback gates to sharpen decoder recall on borderline geometric defects without re-introducing hallucinations.
*   **Stage-2 DPO Preference Alignment:** Mine false-pass critiques (`defects = []` on missed defects) and clean-anchor pairs to run an offline `trl.DPOTrainer` pass in Colab T4.
*   **Companion Coding/Repair Adapter:** Train a separate text-only Gemma 4 E2B LoRA adapter for Stage 1 planning and Stage 2/4 Blender `tier1_op`/`exec_bpy` repairs once the Visual Auditor benchmark gate is green.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Target Files to Create/Modify

#### 1. `src/harness/schemas.py` (Modify)

*   **Type / Scope**: Core Pydantic v2 Data Contracts
*   **Proposed Changes**:
    *   Extend `BenchmarkCaseSpec` with `min_vlm_score: int | None = None` and `require_non_degraded: bool = True`.
    *   Extend `BenchmarkCaseResult` with `vlm_passed: bool | None = None`, `vlm_defect_count: int = 0`, and `manifest_status: str = ""`.
    *   Add versioned (`schema_version = "1.0"`) contracts for the offline visual-audit suite:
        *   `VisualAuditSample` (`id`, `image_relpath`, `system_prompt`, `user_prompt`, `target_json: VisualCritique`, optional `uv_image_relpath`).
        *   `VisualAuditCaseResult` (`sample_id`, `json_valid`, `gt_passed`, `pred_passed`, `gt_score`, `pred_score`, `gt_views`, `pred_views`, `hallucinated_on_clean`, `elapsed_s`, `error`).
        *   `VisualAuditBenchmarkReport` (`bench_id`, `timestamp_utc`, `model_tier`, `model_id`, `split_name`, `cases`, `json_valid_pct`, `passed_acc_pct`, `passed_f1`, `score_mae`, `defect_view_recall_pct`, `hallucination_rate_pct`, `peak_vram_mb`).

#### 2. `src/harness/config.py` (Modify)

*   **Type / Scope**: Harness & Model Profile Configuration
*   **Proposed Changes**:
    *   Add optional `vlm_lora: str | None = None` and `vlm_lora_scale: float = 1.0` fields to `ModelProfile` so operators can test runtime GGUF LoRA adapters (`--lora-scaled`) during iteration alongside standalone merged GGUF profiles.

#### 3. `src/harness/llm/client.py` (Modify)

*   **Type / Scope**: Local LLM/VLM Server Supervision
*   **Proposed Changes**:
    *   Update `LocalLlmClient.start_profile()` so that when `role == "vlm"` and `profile.vlm_lora` is set, it passes `extra_args=["--lora-scaled", str(profile.vlm_lora), str(profile.vlm_lora_scale)]` to `start_model()` / `build_llama_server_command()`.
    *   Leave `role == "coder"` unchanged so coding/repair calls never inherit the visual-auditor LoRA.

#### 4. `src/harness/benchmark_vlm.py` (Create)

*   **Type / Scope**: Tier-1 Offline Visual-Audit Benchmark Runner
*   **Proposed Changes**:
    *   Implement `load_visual_audit_samples(jsonl_path: Path, dataset_root: Path) -> list[VisualAuditSample]` validating every target record against `VisualCritique`.
    *   Implement `score_visual_audit_prediction(sample: VisualAuditSample, pred: VisualCritique | None) -> VisualAuditCaseResult` computing exact pass/fail match, score error, view-label intersection, and false-positive defect flags on clean samples (`len(gt.defects) == 0`).
    *   Implement `VisualAuditBenchmarkRunner` using `GpuLeaseManager` (`vlm_critique` lease), `LocalLlmClient.start_profile(profile, role="vlm")`, and `VlmReviewer.critique_renders()` (or direct `chat_json` with the sample's `system_prompt` + `user_prompt` + image) so evaluation matches runtime GBNF grammar constraints, always releasing the GPU lease in `finally:`.
    *   Implement `aggregate_visual_audit_metrics()` (`json_valid_pct`, `passed_acc_pct`, `passed_f1`, `score_mae`, `defect_view_recall_pct`, `hallucination_rate_pct`) and `render_visual_audit_markdown()`, writing `.json` and `.md` reports into `benchmarks/results/`.

#### 5. `src/harness/benchmark.py` (Modify)

*   **Type / Scope**: Tier-2 End-to-End Harness Benchmark Runner
*   **Proposed Changes**:
    *   In `BenchmarkRunner._run_case()`, capture `manifest_status`, `vlm_passed`, and `vlm_defect_count` from `manifest.visual_critique` / `store.load_turns()`.
    *   Tighten the pass predicate so a case passes only when `error_msg is None`, `qa_score >= case.min_qa_score`, `manifest.status != "failed"`, `not (case.require_non_degraded and manifest.status == "degraded")`, and—when `not effective_skip_vlm`—`vlm_passed is True` and (`case.min_vlm_score is None` or `vlm_score >= case.min_vlm_score`).
    *   Update `render_benchmark_markdown()` to display `Manifest Status`, `VLM Passed`, and `VLM Defects` columns.

#### 6. `src/harness/cli.py` (Modify)

*   **Type / Scope**: Typer CLI Entrypoints
*   **Proposed Changes**:
    *   Add `@app.command("bench-vlm")` accepting `--model-tier`, `--dataset`, `--real-val-dataset`, `--out-dir`, and `--config`, invoking `VisualAuditBenchmarkRunner` and printing the summary table.
    *   Update `harness doctor` so every configured `[models.*]` tier checks `vlm_model`, `vlm_mmproj`, and optional `vlm_lora` file presence on disk.

#### 7. `harness.toml` (Modify)

*   **Type / Scope**: Runtime Configuration
*   **Proposed Changes**:
    *   Add `[models.somi_audit]` pointing `vlm_model` to `F:\models\gguf\somi-adversarial-review-Q4_K_M.gguf` and `vlm_mmproj` to `F:\models\gguf\mmproj-somi-adversarial-review-f16.gguf` (keeping `model` on `gemma-4-E2B-it-Q4_K_M.gguf`, `ctx_size = 4096`, `ngl = 99`, `min_free_vram_mb = 2800`, `allow_exec_bpy = false`).
    *   Keep `[models.low]` pointing to stock `gemma-4-E2B-it-Q4_K_M.gguf` as the baseline until promotion gates pass.

#### 8. `benchmarks/cases.toml` (Modify)

*   **Type / Scope**: Benchmark Suite Definition
*   **Proposed Changes**:
    *   Set `require_non_degraded = true` across cases so incomplete runs cannot pass.
    *   Set `skip_vlm = false` and `min_vlm_score = 75` on `bench_01_procedural_crate` and `bench_02_img23d_bare_prop` (or add paired visual-gated cases) to enforce visual prompt faithfulness.
    *   Add an adversarial prompt-mismatch case (`bench_04_visual_audit_mismatch`) seeded with mismatched geometry to verify VLM rejection.

#### 9. `scripts/build_visual_audit_dataset.py` (Create)

*   **Type / Scope**: Offline CPU Blender Dataset Factory
*   **Proposed Changes**:
    *   Ingest 100–300 open-license meshes (GSO / Objaverse subset) and local `artifacts/` + `conversations/` runs.
    *   Partition mesh IDs deterministically (`80%` train / `20%` held-out eval) before generating variants so held-out meshes are never seen in training.
    *   Run headless CPU Blender 4.3.2 (`CUDA_VISIBLE_DEVICES=""`) to produce clean renders and controlled 3D mutations across all seven `vlm.py` categories (prompt-mismatch primitive swap, non-uniform scale squash, part deletion, seam-strip deletion / flipped normals, glossy/glare material override, UV border bleed / overlap, and high-poly subdivision).
    *   Stitch canonical contact sheets (`<= 1344x896`), format prompts with `_SYSTEM_PROMPT` and `_build_critique_prompt()`, validate all targets with `VisualCritique`, and emit `train.jsonl`, `eval.jsonl`, `real_inputs_val.jsonl`, and `visual_audit_dataset.zip`.

#### 10. `notebooks/somi_adversarial_review_colab_t4.ipynb` (Create)

*   **Type / Scope**: Colab T4 Training & Export Notebook (synced with Colab ID `1NDnUuiW3HGeM8UEmjPpPbgjsqLSE4rVr`)
*   **Proposed Changes**:
    *   Check T4 GPU, mount Google Drive, unpack dataset archive, load `unsloth/gemma-4-E2B-it-unsloth-bnb-4bit` via `FastVisionModel` with Vision + Language LoRA (`r=16`, `lora_alpha=16`).
    *   Run Baseline vs `somi-adversarial-review` evaluation across both `eval.jsonl` and `real_inputs_val.jsonl` (printing `json_valid_pct`, `passed_acc_pct`, `score_mae`, `defect_view_recall_pct`, and `hallucination_rate_pct`).
    *   Train with `SFTTrainer` + `UnslothVisionDataCollator` (`fp16=True`, `bf16=False`, `adamw_8bit`, `max_length=2048`), save LoRA checkpoints to Drive, and export merged `f16` text + `--mmproj` GGUFs via `llama.cpp/convert_hf_to_gguf.py` for winning runs.

#### 11. `tests/test_benchmark_vlm.py` (Create)

*   **Type / Scope**: Pure-Python Unit Tests
*   **Proposed Changes**:
    *   Test `load_visual_audit_samples()`, `passed_f1`, `defect_view_recall_pct`, and `hallucination_rate_pct` calculation on mock predictions (valid, invalid/truncated, false-positive on clean sample, missed view).
    *   Test `VisualAuditBenchmarkRunner` with mocked `LocalLlmClient` and `GpuLeaseManager` ensuring sequential lease acquire/release even on exceptions and `.json`/`.md` output generation.

#### 12. `tests/test_benchmark.py` (Modify)

*   **Type / Scope**: Unit Tests for End-to-End Benchmark Gating
*   **Proposed Changes**:
    *   Add assertions verifying `BenchmarkRunner` marks `status == "degraded"` as failed when `require_non_degraded=True`, and fails cases when `skip_vlm=False` and `vlm_passed=False` or `vlm_score < min_vlm_score`.

#### 13. `tests/test_llm.py` (Modify)

*   **Type / Scope**: Unit Tests for LoRA Argument Wiring
*   **Proposed Changes**:
    *   Add tests verifying `ModelProfile.vlm_lora` and `vlm_lora_scale` append `--lora-scaled` to `build_llama_server_command()` only when `role="vlm"`, leaving `role="coder"` unchanged.

#### 14. `README.md`, `src/harness/README.md`, `docs/designs/SITEMAP.md` (Modify)

*   **Type / Scope**: Repository Documentation & Design Index
*   **Proposed Changes**:
    *   Document `harness bench-vlm` and `[models.somi_audit]` in `README.md` and `src/harness/README.md`.
    *   Register the finalized design document in `docs/designs/SITEMAP.md`.

### Verification Plan

*   **Unit Tests**: Run `F:\Ai model harness\.venv\Scripts\python.exe -m pytest tests/ -v` and confirm all pure-Python tests (including `test_benchmark_vlm.py`, updated `test_benchmark.py`, and `test_llm.py`) pass with 0 failures.
*   **Dataset Schema & Split Integrity**: Validate every record in `train.jsonl`, `eval.jsonl`, and `real_inputs_val.jsonl` against `VisualCritique.model_validate()`, assert zero shared source mesh IDs between `train.jsonl` and `eval.jsonl`, and confirm all 7 `vlm.py` defect categories appear in both splits.
*   **Colab T4 Acceptance Gate**: Execute `somi_adversarial_review_colab_t4.ipynb` end-to-end; require `somi-adversarial-review` to achieve `json_valid_pct >= 98%` and improve `passed_acc_pct`, `defect_view_recall_pct`, and `hallucination_rate_pct` over zero-shot `gemma-4-E2B-it` on both `eval.jsonl` and `real_inputs_val.jsonl`.
*   **Local 6 GB RTX 4050 Integration & E2E Benchmark**:
    *   Run `uv run harness doctor` to confirm `somi-adversarial-review-Q4_K_M.gguf` and `mmproj-somi-adversarial-review-f16.gguf` resolve cleanly.
    *   Run `uv run harness bench-vlm --model-tier low` vs `uv run harness bench-vlm --model-tier somi_audit` and verify higher F1 / view recall and lower clean-case hallucination rate within `min_free_vram_mb = 2800`.
    *   Run `uv run harness bench --model-tier somi_audit` and verify hollow cube runs are rejected by VLM gating and peak VRAM remains under `5300 MB`.

--------------------------------------------------------------------------------

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
