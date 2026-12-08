# SigLIP2-Large-512 Modular Decision Auditor (`siglip2-decision-auditor`)

*   **Author:** sharanya
*   **Status:** Proposed
*   **Date:** 2026-12-07

--------------------------------------------------------------------------------

## Overview

`siglip2-decision-auditor` replaces single-tier autoregressive VLM decoding with a fast, calibrated, modular **Two-Tier Stage-5 Visual Auditor** for the Local 3D Asset Production Harness (`sharanya19/3d-model-harness`).

Tier 1 pairs a `google/siglip2-large-patch16-512` vision backbone (`~303M` parameters, FP16 on GPU, `~1.1 GB` peak VRAM, `< 0.5s` per 8-view asset) and its CPU-resident text encoder (`~30 ms`, `0 MB` VRAM) with **independent per-defect Gated Attention-MIL + Cosine Classifier heads**, **Asymmetric Loss (ASL)** + **Neon/Hydrogen binary KL distillation**, and **Jev-style (`arXiv:2609.24965`) conformal abstention + $K$-invariant OOD gating**. Clear passes and clear known defects are compiled deterministically into `VisualCritique` JSON (`VisualDecisionCompiler`), while only `ambiguous`, out-of-distribution (OOD), or borderline `prompt_mismatch` assets escalate to Tier 2 `VlmReviewer` (`llama-server.exe`) under `GpuLeaseManager`.

## The Problem

Runs 4 and 5 of `somi-adversarial-review` (`google/gemma-4-E2B-it`, `4.13 GB` total GGUF footprint: `3.19 GiB` `Q4_K_M` + `940 MB` `mmproj`, `560` vision tokens) eliminated stock clean-mesh hallucinations (`100.0% -> 5.0%`), but hit a structural ceiling for Stage-5 defect detection:

1.  **Low recall on geometric and UV defects (`32.5%` in Run 5):** On the held-out `eval.jsonl` (`n = 80`), five defect classes scored `0%` pass/fail recall (`wrong_orientation` `0/4`, `limb_stump_truncate` `0/3`, `part_truncate` `0/4`, `scale_squash` `0/3`, `uv_border_flash` `0/3`). In a generative decoder trained with cross-entropy, `8–14` positive examples per rare defect are outweighed by `158` clean-pass targets, causing the decoder to default to its clean-pass template (`defects = []`, `score ~ 91–100`) whenever visual confidence is moderate.
2.  **Extracting Gemma-4-E2B's `vision_tower` is a dead end:** Inspection of `F:\tmp\somi_merged\config.json` and `model.safetensors.index.json` revealed three blockers:
    *   **Non-standard linear layers:** The tower spans `659` keys across shards 1 and 5, requires `transformers==5.17.0`, and uses custom **`Gemma4ClippableLinear`** (`use_clipped_linears: true` with `input_min/max` and `output_min/max` buffers) rather than `nn.Linear`, breaking standard PEFT/LoRA and ONNX export.
    *   **Lossy spatial pooling:** `pooling_kernel_size=3` downsamples each image to `280` tokens, discarding the `3×3` spatial resolution needed for micro-defects (`uv_border_flash`, `seam_split`, `pinching`).
    *   **No text encoder:** An extracted `vision_tower` has no paired text encoder, making `prompt_mismatch` impossible without loading the `~4 GB` LLM.
3.  **Single-tier VLM latency and calibration limits:** Booting `llama-server.exe` on every asset consumes `> 3 GB` VRAM and `~6s` per critique while offering no calibrated probability band or explicit OOD signal to abstain on unseen Img23D failure modes.

## Goals

*   **Fast, Low-VRAM Tier 1 Auditing:** Run `google/siglip2-large-patch16-512` FP16 on the local 6 GB RTX 4050 in `~1.1 GB` peak VRAM and `< 0.5s` across all 8 canonical `512×512` views (`HERO_3Q`..`WIREFRAME`), covering all 8 pure-visual defects plus CPU-text `prompt_mismatch` (`~30 ms`, `0 MB` VRAM).
*   **Calibrated Restraint & Jev-Style Abstention (`arXiv:2609.24965`):** Guarantee `clean FP <= 5%` via per-head Temperature Scaling (`T_c`) and Conformal `(tau_low, tau_high)` abstention bands, escalating only `ambiguous`, OOD (`MeanEnergy` / Ledoit-Wolf Mahalanobis `D_M`), or borderline `prompt_mismatch` cases to Tier 2 `VlmReviewer` (`llama-server.exe`).
*   **Automatic View Localization:** Produce per-defect `primary_defect_view = argmax_k a_{c,k}` directly from independent `GatedAttentionMIL` attention weights without multi-defect interference.
*   **O(1) Additive Future Defect Growth:** Support adding new defect classes (e.g., #9 `cloth_clipping`, #10 `rigging_skin_tear`) in `< 30s` on cached 8-view features by freezing the backbone and existing heads `1..8`, with zero catastrophic forgetting and $K$-invariant OOD thresholds.
*   **Clean `GpuLeaseManager` Integration:** Keep Tier 1 isolated in a `Win32JobObject` subprocess/sidecar so CUDA context never leaks before `GpuLeaseManager` (`min_free_vram_mb = 2800`) acquires VRAM for Tier 2 escalation.

## Non-Goals

*   **No Stage 1, Stage 2, or Stage 4 changes:** Planning (`AssetSpec`) and Blender `tier1_op`/`exec_bpy` repair logic are out of scope.
*   **No replacement of Tier 2 `VlmReviewer`:** Open-ended natural-language reasoning on `ambiguous` or OOD assets remains with `llama-server.exe` (`somi-adversarial-review` / `gemma-4-E2B-it`).
*   **No coupled softmax or shared cross-class final MLP:** Defect heads must remain strictly decoupled per class to preserve O(1) additive growth.
*   **No `src/harness/` edits during initial offline R&D:** Prototype training, calibration, and evaluation live under `scripts/siglip2_decision/` and `tests/test_siglip2_decision.py`; `src/harness/llm/vlm.py` Tier-1 sidecar wiring follows only after offline benchmark gates pass.
*   **No fitting on blind `eval.jsonl`:** Calibration temperatures `T_c`, conformal `(tau_low, tau_high)`, Platt parameters, and Mahalanobis `(mu_clean, Sigma^-1)` must never read `eval.jsonl`.

## Resolved Architecture Decisions (Hydrogen Council Consensus)

The Hydrogen Council converged on all architectural, loss/calibration, and systems-fit questions:

1.  **Backbone:** `google/siglip2-large-patch16-512` (`~303M` vision encoder in FP16 on GPU `~1.1 GB`, standard `nn.Linear` layers, native `512×512` matching [`pipeline.py`](file:///F:/Ai%20model%20harness/src/harness/pipeline.py), paired text encoder on CPU in `~30 ms` / `0 MB` VRAM).
2.  **Asset-Level vs. Per-View Representation:** Mean-pool SigLIP2's `pooler_output` across the 8 views into a single `1024`-d `h_asset(x)` for pre-head Mahalanobis `D_M(h_asset)` and `prompt_mismatch`, while extracting `32×32×1024` patch grids per view with `Global + H-axis + W-axis + 2×2 Quadrant GeM` + learnable `View-ID` embeddings for spatial/orientation defects.
3.  **Per-Defect Head & Calibration:** Independent `GatedAttentionMIL` -> `LayerNorm -> Linear(256->128) -> GELU -> Dropout(0.25) -> CosineClassifier(s=16, init b_c=-2.5)` trained with `LP-FT -> LoRA` (top 4–6 blocks), **ASL** (`gamma_neg=4, gamma_pos=0, m=0.05`) + Effective-Number weights (`beta=0.99`) on Blender rows, and **Independent Binary KL / Soft-BCE** (`T_kd=2.0`) on Neon/Hydrogen distilled real rows.

## Critical User Journeys (CUJs)

### CUJ 1: Local RTX 4050 Training & Calibration on `dataset_v5` + Neon/Hydrogen Distillation

*   **Given**: `dataset_v5` (`~316–600` assets with 8 canonical `512×512` views per asset: deterministic Blender hard-label rows + Neon/Hydrogen teacher-distilled real Img23D/Objaverse rows) partitioned mesh-disjointly into `train`, `calib`, and blind `eval.jsonl`, plus `real_inputs_val.jsonl`.
*   **When**: The developer runs `train_eval.py` locally on the RTX 4050:
    1.  **Phase 1 (Linear Probe, 5–10 epochs):** Freeze `siglip2-large-patch16-512` and train only the GeM projections, `View-ID` embeddings, and per-defect heads.
    2.  **Phase 2 (Top-Block LoRA):** Unfreeze LoRA (`r=8..16`, `alpha=16`, dropout `0.1`, `lr=1e-4` LoRA / `5e-4` heads) on the top 4–6 vision blocks using 3D-safe augmentations only, optimizing `L_ASL + lambda_kd * L_kd`.
    3.  **Phase 3 (Calibration & OOD Fit on `calib`):** Fit per-head `T_c`, Conformal `(tau_low, tau_high)` targeting `clean FP <= 5%`, `MeanEnergy` threshold, Ledoit-Wolf Mahalanobis `(mu_clean, Sigma^-1)` on the `~158` clean `h_asset` vectors, and 2-param Platt scaling for `prompt_mismatch`.
*   **Then**: `train_eval.py` evaluates once on blind `eval.jsonl` and `real_inputs_val.jsonl`, reporting per-class recall, `clean FP <= 5%`, `primary_defect_view` localization accuracy, and abstention/escalation rate.

### CUJ 2: Two-Tier Stage-5 Inference Under `GpuLeaseManager`

*   **Given**: A generated or Img23D 3D asset rendered into 8 canonical `512×512` views (`HERO_3Q`..`WIREFRAME`) and its prompt string, entering Stage 5 in [`pipeline.py`](file:///F:/Ai%20model%20harness/src/harness/pipeline.py).
*   **When**: Stage 5 launches the Tier-1 SigLIP2 sidecar inside a `Win32JobObject` (`~1.1 GB` VRAM, `< 0.5s`):
    *   If all 8 defect heads and `prompt_mismatch` fall outside their `[tau_low, tau_high]` abstention bands and both `MeanEnergy` and `D_M(h_asset)` are in-distribution, `VisualDecisionCompiler` `g()` deterministically builds a `VisualCritique` JSON (`passed`, `overall_score`, `defects` with `primary_defect_view`) and exits without booting `llama-server.exe`.
    *   If any head lands in `[tau_low, tau_high]` (`"ambiguous"`), `prompt_mismatch` is borderline, or `MeanEnergy` / `D_M(h_asset)` flags OOD, the Tier-1 sidecar exits (releasing all CUDA memory via `Win32JobObject`), and Stage 5 acquires [`GpuLeaseManager`](file:///F:/Ai%20model%20harness/src/harness/gpu_lease.py) (`min_free_vram_mb = 2800`) to run Tier 2 `VlmReviewer` (`llama-server.exe`) in [`vlm.py`](file:///F:/Ai%20model%20harness/src/harness/llm/vlm.py).
*   **Then**: Clear assets finish Stage 5 in `< 0.5s`, while uncertain or novel artifacts receive full open-ended VLM critique within the 6 GB VRAM budget.

### CUJ 3: O(1) Addition of Defect #9 (`cloth_clipping`) in `< 30s`

*   **Given**: A newly labeled set of positive/negative examples for defect #9 (e.g., `cloth_clipping` or `rigging_skin_tear`) and cached 8-view SigLIP2 features from the frozen backbone.
*   **When**: The developer invokes `train_eval.py --add-head cloth_clipping`, which freezes `siglip2-large-patch16-512`, heads `1..8`, and the pre-head `h_asset` Mahalanobis centroid, then trains only `head_9` (`~60K` params), `T_9`, and `(tau_low_9, tau_high_9)` on cached features.
*   **Then**: Training and calibration finish in `< 30s` with `0%` change to heads `1..8` and no shift in the $K$-invariant `MeanEnergy` or `D_M(h_asset)` OOD gates.

## Technical Plan (Architecture)

```text
  8 Canonical Views (512x512)                     Asset Text Prompt
  [HERO_3Q, FRONT, BACK, LEFT,                     (string, ~1-20 tokens)
   RIGHT, TOP, MACRO_DETAIL, WIREFRAME]                     |
           |                                                v
           v (GPU FP16, ~1.1 GB peak VRAM)        +--------------------+
  +-------------------------------------+         | SigLIP2 Text Enc.  |
  | google/siglip2-large-patch16-512    |         | (CPU, ~30 ms,      |
  | (~303M, nn.Linear, LoRA top 4-6 blk)|         |  0 MB VRAM)        |
  +--------+-------------------+--------+         +---------+----------+
           |                   |                            | e_prompt_cpu
           |                   v (pooler_output, 8x1024)    | (1024-d)
           |          +-----------------+                   |
           |          | Mean-Pool Views |                   |
           |          | -> h_asset (1024)|                  |
           |          +---+----------+--+                   |
           |              |          |                      |
           |              v          +--------> cos_sim --->+
           |    +------------------+                |
           |    | Ledoit-Wolf D_M  |                v
           |    | (4 MB, < 1 ms)   |       +------------------+
           |    +---------+--------+       | 2-Param Platt    |
           |              |                | prompt_mismatch  |
           v (patch grid: 8 x 32x32x1024)  +--------+---------+
  +-------------------------------------+           |
  | View Encoder (per view k = 1..8)    |           |
  | Global + H-axis + W-axis + 2x2 GeM  |           |
  | -> Linear(256) + LayerNorm          |           |
  | + Learnable View-ID Emb e_view(k)   |           |
  +------------------+------------------+           |
                     | v_1 .. v_8 (8 x 256-d)       |
                     v                              |
  +-------------------------------------+           |
  | Modular Per-Defect Heads (c = 1..K) |           |
  | Independent GatedAttentionMIL       |           |
  |  -> primary_defect_view = argmax a_k|           |
  |  -> LN -> Linear(256->128) -> GELU  |           |
  |  -> Dropout(0.25)                   |           |
  |  -> CosineClassifier(s=16, b=-2.5)  |           |
  +------------------+------------------+           |
                     | logits z_1..z_K              |
                     v                              v
  +-------------------------------------------------------------------+
  | Calibration, OOD & Two-Tier Gate                                  |
  |  - Per-head Temp Scaling T_c -> p_c = sigmoid(z_c / T_c)          |
  |  - Conformal Band (tau_low_c, tau_high_c) [clean FP <= 5%]        |
  |  - K-invariant MeanEnergy = -(1/K) * sum_c log(1 + exp(z_c/T_c))  |
  |  - Mahalanobis D_M(h_asset) + Platt prompt_mismatch               |
  +-----------------+-------------------------------+-----------------+
                    | Clear pass / Clear defect     | Ambiguous / OOD / Borderline
                    v                               v
  +---------------------------------+   +------------------------------------+
  | VisualDecisionCompiler g()      |   | Release Tier 1 (Win32JobObject)    |
  | -> VisualCritique JSON (< 0.5s) |   | -> GpuLeaseManager (min_free=2800) |
  +---------------------------------+   | -> Tier 2 VlmReviewer (llama-srv)  |
                                        +------------------------------------+
```

### 1. Backbone (`google/siglip2-large-patch16-512`)

*   **Vision Encoder (GPU FP16):** `~303M` parameters (`~650 MB` weights, `~1.1 GB` peak VRAM for an 8-view `512×512` batch). Native `512×512` input matches [`pipeline.py`](file:///F:/Ai%20model%20harness/src/harness/pipeline.py) (`resolution: 512`) directly, eliminating contact-sheet downscaling and preserving `32×32` patch grids (`1,024` tokens/view) for fine UV/seam defects. All projections use standard `nn.Linear`, enabling clean LoRA and ONNX export.
*   **Text Encoder (CPU FP32/INT8):** Runs on CPU for the asset's prompt string (`~30 ms`, `0 MB` VRAM) to produce `e_prompt_cpu` (`1024`-d).
*   **Shared Asset Embedding `h_asset(x)`:** Mean-pooling SigLIP2's native `pooler_output` across the 8 views produces a single `1024`-d vector `h_asset(x)` that sits *before* all defect heads. It feeds both Mahalanobis OOD detection and `prompt_mismatch` scoring, ensuring future head additions never invalidate OOD geometry.

### 2. Spatial & Orientation-Preserving View Encoder

Standard ViT global average pooling erases 2D layout, aspect ratio (`scale_squash`), and upright-vs-sideways orientation (`wrong_orientation`). For each view $k \in \{\text{HERO\_3Q}, \text{FRONT}, \text{BACK}, \text{LEFT}, \text{RIGHT}, \text{TOP}, \text{MACRO\_DETAIL}, \text{WIREFRAME}\}$:

1.  Extract the `32×32×1024` spatial patch grid $\mathbf{P}_k$.
2.  Compute **Multi-Scale Axis-Aware GeM Pooling** (learnable $p$, initialized $p=3.0$):
    *   **Global GeM** over all $32\times 32$ patches (`1` vector)
    *   **$H$-axis GeM** (pooling width to preserve vertical top/bottom distribution for `wrong_orientation`)
    *   **$W$-axis GeM** (pooling height to preserve horizontal silhouette/aspect cues for `scale_squash`)
    *   **$2\times 2$ Quadrant GeM** (`4` quadrant vectors)
3.  Concatenate/pool the spatial descriptors, project via `Linear(256) + LayerNorm`, and add a **learnable `View-ID` embedding** $\mathbf{e}_{\text{view}(k)} \in \mathbb{R}^{256}$ so every head distinguishes `FRONT` from `TOP` or `WIREFRAME`.

### 3. Modular Per-Defect Heads (Zero Cross-Class Coupling)

Each pure-visual defect class $c \in \{1 \dots K\}$ owns a completely independent module (`~60K` params):

1.  **Independent `GatedAttentionMIL` (Ilse et al., ICML 2018):**
    $$a_{c,k} = \text{softmax}_k\!\left(\mathbf{w}_c^\top\bigl(\tanh(\mathbf{V}_c \mathbf{v}_k) \odot \sigma(\mathbf{U}_c \mathbf{v}_k)\bigr)\right), \quad \mathbf{m}_c = \sum_{k=1}^{8} a_{c,k}\mathbf{v}_k$$
    Each defect attends independently over the 8 view vectors $\mathbf{v}_1 \dots \mathbf{v}_8$, yielding automatic view localization **`primary_defect_view = argmax_k a_{c,k}`** with zero multi-defect attention competition.
2.  **Shallow Bottleneck + Cosine Classifier (*Baseline++*, Chen et al., ICLR 2019):**
    $$\mathbf{z}_c = \text{Dropout}_{0.25}\!\left(\text{GELU}\!\left(\text{Linear}_{256 \to 128}\!\left(\text{LayerNorm}(\mathbf{m}_c)\right)\right)\right)$$
    $$\text{logit}_c = s \cdot \cos(\mathbf{w}_c, \mathbf{z}_c) + b_c, \quad s = 16, \; b_c^{\text{init}} = -2.5$$
    Unit-norm weights/features prevent magnitude explosion on rare defects (`8–14` positives), while the learnable bias initialized at $b_c = -2.5$ prevents orthogonal/unseen features ($\cos = 0$) from defaulting to $p = 0.5$ and spiking clean false positives.

### 4. Losses, Backbone Adaptation & Distillation

*   **LP-FT $\to$ LoRA Adaptation (Kumar et al., ICLR 2022):**
    *   **Phase 1 (Linear Probe, 5–10 epochs):** Freeze SigLIP2 backbone; train View Encoder + per-defect heads (`lr = 5e-4`). Preserves pretrained OOD geometry.
    *   **Phase 2 (Top-Block LoRA):** Attach LoRA (`r = 8..16`, `alpha = 16`, `dropout = 0.1`, `lr = 1e-4`) to `q,k,v,o` of the **top 4–6 vision blocks** only.
*   **3D-Safe Augmentations:**
    *   *Allowed:* Mild brightness/contrast/gamma ($\pm 10\%$), subtle blur/JPEG noise, tiny border crop/zoom ($\le 3\text{–}5\%$), and **paired `LEFT`/`RIGHT` horizontal flip** (swapping `LEFT` and `RIGHT` `View-ID`s together).
    *   *Forbidden:* $90^\circ/180^\circ$ rotations (`wrong_orientation`), aggressive random crops (`limb_stump_truncate`), aspect-ratio warps (`scale_squash`), and naive MixUp.
*   **Hybrid Loss:**
    *   **Deterministic Blender rows (hard labels $y_c \in \{0,1\}$):** **Asymmetric Loss (ASL, Ridnik et al., ICCV 2021)** with $\gamma_{\text{neg}} = 4$, $\gamma_{\text{pos}} = 0$, probability-shift margin $m = 0.05$, weighted by **Effective-Number positive weights** $w_c = \frac{1-\beta}{1-\beta^{n_c}}$ ($\beta = 0.99$, Cui et al., CVPR 2019).
    *   **Neon/Hydrogen distilled real rows (soft teacher probs $p_{t,c} \in [0,1]$):** **Independent Binary KL / Soft-BCE** per head ($T_{\text{kd}} = 2.0$, $\lambda_{\text{kd}} \in [0.5, 1.0]$):
        $$\mathcal{L}_{\text{kd}} = \sum_{c=1}^{K} T_{\text{kd}}^2 \cdot \mathrm{KL}\!\left(\mathrm{Bern}(p_{t,c}) \,\|\, \mathrm{Bern}(\sigma(\text{logit}_c / T_{\text{kd}}))\right)$$
        Avoids softmax KL across non-mutually-exclusive defects and remains numerically stable as $p_{t,c} \to 0$.

### 5. Calibration, OOD & Two-Tier Gate

1.  **Per-Head Temperature Scaling:** Fit $T_c$ on the held-out `calib` split via binary NLL ($p_c = \sigma(\text{logit}_c / T_c)$), absorbing $s$ and correcting ASL's $m = 0.05$ shift.
2.  **Conformal Abstention Band (`arXiv:2609.24965`):** Calibrate per-head $(\tau_{\text{low}, c}, \tau_{\text{high}, c})$ on `calib` to guarantee `clean FP <= 5%`. Any $p_c \in [\tau_{\text{low}, c}, \tau_{\text{high}, c}]$ is marked `"ambiguous"` and triggers Tier-2 escalation.
3.  **$K$-Invariant Dual OOD Gate:**
    *   **`MeanEnergy`:** $E_{\text{mean}}(x) = -\frac{1}{K} \sum_{c=1}^{K} \log(1 + \exp(\text{logit}_c / T_c))$, invariant as $K$ grows from 8 to 9+.
    *   **Ledoit-Wolf Mahalanobis Distance:** $D_M(h_{\text{asset}}) = \sqrt{(h_{\text{asset}} - \mu_{\text{clean}})^\top \Sigma^{-1} (h_{\text{asset}} - \mu_{\text{clean}})}$ fit on the `~158` clean `calib`/`train` `h_asset` vectors (`1024×1024` matrix = `4 MB`, `< 1 ms` runtime).
4.  **`prompt_mismatch` Head:** 2-parameter Platt/logistic calibrator on $\cos(h_{\text{asset}}, e_{\text{prompt\_cpu}})$ with its own abstention band for borderline prompt alignment.
5.  **`VisualDecisionCompiler` `g() -> VisualCritique`:** Deterministic compiler mapping non-escalated head outputs (`p_c > tau_high_c`, `primary_defect_view`, `prompt_mismatch`) into schema-valid [`VisualCritique`](file:///F:/Ai%20model%20harness/src/harness/schemas.py) JSON (`passed`, `overall_score`, `defects`).

## Alternatives Considered

### Alternative A: Extract Gemma-4-E2B `vision_tower`

*   **Pros**: Reuses weights already present in `somi-adversarial-review`.
*   **Cons**: `659` keys across shards 1 & 5, requires `transformers==5.17.0` and custom `Gemma4ClippableLinear` (breaks LoRA/ONNX), `pooling_kernel_size=3` (`280` tokens) blurs micro-defects, and lacks a paired text encoder for `prompt_mismatch`.
*   **Reason for Rejection**: Rejected by Hydrogen Council; `google/siglip2-large-patch16-512` solves all three issues cleanly.

### Alternative B: Coupled Softmax or Shared Cross-Class MLP

*   **Pros**: Slightly fewer parameters across 8 heads.
*   **Cons**: Forces mutually exclusive competition on multi-defect meshes and requires full head retraining whenever defect #9 (`cloth_clipping`) is added.
*   **Reason for Rejection**: Rejected; independent per-defect `GatedAttentionMIL` + `CosineClassifier` heads give O(1) additive growth and clean `primary_defect_view` attribution.

### Alternative C: `Qwen3-VL-2B` Single-Tier VLM

*   **Pros**: Single model handles both visual defects and open-ended critique.
*   **Cons**: Multi-second autoregressive decoding on every asset, high VRAM footprint (`> 3 GB`), no native calibrated abstention band or `4 MB` Mahalanobis OOD check, and suffers from the same rare-defect cross-entropy imbalance.
*   **Reason for Rejection**: Rejected as Tier 1; two-tier routing reserves slow VLM decoding strictly for ambiguous/OOD cases.

### Alternative D: Prompt-Only Engineering on `somi-adversarial-review`

*   **Pros**: Zero training or new dependencies.
*   **Cons**: Empirically failed in local A/B tests (`0/6 -> 2/6` subtle catches while re-introducing `1/6` clean hallucinations).
*   **Reason for Rejection**: Rejected; prompt engineering cannot shift the SFT-learned clean-pass boundary without degrading precision.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **VRAM & Thermal Compliance:** Tier 1 must run within `~1.1 GB` peak VRAM (`< 0.5s` per 8-view asset) inside a `Win32JobObject`-managed subprocess/sidecar so all CUDA allocations are reclaimed before [`GpuLeaseManager`](file:///F:/Ai%20model%20harness/src/harness/gpu_lease.py) acquires `min_free_vram_mb = 2800` for Tier 2 `llama-server.exe`.
*   **Dependency Isolation:** `pyproject.toml` currently has no `torch`/`transformers` dependency; keep `siglip2_decision` dependencies isolated in an optional extra or dedicated environment until Tier-1 sidecar integration is promoted.
*   **Data Hygiene & Anti-Leakage:** `eval.jsonl` (`n = 80`) and `real_inputs_val.jsonl` (`n = 5`) are strictly read-only during final evaluation and never participate in training, `T_c` fitting, Conformal `(tau_low, tau_high)` selection, or Mahalanobis covariance estimation.
*   **Disk Placement:** Cached 8-view feature tensors and trained checkpoints live on `F:\` (`> 100 GB` free) or Google Drive—never on `C:\`.
*   **Rollout & Rollback:** Offline scripts under `scripts/siglip2_decision/` must clear all `eval.jsonl` and `real_inputs_val.jsonl` gates before wiring Tier 1 into [`vlm.py`](file:///F:/Ai%20model%20harness/src/harness/llm/vlm.py); rolling back is a config flag disabling the Tier-1 sidecar and routing all assets directly to Tier 2 `VlmReviewer`.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Target Files to Create/Modify

#### 1. `scripts/siglip2_decision/model.py` (Create)

*   **Type / Scope**: Core SigLIP2-Large-512 View Encoder, Per-Defect Heads & CPU Text Encoder Module
*   **Proposed Changes**:
    *   Implement `GeMViewEncoder` taking `32×32×1024` patch grids across 8 views, computing `Global + H-axis + W-axis + 2×2 Quadrant GeM`, projecting to `256`-d + `LayerNorm`, and adding learnable `View-ID` embeddings (`HERO_3Q`..`WIREFRAME`).
    *   Implement `GatedAttentionMILHead` (`LayerNorm -> Linear(256->128) -> GELU -> Dropout(0.25) -> CosineClassifier(s=16, init b_c=-2.5)`) returning `(logit_c, attention_weights_c)` so `primary_defect_view = argmax_k a_{c,k}`.
    *   Implement `SigLIP2DecisionAuditor` wrapping `google/siglip2-large-patch16-512` (FP16 GPU vision, CPU text encoder for `e_prompt_cpu`), exposing `h_asset` (`1024`-d mean-pooled `pooler_output`), modular `ModuleDict` of per-defect heads, and `add_defect_head(name)` for O(1) growth.

#### 2. `scripts/siglip2_decision/losses_and_calib.py` (Create)

*   **Type / Scope**: ASL, Binary KL Distillation, Temperature/Conformal Calibration, OOD & Decision Compiler
*   **Proposed Changes**:
    *   Implement `AsymmetricLoss` (`gamma_neg=4, gamma_pos=0, m=0.05`) with `effective_number_weights(counts, beta=0.99)`.
    *   Implement `independent_binary_kl_loss(logits, soft_targets, T_kd=2.0)` for Neon/Hydrogen distilled real rows.
    *   Implement `fit_per_head_temperature()`, `fit_conformal_abstain_bands()` (`clean FP <= 5%`), `fit_platt_prompt_mismatch()`, `MeanEnergy` (`-(1/K) * sum_c log(1 + exp(z_c/T_c))`), and `LedoitWolfMahalanobis` (`mu_clean`, `Sigma^-1` on `1024`-d `h_asset`).
    *   Implement `VisualDecisionCompiler.compile(...) -> dict` (`g() -> VisualCritique` JSON or `escalate_tier2 = True` with reason).

#### 3. `scripts/siglip2_decision/train_eval.py` (Create)

*   **Type / Scope**: Local RTX 4050 Training, Calibration, Blind Eval & O(1) Head-Growth CLI
*   **Proposed Changes**:
    *   Implement `LP-FT -> LoRA` (top 4–6 blocks) training loop with 3D-safe augmentations (`LEFT`/`RIGHT` paired flip, mild photometric/border crop only).
    *   Implement `--add-head <defect_name>` mode freezing backbone + existing heads and training + calibrating only the new head on cached features in `< 30s`.
    *   Evaluate on blind `eval.jsonl` and `real_inputs_val.jsonl`, emitting per-class recall, clean FP rate, view-localization accuracy, and Tier-2 escalation rate.

#### 4. `tests/test_siglip2_decision.py` (Create)

*   **Type / Scope**: CPU-Only Unit Tests (no GPU or Hugging Face weights required)
*   **Proposed Changes**:
    *   Test `GeMViewEncoder` and `GatedAttentionMILHead` shapes, `primary_defect_view` argmax indexing, and `CosineClassifier` bias initialization (`b_c = -2.5`).
    *   Test `add_defect_head()` freezes existing heads `1..K` with zero parameter/output drift on heads `1..K` and invariant `MeanEnergy` behavior.
    *   Test `AsymmetricLoss`, `independent_binary_kl_loss` stability at `p_t -> 0`, `LedoitWolfMahalanobis` PSD/4 MB footprint, Conformal `clean FP <= 5%` calibration, and `VisualDecisionCompiler` escalation vs. direct `VisualCritique` output.

#### 5. Future: `src/harness/llm/vlm.py` (Modify — Deferred Post-Gate)

*   **Type / Scope**: Stage-5 Tier-1 Sidecar & Tier-2 Escalation Integration
*   **Proposed Changes**:
    *   Add optional Tier-1 `Win32JobObject` sidecar invocation before [`GpuLeaseManager`](file:///F:/Ai%20model%20harness/src/harness/gpu_lease.py) boots `llama-server.exe`, escalating to Tier 2 `VlmReviewer` only when `VisualDecisionCompiler` flags `ambiguous`, OOD, or borderline `prompt_mismatch`.

#### 6. `docs/designs/SITEMAP.md` (Modify)

*   **Type / Scope**: Design Document Index
*   **Proposed Changes**:
    *   Register `siglip2_decision_auditor.md` with date, author, components, and summary.

### Verification Plan

*   **Unit Tests:** Run `uv run --extra dev python -m pytest tests/test_siglip2_decision.py -v` and confirm `100%` pass on shapes, O(1) head addition invariance, ASL/KL numerical stability, Mahalanobis/Conformal math, and `VisualDecisionCompiler` routing.
*   **Full Suite Regression:** Run `uv run --extra dev python -m pytest -q` and confirm all existing harness tests continue to pass with `0` failures.
*   **Offline Benchmark Gate (`dataset_v5`):**
    *   Verify blind `eval.jsonl` (`n = 80`) achieves `clean FP <= 5.0%`, lifts defect recall substantially above Run 5's `32.5%` (especially on the 5 previously `0%` geometric/UV classes), and accurately localizes `primary_defect_view`.
    *   Verify `real_inputs_val.jsonl` (`n = 5`) catches real Img23D/character failures (`bench_02_img23d_bare_prop`, `real_02`, `real_05`) via Tier 1 or Tier-2 escalation.
*   **O(1) Defect Growth Check:** Run `train_eval.py --add-head cloth_clipping` on cached features and verify `< 30s` wall-clock time, `0%` drift on heads `1..8`, and unchanged `MeanEnergy` / `D_M` OOD thresholds.
*   **Local 6 GB RTX 4050 VRAM & Latency Check:** Profile Tier-1 8-view inference (`<= 1.1 GB` peak VRAM, `< 0.5s` latency) and verify clean `Win32JobObject` teardown before `GpuLeaseManager` (`min_free_vram_mb = 2800`) launches Tier 2 `llama-server.exe`.

--------------------------------------------------------------------------------

## Experiment Log: Three Decision Model Iterations

### Iteration 1 — `SigLIP2-Large-512` (`303M`) + Modular Decision Layer (`v0 -> v2 -> v3 -> v4a`)

Measured on blind `eval.jsonl` (`n = 80`) and `real_inputs_val.jsonl` (`n = 5`):

| Run | Configuration | Train Time | VRAM / Latency | `passed_acc` | `halluc_rate` | `view_recall` | `view_prec` | `esc_rate` | `real_inputs_val` (`n = 5`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (Run 5)** | `gemma-4-E2B` (`5.13B`, `4.13 GB`) | ~40 min (T4) | `4.13 GB` / `5.86s` | `67.50%` | `5.00%` | `32.50%` | `72.20%` | — | `3/5` direct |
| **`SigLIP2` v0** | Frozen head | `41.7s` | `834 MB` / `0.52s` | `73.75%` | `40.00%` | `15.00%` | `7.23%` | `87.50%` | `3/5` direct + `1/5` OOD |
| **`SigLIP2` v2** | Šidák `max_clean_fp=0.015` + `0.35 * L_view` | `41.2s` | `834 MB` / `0.52s` | `80.00%` | `2.50%` (`39/40`) | `55.00%` | `71.88%` | `98.75%` (unshifted ASL) | `0/5` direct (`5/5` esc) |
| **`SigLIP2` v3** | 6-agent Hydrogen Vision Teacher `0.6 * IndependentBinaryKLLoss` (180 `train.jsonl` sheets) + 2-param Platt shift | `32.6s` | `834 MB` / `0.52s` | `76.25%` | **`0.00%` (`40/40`)** | `32.50%` | `61.90%` | **`7.50%`** | `1/5` direct (`real_06_bench02`) + `1/5` OOD (`real_05`) |
| **`SigLIP2` v4a** | 3-seed ensemble `[42, 137, 2026]`, `lambda_kd=0.25`, 96th-pct `tau_high` | `98.3s` | `~834 MB` / `~0.52s` | **`82.50%`** | **`2.50%`** | `42.50%` | `53.12%` | `48.75%` | `0/5` direct (`2/5` esc: `real_05` OOD, `real_06` std) |

*   **`SigLIP2` v4a Per-Class F1 (`eval.jsonl`):** `1.00` on `scale_squash` and `missing_material`; `0.80` `melted_clay_surface`; `0.75` `limb_stump_truncate`, `seam_tear`, `glare_blowout`; `0.73` `prompt_mismatch`; `0.67` `wrong_orientation` and `part_truncate`; `0.00` `uv_border_flash` (`0.687` `calib_val` macro-F1 in v3).
*   **Artifacts:** `scripts/siglip2_decision/{model.py, losses_and_calib.py, train_eval.py, upload_to_hf.py}`, `tests/test_siglip2_decision.py` (`11 passed`), Drive backup `outputs/somi-siglip2-decision-auditor-v2.zip`.

### Iteration 2 — `Gemma-4-Vision-Only` (`167.4M`) + Modular Decision Layer (`scripts/siglip2_decision/gemma_vision_eval.py`)

*   **Setup:** Extracted **only** `model.vision_tower.*` (`658` tensors, `167.4M` params, `dim = 768`, from `model-00005-of-00005.safetensors`, `0` LLM weights, `missing_keys = []`, FP16 CUDA). Peak VRAM `1,574.1 MB`, 8-view forward `2,583.7 ms` (at `max_soft_tokens = 280`), head latency `3.43 ms`.
*   **Results (`eval.jsonl`, `n = 80`):**
    *   **Pure `Gemma4-Vision` (no text):** `78.75%` acc (`n = 80`) / `83.56%` (`n = 73` visual-only), `10.0%` hallucination, `47.5%` / `54.55%` view recall, `28.75%` escalation.
    *   **`Gemma4-Vision + SigLIP2-CPU-text` (full 10-class, `n = 80`):** **`83.75%` acc**, **`57.50%` view recall**, `62.50%` view precision, `10.0%` hallucination (`36/40`), **`28.75%` escalation**; **4 classes at `1.00` F1** (`melted_clay_surface`, `scale_squash`, `missing_material`, `glare_blowout`), `wrong_orientation` `0.86`, `limb_stump_truncate` `0.75`, `prompt_mismatch` `0.73`, `seam_tear` `0.57`, `part_truncate` `0.50`, `uv_border_flash` `0.00`.
    *   **`real_inputs_val.jsonl` (`n = 5`):** **`3/5` direct fail (`real_02`, `real_05`, `real_06`) + `2/5` escalated (`real_01` OOD, `real_04`) = `5/5` (`100%`) caught or escalated.**

### Iteration 2b — Trimmed `Gemma-4-Vision` (`167.4M`, `scripts/siglip2_decision/gemma_vision_trimmed.py`)

Evaluating `max_soft_tokens` trimming (`280 -> 140 -> 70`) with `97.5th`-percentile clean `tau_high` calibration on the RTX 4050 (`+ SigLIP2-CPU-text`):

| `max_soft_tokens` | Patches/Tile (Soft/Tile) | `tau_high` | Latency (ms/asset) | Peak VRAM (MB) | `passed_acc` | `halluc_rate` | `view_recall` | `esc_rate` | `real_inputs_val` (`n = 5`) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `280` (base) | `2520` (`256`, `16×16`) | `96.0th` | `2,583.7` | `1,574.1` | `83.75%` | `10.00%` | `57.50%` | `28.75%` | `3/5` direct (`5/5` caught/esc) |
| `140` | `1260` (`121`, `11×11`) | `97.5th` | `485.4` (`5.3×`) | `618.0` | `76.25%` | `25.00%` | `62.50%` | `38.75%` | `3/5` direct |
| `70` (**winner**) | `630` (`64`, `8×8`) | `97.5th` | **`186.2` (`13.9×`)** | **`485.1` (`3.2×`)** | `81.25%` | `15.00%` | `32.50%` | `22.50%` | **`4/5` (`80%`) direct + `1/5` (`real_01`) esc = `5/5`** |

*   **Takeaway:** `max_soft_tokens = 70` cuts 8-view latency **13.9×** (`2,583.7 ms -> 186.2 ms`) and VRAM **3.2×** (`1,574.1 MB -> 485.1 MB`) while catching `4/5` real harness inputs directly (`real_01` escalated), though clean hallucinations remained at `15.0%` (`uv_border_flash` F1 `0.0000`).

### Iteration 3 — `DINOv2-Large` Probe Ablation & `PixelJev` (`arXiv:2609.29283v1`) Tier-2 Interface (Completed)

#### 3a. `DINOv2-Large` (`304.4M`) Surface/UV Probe Ablation (`scripts/siglip2_decision/dinov2_eval.py`)

*   **Setup:** `facebook/dinov2-large` (`304.4M`, FP16 CUDA, `518×518` tiles) + identical 3-seed Modular Decision Layer (`96.5th`-pct `tau_high`).
*   **Results (`eval.jsonl`, `n = 80`):** `884.1 MB` peak VRAM, `478.3 ms`/asset; `77.5%` acc (`79.45%` pure visual `n = 73`), `10.0%` hallucination, `35.0%` view recall, `37.5%` escalation, `3/5` `real_inputs_val` (`real_02`, `real_04`, `real_05`).
*   **Takeaway:** **`uv_border_flash` F1 = `0.0000`** — `DINOv2-Large` did not crack `uv_border_flash` and trailed both `SigLIP2-Large-512` (`82.50%` acc, `2.50%` hallucination) and `Gemma-4-Vision` (`83.75%` / `81.25%` acc).

#### 3b. `PixelJev` Tier-2 VLM Decision Interface (`scripts/siglip2_decision/pixeljev_tier2.py`)

*   **Setup:** `somi-adversarial-review-Q4_K_M.gguf` + `mmproj-somi-adversarial-review-f16.gguf` via `llama-server.exe --reasoning off` (required to suppress Gemma 4's `<|channel>` token at position 0), firing 4 atomic 1-token binary questions (`prompt_match`, `orientation`, `completeness`, `surface_quality`) over a shared `1344×896` image KV prefix.
*   **Latency & Vocab Mass:** **`0.719s`/asset** (`0.715s` steady-state) — **`8.15×` faster** than the `5.86s` generative JSON baseline — with mean candidate vocab mass $M = P(A) + P(B) = 0.9999$.
*   **Standard Eval (`n = 20`: 5 `real_inputs_val` + 5 clean + 10 `eval` fails):** `70.0%` overall (`14/20`), `100%` clean (`5/5`, `0%` hallucination), `73.3%` on `eval` (`11/15`), and `3/5` `real_inputs_val` catches (`real_01`, `real_02`, `real_06`).
*   **`PixelJev` Sec. 3.4 Diagnostics:**
    *   **D1 Candidate-Order Reversal (`A/B -> B/A`, 10 cases):** `97.5%` question invariance (`2.5%` flip rate).
    *   **D2 Prompt Paraphrase (Q1/Q4, 10 cases):** **`100%` (`10/10`)** on Q1 `prompt_match` vs. **`0%` (`0/10`)** on Q4 `surface_quality`.
    *   **D3 Image-Substitution Control (5 clean cases):** **`100%` (`5/5`)** flipped Q1 to Mismatch (`p_A <= 0.058`), proving pixel reliance.
*   **Takeaway:** Confirms `PixelJev` Tier-2 excels at `prompt_match` (`0.72s`, `100%` paraphrase & pixel-reliance pass) while Tier-1 vision heads (`SigLIP2-Large-512` / `Gemma-4-Vision`) excel at geometry and surface defects, with Tier-1 Ledoit-Wolf Mahalanobis + Conformal bands supplying the reject option absent from renormalized candidate logits.

#### Iteration 4 — Local `LiquidAI/d1-omni-600M` Single-Pass Multimodal LoRA + Real Img23D Dataset (`v1` & `v2`)
*   **Architecture:** `LiquidAI/d1-omni-600M` (`587M` total: `381M` LFM2.5 bidirectional trunk + `94M` SigLIP2 NaFlex vision tower + `112M` audio offloaded to CPU during training). Trained locally on RTX 4050 (`2,254 MB` peak VRAM) via PEFT LoRA (`r=8`) on `encoder` + `vision.projector` + `DecisionHead`, merged in-place for native `model.system_one()` (`0` output tokens, **`0.32s`**, **`1.37 GB` VRAM**).
*   **v1 (Synthetic `dataset_v5` only):** Jumped from `55.0%` zero-shot → **`75.0%`** blind eval acc (`n=80`), `93.75%` completeness, `92.5%` orientation, `90.0%` prompt_match.
*   **v2 (`dataset_v5` + `62` real TripoSR/Hunyuan3D-2mini renders visually graded with soft 4-Q targets):** Reached **`76.25%`** blind eval acc (`+21.25%` vs zero-shot, `+8.75%` vs Gemma 4 E2B Run 5), **`95.0%`** eval orientation / **`100.0%`** real orientation, **`2/3` `uv_border_flash`** (first neural backbone to catch it), and nailed `real_06_bench02_triposr_sideways` (`orientation=0.835`, `surface=0.944`).
*   **Harness Integration:** Wired into `[models.somi_d1_omni]` (`vlm_backend = "d1_omni"`) paired with deterministic `10 ms` pixel checks (`src/harness/llm/pixel_audit.py` for `missing_material`, `glare_blowout`, `uv_border_flash`).
*   **Public Hugging Face Repo:** [`nikeshthapa255/somi-adversarial-review-decision`](https://huggingface.co/nikeshthapa255/somi-adversarial-review-decision)

--------------------------------------------------------------------------------

### Additional Resources

*   [Public Decision Model Repo (`somi-adversarial-review-decision`)](https://huggingface.co/nikeshthapa255/somi-adversarial-review-decision)
*   [Somi Adversarial Review Design](./somi_adversarial_review.md)
*   [Gradient-Free Weight Editing Design](./gradient_free_weight_editing.md)
*   [Local 3D Production Harness Design](./local_3d_production_harness.md)
*   Jev-style Selective Abstention (`arXiv:2609.24965`)
*   *PixelJev: From Text Decisions to Pixels* (`arXiv:2609.29283v1`, Microsoft Research Asia, Sep 2026)
*   Asymmetric Loss (`Ridnik et al., ICCV 2021`) & Gated Attention-MIL (`Ilse et al., ICML 2018`)
