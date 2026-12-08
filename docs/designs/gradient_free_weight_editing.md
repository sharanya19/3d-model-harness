# Gradient-Free Weight Editing for `somi-adversarial-review`

*   **Author:** sharanya
*   **Status:** Proposed
*   **Date:** 2026-12-07

--------------------------------------------------------------------------------

## Overview

This design specifies a zero-gradient weight-editing and LoRA-blending pipeline for `somi-adversarial-review`, the fine-tuned `google/gemma-4-E2B-it` Stage-5 Visual Auditor in the Local 3D Asset Production Harness (`sharanya19/3d-model-harness`).

Adapting the trial-and-error weight-editing framework from *Language Models Can Rewrite Their Own Weights* (`arXiv:2611.21885`, Fan et al., Nov 2026) to a 2.3B active-parameter vision-language model, an external Python meta-optimizer inspects decoder hidden states on a leak-free calibration split, extracts an orthogonalized defect-recovery direction, applies bounded rank-1 patches to late-layer `mlp.down_proj` weights, and enforces paired rollback gates before exporting `Q4_K_M` GGUF artifacts for the local 6 GB RTX 4050 GPU.

## The Problem

Runs 4 and 5 of `somi-adversarial-review` proved that supervised Vision + Language LoRA fine-tuning eliminates stock Gemma 4's clean-mesh hallucinations (`100.0% -> 0.0%` in Run 4, `5.0%` in Run 5) and improves real local harness accuracy (`20.0% -> 60.0%`, catching `bench_02_img23d_bare_prop` and `real_04`). However, three concrete bottlenecks block further recall gains:

1.  **Over-conservative decoder decision boundary:** On the held-out Run 5 eval set (`n = 80`), defect-view recall sits at `32.5%` (`avg_pred_defects = 0.45`). Five geometric/texture defect classes still score `0%` pass/fail recall (`wrong_orientation` `0/4`, `limb_stump_truncate` `0/3`, `part_truncate` `0/4`, `scale_squash` `0/3`, `uv_border_flash` `0/3`), because the decoder defaults to its clean-pass template (`defects = []`, `score ~ 91â€“100`) whenever visual confidence is moderate.
2.  **Prompt engineering cannot shift the fine-tuned boundary:** A controlled local A/B test on `somi-adversarial-review-Q4_K_M.gguf` (`13` samples Ã— `3` prompts) showed that rewriting `_SYSTEM_PROMPT` with explicit orientation, truncation, and Img23D checklists failed to improve subtle-defect recall (`0/6` to `2/6`) while re-introducing clean-mesh hallucinations (`1/6` false fail).
3.  **Low-LR SFT is slow and blunt for boundary calibration:** Each Colab T4 SFT pass takes ~40 minutes (`2413s` in Run 5) and only moved held-out recall by `+3.7%` (`28.8% -> 32.5%`), because 8â€“14 samples per new defect class are outweighed by 158 clean-pass targets during standard cross-entropy updates.

## Goals

*   **Lift defect recall without breaking clean restraint:** Improve blind held-out `eval.jsonl` (`n = 80`) metrics from Run 5's baseline (`passed_acc = 67.5%`, `defect_view_recall = 32.5%`, `hallucination = 5.0%`) toward `passed_acc >= 80%`, `defect_view_recall >= 55%` (stretch `70%+`), `defect_view_precision >= 75%`, while holding `json_valid_pct == 100.0%` and `hallucination_rate_pct <= 5.0%`.
*   **Catch all real local harness failures:** Reach `4/5` or `5/5` pass/fail accuracy on `real_inputs_val.jsonl` (`n = 5`, including `bench_02_img23d_bare_prop`, `real_02`, and `real_05`).
*   **Fast, reversible iteration on Colab T4:** Complete a full hidden-state probe + candidate `(top_k, alpha)` sweep in `<= 10 minutes` using forward-pass-only `torch.inference_mode()` (`~5.5 GB` VRAM, zero backward pass or optimizer states) with automatic weight rollback on any gate regression.
*   **Zero local runtime overhead:** Fold accepted rank-1 patches cleanly into 16-bit merged weights (or rank-expanded LoRA) before `convert_hf_to_gguf.py` + `llama-quantize.exe`, preserving `min_free_vram_mb = 2800` and `~6s` latency on the local RTX 4050.

## Non-Goals

*   **No model self-rewriting by Gemma 4 E2B:** `arXiv:2611.21885` demonstrated that self-editing fails below ~27B parameters. Gemma 4 E2B will not generate or execute its own weight-editing code.
*   **No editing of vision-tower weights without backprop:** Gradient-free rank-1 patching targets decoder decision layers (`layers[18..34]`) only. If probing shows the vision encoder does not linearly separate a defect class (e.g., `uv_border_flash` at 560 soft tokens), that defect remains a data/resolution/SFT problem rather than a decoder-patching target.
*   **No fitting on `eval.jsonl`:** Calibration vectors, clean-subspace projections, and `(top_k, alpha)` hyperparameters must never read `eval.jsonl`.
*   **No changes to Stage 1/2/4 coding or Blender repair logic:** Edits apply strictly to the Stage-5 `somi-adversarial-review` visual auditor.

## Open Questions

All initial open questions were resolved via the Hydrogen Council review (inspecting `F:\tmp\somi_merged\config.json` and `llama-quantize.exe` tensor quantization maps) and author decision:

*   **Resolved â€” Q1 (Linear Separability Ceiling):** Probe `layers[18..34]` at `<|turn>model\n` (`d_model = 1536`), tracking `full_attention` layers `{19, 24, 29, 34}` separately from `sliding_window = 512` layers (`560` vision tokens exceed the `512` SWA window). Check cosine alignment $\cos(\mu(C_{\text{caught}}) - \mu(C_{\text{clean}}),\, \mu(C_{\text{missed}}) - \mu(C_{\text{clean}}))$ by defect cluster (macro-geometry vs. texture/prompt) and use per-cluster $\mu(C_{\text{fail\_cluster}}) - \mu(C_{\text{clean}})$ if clusters diverge. Require global `ROC-AUC >= 0.65` AND geometric-miss `ROC-AUC >= 0.70`; any defect class scoring `< 0.65` across all layers (e.g., `uv_border_flash` under 3Ã—3 spatial pooling to 280 tokens/image) escalates to `1120` vision tokens / 2Ã—2 contact sheets / DPO instead of decoder patching.
*   **Resolved â€” Q2 (Target Module Selection):** Patch **`mlp.down_proj` only** (`[1536, 12288]` under `use_double_wide_mlp = true`), not `self_attn.o_proj` (which is `q4_K` everywhere and coupled to `num_kv_shared_layers = 20`). Compensate for Gemma 4's `post_ffw_norm` (`{1536}` RMSNorm before residual addition) by pre-dividing `v_l_perp` by `post_ffw_norm.weight` (`normalize(v_l_perp / post_ffw_norm.weight)`) or hooking pre-norm `ffn_down` output. Prefer `q6_K` `ffn_down` layers (`{18, 21, 24, 27, 30, 31, 32, 33, 34}`, which includes `full_attention` `24, 34`); if `full_attention` `19` or `29` (`q4_K`) rank in top-$K$, pin only those 1â€“2 tensors to `q6_K` via `llama-quantize --tensor-type` (`+4.65 MiB/layer`).
*   **Resolved â€” Q3 (Quantization Survival & Scaling):** Parameterize step size as a **Frobenius fraction** $\Delta W_l = \rho \|W_l\|_F (v_l^\perp u_l^\top)$ with $\rho \in \{0.0025, 0.005, 0.01, 0.02\}$ (fixing unscaled `alpha` rounding to zero and dropping redundant `0.04`). Export merged **`Q4_K_M`** (`3.19 GiB` + `940 MB` `mmproj`, fitting `min_free_vram_mb = 2800` on RTX 4050) as primary; keep f16 GGUF `--lora` (`< 1 MB`) only as a zero-quantization-loss parity fallback if `Q4_K_M` regresses on `real_inputs_val`.
*   **Resolved â€” Q4 (Base Checkpoint Policy â€” Author Decision):** Wait for Run 5 export to finish and work **strictly on top of Run 5** (`somi-adversarial-review-run5-lora` / Run 5 merged weights). Drop Run 4 + Run 5 TIES LoRA blending.

## Critical User Journeys (CUJs)

### CUJ 1: Leak-Free Probing & Orthogonalized Rank-1 Weight Patching on Colab T4

*   **Given**: `visual_audit_run5.zip` and the finalized Run 5 checkpoint (`outputs/somi-adversarial-review-merged` / `somi-adversarial-review-run5-lora`) on Google Drive, plus a T4 GPU runtime in Colab (`gradient_free_edit_somi.ipynb`).
*   **When**: The user runs the notebook to carve an `80`-sample calibration split (`calib_fit = 40`, `calib_val = 40`, disjoint `mesh_uid`s from `train.jsonl`), runs forward-pass hidden-state capture across decoder layers `18..34` (tracking `full_attention` `{19, 24, 29, 34}` separately), computes clean-subspace-orthogonalized and `post_ffw_norm`-compensated contrast vectors $v_l^\perp$, and sweeps candidate `(top_k, rho)` rank-1 patches against the paired rollback gate.
*   **Then**: The notebook prints global and per-cluster layer-wise ROC-AUC tables, aborts early if separability fails (`< 0.65` global or `< 0.70` geometric-miss), commits only patches passing all guardrails (`json_valid == 100%`, `hallucination <= 5%`, `score_mae` regression `<= 1.0`, `recall` gain `>= +5%`), rolls back any violating trial automatically, and saves the winning patched checkpoint and edit audit log (`gf_edit_results.json`) to Drive.

### CUJ 2: Blind Eval, `Q4_K_M` Quantization & Local RTX 4050 Verification

*   **Given**: A candidate patched Run 5 model that cleared the calibration rollback gate.
*   **When**: The pipeline evaluates it once on blind `eval.jsonl` (`n = 80`) and `real_inputs_val.jsonl` (`n = 5`), exports `somi-adversarial-review-Q4_K_M.gguf` (pinning any selected `q4_K` `full_attention` `ffn_down` layer to `q6_K` via `--tensor-type`) + `mmproj-somi-adversarial-review-f16.gguf`, downloads both to `F:\models\gguf\`, and runs `uv run harness bench --model-tier somi_audit --split eval`.
*   **Then**: The blind eval report confirms improved recall with `<= 5%` hallucinations, `Q4_K_M` preserves the gain locally within `min_free_vram_mb = 2800` (falling back to f16 GGUF `--lora` only if `Q4_K_M` regresses on `real_inputs_val`), and `bench_02_img23d_bare_prop` is rejected (`vlm_passed = False`) by Stage-5 visual gating.

## Technical Plan (Architecture)

The pipeline decouples **visual feature learning** (already performed via SFT in Runs 4â€“5) from **decision-boundary calibration** (gradient-free rank-1 editing on late decoder layers). All weight edits run in memory against a snapshotted copy of the merged 16-bit (or LoRA-folded) weights and are gated by deterministic JSON validity and clean-restraint checks.

```text
+-----------------------------------------------------------------------------+
| 1. LEAK-FREE CALIBRATION SPLIT (from train.jsonl only; eval.jsonl untouched)|
|                                                                             |
|  calib_fit (40 rows: 20 clean, 20 fail)  |  calib_val (40 rows + real_val)  |
+-------------------------------------+---------------------------------------+
                                      | Forward pass (torch.inference_mode)
                                      v
+-----------------------------------------------------------------------------+
| 2. HIDDEN-STATE PROBING (Gemma 4 Decoder Layers 18..34; full_attn 19,24,29,34)|
|                                                                             |
|  Hook at final prompt token (<|turn>model\n):                               |
|   - Residual h_l -> Bucket C_clean | C_caught | C_missed (per-cluster check)|
|   - Input x_l to mlp.down_proj -> Mean trigger u_l = norm(mean(x_l|missed)) |
|  Compute cluster-checked contrast v_l vs C_clean; orthogonalize vs top-3 PCs|
|  Compensate post_ffw_norm: v_l_eff = norm(v_l_perp / post_ffw_norm.weight)  |
|  Rank layers by global (>=0.65) + geometric-miss (>=0.70) ROC-AUC           |
+-------------------------------------+---------------------------------------+
                                      | Abort early if below ROC-AUC gates
                                      v
+-----------------------------------------------------------------------------+
| 3. BOUNDED RANK-1 PATCH & PAIRED ROLLBACK LOOP (q6_K ffn_down, <=3 rounds)  |
|                                                                             |
|  Snapshot W_l -> Apply dW_l = rho * ||W_l||_F * (v_l_eff @ u_l^T)           |
|  Sweep top_k in {2, 3, 4} x rho in {0.0025, 0.005, 0.01, 0.02}              |
|  Gate on calib_val (n=40): JSON=100%, Halluc<=5% (<=1/20), MAE<=+1, Rec+5%  |
|   -> FAIL: restore snapshot  |  PASS: commit & re-mine residual C_missed    |
+-------------------------------------+---------------------------------------+
                                      | Winner only
                                      v
+-----------------------------------------------------------------------------+
| 4. BLIND EVAL, DUAL-GGUF EXPORT & LOCAL RTX 4050 GATE                       |
|                                                                             |
|  Blind eval.jsonl (n=80) + real_inputs_val.jsonl (n=5)                      |
|  convert_hf_to_gguf.py (f16 + mmproj) -> llama-quantize.exe Q4_K_M (+q6_K)  |
|  Local harness bench --model-tier somi_audit --split eval (<= 2800 MB free) |
+-----------------------------------------------------------------------------+
```

### 1. Leak-Free Calibration Partitioning (`calib_fit` & `calib_val`)

To prevent overfitting to the blind benchmark, `eval.jsonl` (`n = 80`) is never read during Phases 1â€“3. Instead, a deterministic sampler (`seed = 202607`) carves `80` rows from `train.jsonl` stratified by defect class with zero shared `mesh_uid`s:
*   `calib_fit` (`40` rows: `20` clean + `20` diverse fails spanning all missed classes) is used solely to extract hidden-state means and clean-subspace principal components.
*   `calib_val` (`40` rows: `20` clean + `20` fails from disjoint `mesh_uid`s not in `calib_fit`) plus `real_inputs_val.jsonl` (`n = 5`) serves as the paired rollback gate during the `(top_k, rho)` sweep (giving `<= 5%` hallucination a `1/20` tolerance instead of `0/10`, and `+5%` recall at least `2` additional catches).

Running `do_sample=False` inference on `calib_fit` partitions examples into:
*   $C_{\text{clean}}$: `gt_passed == True` and `pred_passed == True` and `defects == []`
*   $C_{\text{caught}}$: `gt_passed == False` and `pred_passed == False`
*   $C_{\text{missed}}$: `gt_passed == False` and `pred_passed == True` (false-pass targets)

### 2. Layer-Wise Activation Probing & Clean-Subspace Orthogonalization

1.  **Hook Point & SWA Awareness:** Register forward hooks on Gemma 4's decoder blocks `model.language_model.layers[18..34]` at the final prompt token (`<|turn>model\n`). Because Gemma 4 uses `sliding_window = 512` on 4/5 layers and `560` vision tokens exceed `512`, track the `full_attention` layers `{19, 24, 29, 34}` separately as primary global decision bottlenecks.
2.  **Captured Tensors:** For each layer $l$, record:
    *   Residual output hidden state $h_l \in \mathbb{R}^{1536}$,
    *   Input activation $x_l \in \mathbb{R}^{12288}$ entering `mlp.down_proj` (`use_double_wide_mlp = true`) at the same token position.
3.  **Cluster-Checked Contrast & Guardrail Projection:**
    *   Check cosine alignment $\cos(\mu_l(C_{\text{caught}}) - \mu_l(C_{\text{clean}}),\, \mu_l(C_{\text{missed}}) - \mu_l(C_{\text{clean}}))$ between high-contrast catches (`prompt_mismatch`, `missing_material`) and geometric misses (`wrong_orientation`, `limb_stump_truncate`, `part_truncate`, `scale_squash`). When clusters diverge, extract the contrast vector per defect cluster against $C_{\text{clean}}$ ($v_l = \text{normalize}(\mu_l(C_{\text{fail\_cluster}}) - \mu_l(C_{\text{clean}}))$) rather than pooling heterogeneous defects.
    *   Clean-subspace basis: Compute the top-$r$ ($r = 3$) right singular vectors $U_{\text{clean}, l} \in \mathbb{R}^{1536 \times r}$ of the centered $C_{\text{clean}}$ hidden states (plus the normalized clean mean).
    *   Orthogonalized direction: $v_l^\perp = \text{normalize}(v_l - U_{\text{clean}, l}(U_{\text{clean}, l}^\top v_l))$.
    *   **`post_ffw_norm` Compensation:** Because Gemma 4 applies `post_ffw_norm` (`{1536}` RMSNorm) directly after `ffn_down` before residual addition, compute $v_l^{\text{eff}} = \text{normalize}(v_l^\perp / w_{\text{post\_ffw\_norm}, l})$ (or hook pre-norm `ffn_down` output) so the injected direction is not rotated before entering the residual stream.
4.  **Early-Abort Diagnostic Gate:** Compute per-layer ROC-AUC of $s_l(i) = h_l(i) \cdot v_l^\perp$ separating $(C_{\text{caught}} \cup C_{\text{missed}})$ from $C_{\text{clean}}$ globally AND on the macro-geometric miss cluster specifically.
    *   Require global `ROC-AUC >= 0.65` AND geometric-miss `ROC-AUC >= 0.70`. Any class scoring `< 0.65` across all `18..34` layers (e.g., `uv_border_flash` under 3Ã—3 pooling) is flagged as a vision-resolution bottleneck (`1120` tokens / 2Ã—2 sheets / DPO), not a decoder patching target.

### 3. Bounded Rank-1 Weight Patching (`q6_K`-Aligned, 16-Bit Safe)

Phase 3 operates on Run 5's **merged 16-bit weights** on CPU/T4 before `Q4_K_M` quantization:

1.  **`q6_K` Layer Preference:** In `llama-quantize.exe` (`Q4_K_M`), `blk.{18, 21, 24, 27, 30, 31, 32, 33, 34}.ffn_down.weight` are quantized to **`q6_K`** (`~0.6â€“0.8%` Frobenius noise, `~0.02%` directional noise along a rank-1 subspace), whereas `blk.{19, 20, 22, 23, 25, 26, 28, 29}` are `q4_K` (~4Ã— noisier). Prefer top-$K$ layers from the `q6_K` set (which includes `full_attention` `24, 34`); if `full_attention` `19` or `29` rank in top-$K$, pin only those 1â€“2 tensors to `q6_K` via `llama-quantize --tensor-type` (`+4.65 MiB/layer`).
2.  For each selected layer $l$, compute the unit trigger vector $u_l = \text{normalize}(\mu^{\text{in}}_l(C_{\text{missed}}))$.
3.  Compute the **Frobenius-relative** rank-1 update to `layers[l].mlp.down_proj.weight` (shape `[1536, 12288]`):
    $$\Delta W_l = \rho \cdot \|W_l\|_F \cdot (v_l^{\text{eff}} u_l^\top), \quad \rho \in \{0.0025, 0.005, 0.01, 0.02\}$$
    This guarantees $\|\Delta W_l\|_F / \|W_l\|_F = \rho \le 0.02$ so edits neither round to zero in `bfloat16`/`q6_K` nor exceed the `2%` Frobenius safety cap.
4.  **In-Memory Snapshot & Rollback:** Before each trial edit, clone only the `K` touched `down_proj.weight` tensors (`<= 144 MB` in host RAM). Restoring on rollback takes `< 50 ms`.

### 4. Paired Sandbox Validation & Iterative Refinement

For each candidate `(top_k, rho)` in `{2, 3, 4} x {0.0025, 0.005, 0.01, 0.02}`:
1.  Evaluate on `calib_val` (`n = 40`) + `real_inputs_val` (`n = 5`).
2.  **Hard Reject (immediate rollback) if ANY condition triggers:**
    *   `json_valid_pct < 100.0`
    *   `calib_val_hallucination_rate_pct > 5.0` (`> 1 / 20` clean fails)
    *   `calib_val_score_mae > baseline_mae + 1.0`
3.  **Accept Condition:**
    *   `calib_val_recall_pct >= baseline_recall + 5.0` AND (`calib_val_passed_acc_pct >= baseline_acc + 3.0` OR `real_inputs_caught` strictly increases with zero clean regression).
4.  **Multi-Round Cap:** Up to `3` rounds maximum. After committing a passing patch, re-run Phase 1 bucketing on `calib_fit` to mine residual $C_{\text{missed}}$ and stop if no candidate improves the gate.
5.  **Quantization Parity Fallback:** Export merged **`Q4_K_M`** (`3.19 GiB` + `940 MB` `mmproj`) as primary; if `Q4_K_M` regresses on `real_inputs_val` compared to 16-bit, fall back to exporting the rank-1 delta as an `f16` GGUF `--lora` (`< 1 MB` VRAM) layered on top of Run 5's `Q4_K_M`.

## Alternatives Considered

### Alternative A: Model Self-Rewriting (Direct Reproduction of `arXiv:2611.21885`)

*   **Pros**: Autonomous agent loop where the model inspects its own activations and writes its own PyTorch patching scripts.
*   **Cons**: `arXiv:2611.21885` showed that models below ~27B parameters cannot reliably write valid weight edits and degrade their own output coherence. `gemma-4-E2B-it` (~2.3B active parameters) is far below that emergence threshold.
*   **Reason for Rejection**: Rejected by author: separating the rolesâ€”using an external Python meta-optimizer to compute bounded rank-1 edits on `somi-adversarial-review`â€”captures the gradient-free speed and surgical precision without relying on 2.3B self-editing capability.

### Alternative B: System Prompt Engineering Alone

*   **Pros**: Zero weight changes, instant iteration, no GGUF re-export required.
*   **Cons**: Empirically tested locally across `3` prompts Ã— `13` samples on `somi-adversarial-review-Q4_K_M.gguf`. Adding explicit orientation, truncation, and Img23D checklists missed `part_truncate` (`0/2`) and `bench_02` while re-introducing clean-mesh hallucinations (`1/6`).
*   **Reason for Rejection**: Rejected by author: prompt shift alone cannot overcome the SFT-learned clean-pass prior and degrades precision.

### Alternative C: Additional Low-LR SFT Epochs on `visual_audit_run5.zip`

*   **Pros**: Standard Unsloth pipeline already working in `somi-adversarial-review-tuining.ipynb`.
*   **Cons**: Takes ~40 minutes per T4 run; Run 5 SFT only moved held-out recall by `+3.7%` (`28.8% -> 32.5%`) and left 5 geometric defect classes at `0%` recall while increasing clean hallucinations from `0.0%` to `5.0%`.
*   **Reason for Rejection**: Rejected by author for boundary calibration: SFT remains the right tool for learning new visual features, but gradient-free activation-contrast patching is ~8Ã— faster and explicitly orthogonalized against clean-mesh activations.

### Alternative D: Offline DPO (`trl.DPOTrainer`) Without Activation Probing First

*   **Pros**: Directly optimizes pairwise preference (`chosen` critique vs. `rejected` false pass) across both vision and language LoRA layers.
*   **Cons**: Requires holding reference + policy forward/backward states on 14.5 GB T4 VRAM (tight for multimodal Gemma 4 E2B at 560 soft tokens), takes ~45â€“60 minutes per run, and does not diagnose whether missed defects are even linearly separable in the current representation.
*   **Reason for Rejection**: Deferred rather than permanently rejected: run the 10-minute gradient-free probe and rank-1 edit first; if Phase 2's ROC-AUC diagnostic shows `< 0.65` linear separability (proving a vision-encoder bottleneck), escalate to offline DPO + `1120` vision tokens (or 2Ã—2 4-view contact sheets).

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **VRAM & Thermal Compliance:** Colab T4 probing/patching stays within `<= 14.5 GB` VRAM (forward-pass only, `torch.inference_mode()`). Local RTX 4050 verification must remain within `min_free_vram_mb = 2800` and `GpuLeaseManager` thermal bounds (`82 C` max / `68 C` cooldown).
*   **Disk Placement:** All intermediate 16-bit safetensors, `f16.gguf` intermediates, and calibration artifacts stay on `F:\tmp\` (`>100 GB` free) or Google Driveâ€”never on `C:\`.
*   **Data Hygiene & Anti-Leakage:** `eval.jsonl` (`n = 80`) is strictly read-only during final blind verification and never participates in contrast-vector fitting or `(top_k, alpha)` selection.
*   **Security:** `HF_TOKEN` is read exclusively from Colab Secrets (`google.colab.userdata`) and never written into notebooks, logs, or repository files.
*   **Rollout & Rollback:** Patched GGUFs are written to a versioned output folder (`outputs/somi-adversarial-review-gf-edit/`) first and only overwrite `F:\models\gguf\somi-adversarial-review-Q4_K_M.gguf` or `nikeshthapa255/somi-adversarial-review` after clearing the blind eval and local `harness bench` gates. Rolling back is restoring the prior GGUF or switching `--model-tier low`.

--------------------------------------------------------------------------------

### Additional Resources

*   [Somi Adversarial Review Fine-Tuning Design](./somi_adversarial_review.md)
*   [Benchmark Upgrade Design](./benchmark_upgrade.md)
*   [Colab T4 Training Notebook (`somi-adversarial-review-tuining.ipynb`) â€” Google Drive](https://drive.google.com/file/d/1NDnUuiW3HGeM8UEmjPpPbgjsqLSE4rVr/view?usp=drivesdk)
*   [Public Hugging Face Model (`nikeshthapa255/somi-adversarial-review`)](https://huggingface.co/nikeshthapa255/somi-adversarial-review)
*   *Language Models Can Rewrite Their Own Weights* (`arXiv:2611.21885`, Fan et al., Nov 2026)

### Future Improvements

*   **Higher Per-Tile Visual Resolution (`1120` soft tokens or 2Ã—2 4-view sheets):** If Phase 2 probing shows low ROC-AUC on `uv_border_flash` or `scale_squash`, double per-tile pixel resolution so the vision encoder resolves fine geometry before applying decoder calibration.
*   **Stage-2 Multimodal DPO Fallback:** Pair `gf_edit_results.json`'s residual `C_missed` examples against clean anchors in an offline `trl.DPOTrainer` run if rank-1 decoder edits plateau below `60%` recall.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

### Target Files to Create/Modify

#### 1. `scripts/gradient_free_edit.py` (Create)

*   **Type / Scope**: Core Gradient-Free Probing, Patching & Rollback Module (runnable in Colab T4 or locally on CPU/GPU)
*   **Proposed Changes**:
    *   Implement `build_calibration_splits(train_jsonl: Path, seed: int = 202607) -> tuple[list[dict], list[dict]]` carving `40` `calib_fit` and `40` `calib_val` rows with zero `mesh_uid` overlap and 50/50 clean/fail stratification.
    *   Implement `capture_decision_activations(model, processor, samples: list[dict], layer_indices: range) -> ActivationBundle` registering forward hooks on `layers[l]` and `layers[l].mlp.down_proj` at the final prompt token (`<|turn>model\n`) under `torch.inference_mode()`.
    *   Implement `compute_orthogonal_contrast(bundle: ActivationBundle, clean_rank: int = 3) -> dict[int, LayerContrast]` checking cluster cosine alignment, computing cluster-checked $v_l$ vs $C_{\text{clean}}$, top-$r$ clean-subspace SVD basis $U_{\text{clean}, l}$, orthogonalized $v_l^\perp$, `post_ffw_norm`-compensated $v_l^{\text{eff}}$, mean missed trigger $u_l$, and global + geometric-miss ROC-AUC.
    *   Implement `apply_rank1_patch(model, contrasts: dict[int, LayerContrast], layer_ids: list[int], rho: float) -> dict[int, torch.Tensor]` applying $\Delta W_l = \rho \|W_l\|_F (v_l^{\text{eff}} u_l^\top)$ with `rho <= 0.02` and returning weight snapshots for instant rollback.
    *   Implement `restore_snapshot(model, snapshots: dict[int, torch.Tensor]) -> None` and `run_rollback_sweep(...) -> EditAuditReport` executing the paired `(top_k, rho)` grid search (`rho in {0.0025, 0.005, 0.01, 0.02}`) with hard rejection rules and up to `3` refinement rounds.
    *   Emit structured `gf_edit_results.json` capturing per-layer global + geometric-miss ROC-AUC, every trial's `calib_val` metrics, accepted/rolled-back decisions, and final blind `eval.jsonl` + `real_inputs_val.jsonl` scores.

#### 2. `notebooks/gradient_free_edit_somi.ipynb` (Create; mirrored to Google Drive)

*   **Type / Scope**: Standalone Colab T4 Notebook for Phases 1â€“4 (strictly on top of Run 5)
*   **Proposed Changes**:
    *   Mount Google Drive, unpack `visual_audit_run5.zip`, and load Run 5's finalized merged 16-bit checkpoint (`outputs/somi-adversarial-review-merged`).
    *   Run Phase 2 layer-wise ROC-AUC probe (`layers[18..34]`, tracking `full_attention` `{19, 24, 29, 34}` separately) with automatic early abort if global `ROC-AUC < 0.65` or geometric-miss `ROC-AUC < 0.70`.
    *   Run Phase 3â€“4 `(top_k, rho)` rollback sweep on `q6_K`-preferred `ffn_down` layers (`{18, 21, 24, 27, 30..34}`, pinning `19`/`29` to `q6_K` via `--tensor-type` if selected), evaluate the winning patched weights once on blind `eval.jsonl` (`n = 80`) and `real_inputs_val.jsonl` (`n = 5`), and save patched 16-bit weights + `Q4_K_M` GGUF + `mmproj` to Drive (`outputs/somi-adversarial-review-gf-edit/`) and Hugging Face (`nikeshthapa255/somi-adversarial-review`) only if the promotion gate clears.

#### 3. `tests/test_gradient_free_edit.py` (Create)

*   **Type / Scope**: Pure-Python Unit Tests (CPU-only, no GPU or model weights required)
*   **Proposed Changes**:
    *   Test `build_calibration_splits()` guarantees zero `mesh_uid` overlap between `calib_fit` and `calib_val` and exact 50/50 clean/fail stratification.
    *   Test `compute_orthogonal_contrast()` verifies $U_{\text{clean}, l}^\top v_l^\perp \approx 0$ (`abs(dot) < 1e-5`) and unit norm $\|v_l^\perp\|_2 = 1.0$ on synthetic activation tensors.
    *   Test `apply_rank1_patch()` enforces the `<= 0.02` Frobenius-norm cap and `restore_snapshot()` restores bit-identical weights after rollback.
    *   Test `run_rollback_sweep()` rejects any candidate violating `json_valid < 100%`, `hallucination > 5%`, or `mae_delta > 1.0`, and commits only candidates passing all gates.

#### 4. `docs/designs/SITEMAP.md` (Modify)

*   **Type / Scope**: Design Document Index
*   **Proposed Changes**:
    *   Register `gradient_free_weight_editing.md` with date, author, components (`harness-llm`, `colab-t4`, `gguf`, `scripts`), and concise summary.

### Verification Plan

*   **Unit Tests:** Run `uv run --extra dev python -m pytest tests/test_gradient_free_edit.py -v` and confirm `100%` pass on orthogonality, Frobenius cap, snapshot rollback, and leak-free split invariants.
*   **Full Suite Regression:** Run `uv run --extra dev python -m pytest -q` and confirm all existing harness tests (`138+`) continue to pass with `0` failures.
*   **Colab T4 Diagnostic & Blind Eval Gate:**
    *   Verify Phase 2 prints per-layer ROC-AUC across `layers[18..34]` and confirms `max(roc_auc) >= 0.65` before patching.
    *   Verify the winning edit clears blind `eval.jsonl` (`n = 80`) with `json_valid_pct == 100%`, `hallucination_rate_pct <= 5.0%`, and strict recall + accuracy gains over Run 5 (`32.5%` recall, `67.5%` passed accuracy).
*   **Local 6 GB RTX 4050 Quantization Parity & E2E Check:**
    *   Quantize patched 16-bit weights via `F:\tools\llama.cpp\llama-quantize.exe` to `Q4_K_M` and verify zero recall regression vs. 16-bit on `real_inputs_val.jsonl` (`n = 5`).
    *   Run `uv run harness bench --model-tier somi_audit --split eval` and confirm `bench_02_img23d_bare_prop` is rejected (`vlm_passed = False`) within `min_free_vram_mb = 2800` and `0` retries.

--------------------------------------------------------------------------------

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
