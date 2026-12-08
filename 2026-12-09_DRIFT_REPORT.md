# Repository Drift Report (`2026-12-09`)

## README.md

- Missing documentation of `src/harness/studio.py` turnkey Colab/Jupyter facade (`setup_studio`, `prepare_input`, `run_studio`, `download_results`, `dry_run_preflight`), 6 Colab 3D generators (`Hunyuan3D-2.1 Full PBR`, `Hunyuan3D-2.0 Ultra Octree 512`, `Hunyuan3D-2.0 Full`, `Microsoft TRELLIS`, `Hunyuan3D-2mini`, `TripoSR`), `PAINT_RESOLUTION` (`768`/`512`) + `spandrel` RealESRGAN, `INPUT_IMAGE_SIZE` selector, vision auto-prompting (`AUTO_PROMPT_FROM_IMAGE`), and optional Cell 4 download.
- Architecture diagram Stage 5 lists only GGUF VLM critique (`gemma-4-E2B-it` / `Qwen2.5-VL-3B`), omitting the Jev 4-persona `LiquidAI/d1-omni-600M` v2 auditor (`[models.somi_d1_omni]`), per-tile deterministic pixel audit (`pixel_audit.py`), reference faithfulness gate (`ref_faithfulness.py` reusing `d1-omni`'s built-in 94M vision tower), strict `abstain -> passed=False` gate, and 3-loop deterministic Defect-to-Tool Router (`repaint_hunyuan_isolated`, `reorient_canonical`, `delight_and_dilate_uv`, `cleanup_mesh`).
- Architecture & Global Invariants omit the two-subprocess isolated `hunyuan2mini_paint` split (`hunyuan2mini` -> `--paint-only --base-mesh`) that eliminates `[WinError 1455]` pagefile commit exhaustion on 6 GB Windows hosts.

## src/README.md

- Overview and Subdirectories summary omit `studio.py`, `llm/pixel_audit.py`, and `llm/ref_faithfulness.py`.

## src/harness/README.md

- Missing `[studio.py]` completely (`PRESETS`, `StudioContext`, `StudioInput`, `StudioResult`, `setup_studio`, `prepare_input`, `run_studio`, `download_results`, `dry_run_preflight`, `_auto_caption_image`, `_has_module`, `_patched_hunyuan_paint_loaders`, `_remap_triposr_vit_state_dict`, `_remap_dinov2_state_dict`, Colab generators for `Hunyuan3D-2.1 Full PBR`, `Hunyuan3D-2.0`, `TRELLIS`, and `TripoSR`).
- `[artifacts.py]` omits `RunManifest.best_visual_blend_path`, `RunManifest.best_visual_score`, `RunManifest.failed_gates`, and `RunStore.record_visual_checkpoint(...)`.
- `[config.py]` omits `d1_omni_python`, `d1_omni_weights_dir`, and the `[models.somi_d1_omni]` tier (`vlm_backend = "d1_omni"`, zero GGUF VLM fallback).
- `[pipeline.py]` omits Stage-3 `unwrap_pack_uvs` (`shape_method="CONVEX"`, `timeout_s=300.0`) and Stage-5 deterministic Defect-to-Tool Router (`repaint_hunyuan_isolated`, `reorient_canonical`, `delight_and_dilate_uv`, `cleanup_mesh`).

## src/harness/llm/README.md

- Missing `[pixel_audit.py]` (`run_deterministic_pixel_audit`, `run_deterministic_pixel_audit_views`, `merge_pixel_defects`, detecting `missing_material`, `glare_blowout`, `uv_border_flash`, `unpainted_monochrome_clay`).
- Missing `[ref_faithfulness.py]` (`RefFaithfulnessReport`, `evaluate_reference_faithfulness`, `compute_silhouette_metrics`, `compute_lab_color_metrics`, reusing `LiquidAI/d1-omni-600M`'s built-in 94M vision tower via `scripts/siglip2_decision/siglip2_ref_score_cli.py`, checking best-aligned `FRONT`/`HERO_3Q` silhouette with `mask_iou_threshold=0.55` and `sim_back > max(sim_front, sim_hero) + 0.005`).
- `[vlm.py:VlmReviewer]` omits `critique_renders_d1_omni(...)`, strict `abstain -> passed=False` gate, blended persona scoring, and blank-prompt Img23D guard.

## src/harness/img23d/README.md

- `[runner.py:Img23dResult]` omits `clean_ref_path`, `paint_failed`, and `paint_error` fields.
- `[runner.py:Img23dRunner]` omits `paint_mesh(...)` and the sequential two-subprocess split for `hunyuan2mini_paint` (`hunyuan2mini` followed by `--paint-only --base-mesh`).

## python/img23d_worker/README.md

- `[worker.py:parse_args]` omits `--paint-only` and `--base-mesh` CLI arguments used for isolated 2-step texture painting.
- `[worker.py:apply_cutout_hygiene]` omits the `768 px` input cap and automatic bottom floor-reflection trimming (`_trim_bottom_reflection`).
- `[worker.py:_run_hunyuan_paint]` omits `_PassthroughDelight` (skipping redundant delight UNet when `gpu_delight=False`) and `IMG23D_RESULT` fields `clean_ref_path`, `paint_failed`, and `paint_error`.

## docs/designs/siglip2_decision_auditor.md

- Architectural divergence (superseded by implemented production architecture): The design specifies a standalone `google/siglip2-large-patch16-512` backbone with `GatedAttentionMIL + CosineClassifier` heads and Tier-2 `llama-server.exe` escalation, whereas the implemented production Stage-5 auditor (`scripts/siglip2_decision/d1_omni_infer_cli.py` + `siglip2_ref_score_cli.py` + `src/harness/llm/vlm.py`) uses fine-tuned `LiquidAI/d1-omni-600M` v2 (`nikeshthapa255/somi-adversarial-review-decision`) for single-pass Jev 4-persona review and reuses `d1-omni`'s built-in 94M SigLIP2 vision tower for reference faithfulness (dropping the separate `siglip2-large-patch16-512` download and GGUF VLM fallback in `[models.somi_d1_omni]`).

## docs/designs/somi_adversarial_review.md

- Architectural divergence: Describes `somi-adversarial-review` solely as a `google/gemma-4-E2B-it` GGUF VLM + `harness bench-vlm` CLI command (`bench-vlm` does not exist in `src/harness/cli.py`); production Stage-5 adversarial review has since moved to `LiquidAI/d1-omni-600M` v2 (`nikeshthapa255/somi-adversarial-review-decision`) alongside deterministic pixel audit and reference faithfulness gating.

## docs/designs/SITEMAP.md

- Historical design sitemap does not list the newer `studio.py` turnkey Colab/Local studio or `d1-omni-600M` v2 production migration notes.

## python/README.md

No drift detected.

## python/blender_bridge/README.md

No drift detected.

## src/harness/blender/README.md

No drift detected.
