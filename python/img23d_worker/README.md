# Image-to-3D Worker (`python/img23d_worker`)

## Overview
Standalone one-shot Image-to-3D CLI worker executed under `F:\byte-dev-img2-3d\.venv\Scripts\python.exe`. Isolates CUDA context and model caches inside a single short-lived subprocess so process exit releases 100% of GPU VRAM.

## Interface
- `[worker.py:parse_args]`: Parses CLI arguments (`--image`, `--out-dir`, `--backend` (`triposr` | `hunyuan2mini` | `hunyuan2mini_paint`), `--remove-bg/--no-remove-bg`, `--delight/--no-delight`, `--bare-first/--no-bare-first`, `--stylize-input` (`none` | `clean_studio` | `pixar`), `--stylize-only`, `--stylize-model-dir`, `--octree-res` (`256` | `384`), `--seed`, `--repo-root`, `--profile`, `--steps`, `--guidance-scale`, `--max-faces`, `--texture-size`, `--reserve-vram`, `--hard-cap-vram`).
- `[worker.py:apply_cutout_hygiene]` / `[worker.py:composite_studio_rgb]` / `[worker.py:apply_clean_studio_stylization]`: Pure-CPU cutout hygiene and optional `clean_studio` leveling helpers executed prior to 3D generation.
- `[worker.py:configure_environment]`: Redirects HuggingFace, PyTorch, U2Net, pip, uv, and temp directories onto `<repo_root>/.cache` and `F:\tmp` (or `<repo_root>/.tmp`), sets `PYTORCH_CUDA_ALLOC_CONF`, and forces IPv4 DNS resolution for `urllib3`.
- `[worker.py:main]`: Orchestrates background removal, optional `pixar`/`clean_studio` stylization (emitting `STYLIZER_RESULT <json>` and exiting early when `--stylize-only` is set), optional de-lighting, mesh generation (and optional texture painting), and prints `IMG23D_RESULT <json>` (with `"schema_version": "1.0"`) to stdout.

## Invariants
- `[worker.py:configure_environment]`: Sets `HF_HOME`, `HF_MODULES_CACHE`, `HY3DGEN_MODELS`, `TORCH_HOME`, `U2NET_HOME`, `PIP_CACHE_DIR`, and `UV_CACHE_DIR` under `<repo_root>/.cache`, pins `TMP`/`TEMP` to `F:\tmp` on Windows, sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and overrides `urllib3.util.connection.allowed_gai_family` to `socket.AF_INET`.
- `[worker.py:_enforce_vram_ceiling]`: Requires CUDA (`RuntimeError` if unavailable) and caps process GPU allocation via `torch.cuda.set_per_process_memory_fraction` (`min(hard_cap_gb, max(1.0, total_gb - reserve_vram_gb)) / total_gb`, capped at `0.95`).
- `[worker.py:apply_cutout_hygiene]` / `[worker.py:composite_studio_rgb]` / `[worker.py:apply_clean_studio_stylization]`: After `bria-rmbg`/`rembg` cutout, retains only the largest connected foreground component (`scipy.ndimage.label` with pure-NumPy BFS fallback), applies 1-2 px alpha erosion + border color decontamination (`distance_transform_edt` / Pillow `BoxBlur` fallback), and centers/pads onto `#E5E7EB` `(229, 231, 235)` with 11% margin; when `--stylize-input clean_studio` is set (or `"pixar"` falls back without `--stylize-model-dir`), runs `apply_clean_studio_stylization` (`cv2.bilateralFilter` or Pillow `MedianFilter` + `UnsharpMask` fallback, plus foreground luminance leveling) at 0 VRAM while preserving `#E5E7EB` background; when `--stylize-only` is passed, saves `<stem>_pixar.png` and prints `STYLIZER_RESULT <json>` (`local_diffusers` if `--stylize-model-dir` succeeds under `_enforce_vram_ceiling`, else `clean_studio_fallback`).
- `[worker.py:_run_standalone_delight]` / `[worker.py:_run_hunyuan2mini]` / `[worker.py:_run_hunyuan_paint]`: Runs `Hunyuan3D-2GP` via `mmgp` `offload.profile` (`profile=4`, `budgets={"*": 2200}` when `profile not in (1, 3)`), sets `vae.use_slicing = True`, ignores `*.bin` weights via a `.safetensors` `torch.load` fallback, resets `torch.set_default_device(None)` around `mmgp.offload.profile` so a CUDA default device does not leak into `EulerAncestralDiscreteScheduler.__init__`, wraps `_run_hunyuan_paint` monkeypatches (`DiffusionPipeline.from_pretrained`, `torch.load`) in `try...finally:` restoration, and falls back to the untextured base mesh with a warning if `Hunyuan3D-Paint` fails.
- `[worker.py:_run_triposr]`: Installs a `mcubes`-backed `torchmcubes` CPU shim via `_install_torchmcubes_shim` when `torchmcubes` is missing and rotates the extracted mesh `-90` degrees around X to GLB Y-up.

## Side Effects
- `[worker.py:configure_environment]` / `[worker.py:main]`: Creates cache and temp directories, downloads/loads model weights into `<repo_root>/.cache`, allocates CUDA memory within the enforced ceiling, and writes `*_cutout.png`, `.glb` meshes, and optional `*_albedo_*.png` textures into `out_dir`.

## Verification
- Run: `F:\Ai model harness\.venv\Scripts\python.exe -m pytest tests/ -v`
