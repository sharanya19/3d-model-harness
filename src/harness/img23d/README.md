# Harness Image-to-3D Runner (`src/harness/img23d`)

## Overview
Async subprocess adapter that invokes the standalone Image-to-3D worker (`python/img23d_worker/worker.py`) inside a `Win32JobObject` and parses its structured stdout result.

## Interface
- `[runner.py:Img23dBackend]`: Literal type for supported backends (`"triposr"`, `"hunyuan2mini"`, `"hunyuan2mini_paint"`), re-exported in `__init__.py`.
- `[runner.py:Img23dError]`: Exception raised on worker non-zero exit, timeout, or missing/invalid `IMG23D_RESULT` output.
- `[runner.py:Img23dResult]`: Pydantic model holding `schema_version` (`"1.0"`), `mesh_path`, `texture_paths`, `cutout_path`, `backend`, `elapsed_s`, `peak_vram_mb`, and `warnings`.
- `[runner.py:parse_img23d_result]`: Scans worker stdout in reverse for the final `IMG23D_RESULT {...}` JSON line and validates it as `Img23dResult`.
- `[runner.py:Img23dRunner]`: Subprocess runner exposing `build_command(...)` (with `bare_first: bool = True`, `stylize_input: str = "none"`), `build_env()`, `async generate(..., bare_first=True, stylize_input="none")`, and `async generate_from_request(request: Img23dRequest, timeout_s=600.0)`.

## Invariants
- `[runner.py:Img23dRunner.build_command]`: Rejects backends outside `_VALID_BACKENDS` (`triposr`, `hunyuan2mini`, `hunyuan2mini_paint`), octree resolutions outside `_VALID_OCTREE_RES` (`256`, `384`), and stylize modes outside `_VALID_STYLIZE_MODES` (`none`, `clean_studio`), forwarding `--bare-first` or `--no-bare-first` (default `True`) and `--stylize-input`.
- `[runner.py:Img23dRunner.generate_from_request]`: Adapts a versioned `Img23dRequest` contract directly to `generate(...)`.
- `[runner.py:Img23dRunner.build_env]`: Directs `HF_HOME`, `HF_MODULES_CACHE`, `HY3DGEN_MODELS`, `TORCH_HOME`, `U2NET_HOME`, `PIP_CACHE_DIR`, and `UV_CACHE_DIR` under `<img23d_repo_root>/.cache`, pins `TMP`/`TEMP` to `F:\tmp` on Windows (or `<img23d_repo_root>/.tmp`), and sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- `[runner.py:Img23dRunner.generate]`: Assigns the spawned worker PID to a `Win32JobObject` (ignoring Windows `winerror == 87` if a short-lived process already exited), kills the process on timeout or cancellation, and closes the job handle in `finally`.

## Side Effects
- `[runner.py:Img23dRunner.generate]`: Creates `out_dir` and `F:\tmp` (or `.tmp`), spawns `config.img23d_python` running `worker.py` with `cwd=config.img23d_repo_root` (when present), allocates GPU VRAM inside the child process, and collects output mesh/texture file paths.

## Verification
- Run: `F:\Ai model harness\.venv\Scripts\python.exe -m pytest tests/ -v`
