# Harness LLM & VLM Client (`src/harness/llm`)

## Overview
Supervises local LLM and VLM inference for asset planning, procedural `bpy` modeling, geometry/visual repair, and multi-view visual QA. Combines an async OpenAI-compatible client (`LocalLlmClient`) with a Pillow contact-sheet builder and multimodal reviewer (`VlmReviewer`).

## Interface
- `[client.py:LlmError]`, `[client.py:LlmStartupError]`, `[client.py:LlmResponseError]`: Exception hierarchy for server startup, HTTP transport, truncation, and JSON schema validation errors (re-exported in `__init__.py`).
- `[client.py:build_llama_server_command]`: Builds the `llama-server.exe` CLI invocation with 6 GB VRAM KV-cache quantization and layer offload flags.
- `[client.py:make_multimodal_message]`: Builds an OpenAI-compatible chat message combining text with `image_url` entries.
- `[client.py:LocalLlmClient]`: Async context-managed client supervising `llama-server` or communicating with an `ollama` endpoint (`start_profile`, `start_model`, `stop_model`, `chat_json`, attributes/properties `backend`, `base_url`, `port`, `is_running`, `stderr_tail`, `last_call_meta`).
- `[vlm.py:MAX_CONTACT_SHEET_WIDTH]`, `[vlm.py:MAX_CONTACT_SHEET_HEIGHT]`: Contact-sheet upper pixel dimensions (`1344` x `896`).
- `[vlm.py:stitch_contact_sheet]`: Composes rendered view PNGs into a labeled contact sheet PNG.
- `[vlm.py:encode_image_data_url]`: Resizes an image to `max_dim` (default `1280`) and encodes it as a `data:image/png;base64,...` URL.
- `[vlm.py:VlmReviewer]`: Multimodal visual QA reviewer exposing `critique_renders(...)` (GGUF VLM) and `critique_renders_d1_omni(...)` (Jev 4-persona `LiquidAI/d1-omni-600M` v2 review + per-tile pixel audit + reference faithfulness + strict `abstain -> passed=False` gate + blank-prompt Img23D guard).
- `[pixel_audit.py:run_deterministic_pixel_audit]`, `[pixel_audit.py:run_deterministic_pixel_audit_views]`, `[pixel_audit.py:merge_pixel_defects]`: Pure-CPU deterministic pixel checks (`missing_material`, `glare_blowout`, `uv_border_flash`, `unpainted_monochrome_clay`) across raw view tiles or stitched sheets.
- `[ref_faithfulness.py:RefFaithfulnessReport]`, `[ref_faithfulness.py:evaluate_reference_faithfulness]`, `[ref_faithfulness.py:compute_silhouette_metrics]`, `[ref_faithfulness.py:compute_lab_color_metrics]`: Reference faithfulness gate combining best-aligned `FRONT`/`HERO_3Q` silhouette Mask IoU (`>= 0.55`), 3-band CIELAB Color EMD, and cosine similarity via `d1-omni`'s built-in 94M vision tower (`sim_back > max(sim_front, sim_hero) + 0.005` reversed-orientation check).

## Invariants
- `[client.py:build_llama_server_command]`: Always passes `-fa on`, `-ctk q8_0`, `-ctv q8_0`, and `--parallel 1`, defaulting to `ctx_size=8192` and `ngl=26` to fit within 6 GB VRAM.
- `[client.py:LocalLlmClient.start_profile]`: Stops any active model/server before switching backend (`llama_server` vs `ollama`) across `low`/`high` `ModelProfile` tiers; for `role == "vlm"`, loads `profile.vlm_model or profile.model` and passes `mmproj_path=Path(profile.vlm_mmproj)` when non-empty; for `ollama`, falls back to `http://127.0.0.1:11434` if `config.ollama_url` is unset (note that constructing `LocalLlmClient(..., backend="ollama")` directly raises `ValueError` in `__init__` if `config.ollama_url` is unset).
- `[client.py:LocalLlmClient.start_model]`: Calls `stop_model()` before starting a new model; for `llama_server`, binds to `127.0.0.1` on an ephemeral port (`_find_free_port`), assigns the subprocess PID to a `Win32JobObject`, and polls `/health` until HTTP 200 or `startup_timeout_s` expires.
- `[client.py:LocalLlmClient.chat_json]`: Flattens `response_model` with `flatten_json_schema`, enforces `response_format={"type": "json_schema", "json_schema": {"strict": True, ...}}`, retries on `finish_reason == "length"` or Pydantic `ValidationError` up to `retries` times (`2` default), and always records `last_call_meta` (`elapsed_s`, `prompt_tokens`, `completion_tokens`, `model`, `backend`, `retries_used`) in `finally`.
- `[client.py:LocalLlmClient.stop_model]`: Evicts active Ollama models by posting `{"model": model_name, "keep_alive": 0}` to `/api/generate` before closing the HTTP client; terminates/kills any running `llama-server` process and closes its `Win32JobObject`.
- `[vlm.py:stitch_contact_sheet]`: Orders views by `_CANONICAL_VIEW_ORDER` and caps tile size so the output contact sheet never exceeds `1344x896`.

## Side Effects
- `[client.py:LocalLlmClient.start_model]` / `[client.py:LocalLlmClient.stop_model]`: Spawns and terminates local `llama-server.exe` subprocesses, drains stdout/stderr pipes into 200-line bounded deques, and opens HTTP connections to `127.0.0.1:<port>` or `config.ollama_url`.
- `[vlm.py:stitch_contact_sheet]`: Reads rendered view PNGs from disk and writes the stitched PNG to `out_path` (creating parent directories).

## Verification
- Run: `F:\Ai model harness\.venv\Scripts\python.exe -m pytest tests/ -v`
