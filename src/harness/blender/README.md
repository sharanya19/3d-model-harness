# Harness Blender IPC & Supervisor (`src/harness/blender`)

## Overview
Implements the async client side of the headless Blender JSON-RPC 2.0 bridge: 4-byte length-prefixed framing (`protocol.py`) and subprocess lifecycle supervision with crash recovery and isolated GPU Cycles execution (`supervisor.py`).

## Interface
- `[protocol.py:MAX_FRAME_BYTES]`: Maximum IPC payload size (`67108864` bytes / 64 MiB), re-exported in `__init__.py`.
- `[protocol.py:BlenderRpcError]`: Exception carrying JSON-RPC `code`, `message`, and optional `data`.
- `[protocol.py:encode_frame]`, `[protocol.py:read_frame]`, `[protocol.py:write_frame]`: Encode, read, and flush length-prefixed UTF-8 JSON object frames.
- `[protocol.py:make_request]`: Constructs a JSON-RPC 2.0 request dict with an out-of-band auth `token`.
- `[supervisor.py:parse_bridge_ready_line]`: Extracts and validates the JSON payload (`port` in `1..65535`) from a `BRIDGE_READY {...}` stdout line.
- `[supervisor.py:BlenderSupervisor]`: Async context-managed process supervisor (`start`, `stop`, `call`, `save_checkpoint`, `load_checkpoint`, `run_isolated_cycles_op`, properties `port`, `is_running`).

## Invariants
- `[protocol.py:encode_frame]` / `[protocol.py:read_frame]`: Every IPC message uses a 4-byte little-endian unsigned integer (`<I`) length prefix; zero-length frames and frames larger than `MAX_FRAME_BYTES` raise `ValueError`.
- `[supervisor.py:BlenderSupervisor.start]`: Generates a per-process 32-byte hex secret (`secrets.token_hex(32)`) passed via `BLENDER_BRIDGE_TOKEN` and awaits `BRIDGE_READY` on stdout within `startup_timeout_s`.
- `[supervisor.py:BlenderSupervisor._build_command]`: Launches Blender with `-b --factory-startup --disable-autoexec --python <bridge.py> -- --host 127.0.0.1 --port 0 --workspace <workspace_dir>`.
- `[supervisor.py:BlenderSupervisor._build_env]`: Forces `CUDA_VISIBLE_DEVICES=""` when `cpu_only=True` (and clears an empty `CUDA_VISIBLE_DEVICES` when `cpu_only=False`), pins `BLENDER_USER_CONFIG` to `config.blender_cfg_dir`, `BLENDER_USER_SCRIPTS` to the bridge directory, and `TMP`/`TEMP` to `F:\tmp`.
- `[supervisor.py:BlenderSupervisor.call]`: Serializes requests with `self._call_lock`; on `_TRANSPORT_ERRORS`, restarts the Blender subprocess and reloads `last_checkpoint_path` (unless `method == "load_file"`) before re-raising.
- `[supervisor.py:BlenderSupervisor.run_isolated_cycles_op]`: Spawns a short-lived `BlenderSupervisor(..., cpu_only=False)` instance, loads `blend_path`, executes one Cycles RPC method, saves back to `blend_path`, and always calls `isolated.stop()` in `finally` to free all GPU VRAM.

## Side Effects
- `[supervisor.py:BlenderSupervisor.start]` / `[supervisor.py:BlenderSupervisor._teardown_process]`: Creates `config.blender_cfg_dir` and `F:\tmp`, spawns headless `blender.exe` bound to a `Win32JobObject`, drains stdout/stderr into a 200-line log tail, and opens a TCP socket to `127.0.0.1:<port>`.
- `[supervisor.py:BlenderSupervisor.save_checkpoint]`: Creates checkpoint parent directories and instructs Blender to save `.blend` files to disk.

## Verification
- Run: `F:\Ai model harness\.venv\Scripts\python.exe -m pytest tests/ -v`
