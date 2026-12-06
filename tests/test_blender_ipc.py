"""Unit tests for the Blender async IPC protocol and process supervisor."""

from __future__ import annotations

import asyncio
from contextlib import suppress
import os
from pathlib import Path
import struct
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

# Allow tests to run even before sibling `core-runtime` modules are written,
# while preferring the real implementations whenever present.
try:
    from harness.config import HarnessConfig  # type: ignore[import-not-found]
    from harness.gpu_lease import Win32JobObject  # type: ignore[import-not-found]
except ImportError:
    _config_mod = ModuleType("harness.config")

    class HarnessConfig:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            self.workspace_dir = Path(kwargs.get("workspace_dir", "."))
            self.blender_exe = Path(kwargs.get("blender_exe", "blender.exe"))
            self.blender_cfg_dir = Path(kwargs.get("blender_cfg_dir", ".blender_cfg"))

    _config_mod.HarnessConfig = HarnessConfig  # type: ignore[attr-defined]
    sys.modules.setdefault("harness.config", _config_mod)

    _gpu_mod = ModuleType("harness.gpu_lease")

    class Win32JobObject:  # type: ignore[no-redef]
        def __init__(self) -> None:
            self.pids: list[int] = []
            self.closed = False

        def assign_pid(self, pid: int) -> None:
            self.pids.append(pid)

        def close(self) -> None:
            self.closed = True

    _gpu_mod.Win32JobObject = Win32JobObject  # type: ignore[attr-defined]
    sys.modules.setdefault("harness.gpu_lease", _gpu_mod)

from harness.blender.protocol import (
    MAX_FRAME_BYTES,
    BlenderRpcError,
    encode_frame,
    make_request,
    read_frame,
    write_frame,
)
from harness.blender.supervisor import BlenderSupervisor, parse_bridge_ready_line


def _make_config(tmp_path: Path) -> Any:
    cfg_dir = tmp_path / ".blender_cfg"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    return HarnessConfig(
        workspace_dir=tmp_path,
        blender_exe=tmp_path / "blender.exe",
        blender_cfg_dir=cfg_dir,
    )


async def _start_fake_bridge(
    expected_token: str,
    calls_log: list[dict[str, Any]],
) -> tuple[asyncio.Server, int]:
    """Start an asyncio.start_server fake loopback bridge speaking 4-byte LE JSON-RPC."""

    async def handle_client(
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            while True:
                try:
                    req = await read_frame(reader)
                except asyncio.IncompleteReadError:
                    break

                calls_log.append(req)
                req_id = req.get("id")
                method = req.get("method")
                params = req.get("params") or {}

                if req.get("token") != expected_token:
                    await write_frame(
                        writer,
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32001, "message": "Invalid bridge token"},
                        },
                    )
                    continue

                if method == "ping":
                    await write_frame(
                        writer,
                        {"jsonrpc": "2.0", "id": req_id, "result": {"ok": True, "pong": params}},
                    )
                elif method == "raise_rpc_error":
                    await write_frame(
                        writer,
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32602,
                                "message": "Invalid params",
                                "data": {"field": "object_name"},
                            },
                        },
                    )
                elif method == "drop_connection":
                    writer.close()
                    break
                elif method in ("save_checkpoint", "load_file"):
                    path_str = str(params.get("path", ""))
                    if method == "save_checkpoint" and path_str:
                        Path(path_str).write_bytes(b"FAKE_BLEND")
                    await write_frame(
                        writer,
                        {"jsonrpc": "2.0", "id": req_id, "result": {"path": path_str}},
                    )
                elif method == "bake_pbr_maps":
                    await write_frame(
                        writer,
                        {"jsonrpc": "2.0", "id": req_id, "result": {"baked": True, "params": params}},
                    )
                elif method == "shutdown":
                    await write_frame(
                        writer,
                        {"jsonrpc": "2.0", "id": req_id, "result": {"bye": True}},
                    )
                    writer.close()
                    break
                else:
                    await write_frame(
                        writer,
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32601, "message": f"Method not found: {method}"},
                        },
                    )
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    server = await asyncio.start_server(handle_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, port


async def test_loopback_framing_and_token_validation() -> None:
    calls: list[dict[str, Any]] = []
    server, port = await _start_fake_bridge("secret-token-123", calls)
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        try:
            # Valid token round-trip (including non-ASCII UTF-8)
            req = make_request("ping", {"label": "mesh_αβγ"}, token="secret-token-123", req_id="r1")
            await write_frame(writer, req)
            resp = await read_frame(reader)
            assert resp == {
                "jsonrpc": "2.0",
                "id": "r1",
                "result": {"ok": True, "pong": {"label": "mesh_αβγ"}},
            }

            # Verify raw wire prefix matches 4-byte unsigned little-endian length
            encoded = encode_frame(req)
            (wire_len,) = struct.unpack("<I", encoded[:4])
            assert wire_len == len(encoded) - 4

            # Invalid token rejected with -32001
            bad_req = make_request("ping", {}, token="wrong-token", req_id="r2")
            await write_frame(writer, bad_req)
            bad_resp = await read_frame(reader)
            assert bad_resp["id"] == "r2"
            assert bad_resp["error"]["code"] == -32001
        finally:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
    finally:
        server.close()
        await server.wait_closed()


async def test_64mib_frame_rejection(monkeypatch: pytest.MonkeyPatch) -> None:
    assert MAX_FRAME_BYTES == 64 * 1024 * 1024

    # read_frame must reject oversized header before allocating payload buffer
    reader = asyncio.StreamReader()
    reader.feed_data(struct.pack("<I", MAX_FRAME_BYTES + 1) + b"{}")
    reader.feed_eof()
    with pytest.raises(ValueError, match="MAX_FRAME_BYTES"):
        await read_frame(reader)

    # Zero-length frames are also invalid
    empty_reader = asyncio.StreamReader()
    empty_reader.feed_data(struct.pack("<I", 0))
    empty_reader.feed_eof()
    with pytest.raises(ValueError, match="empty"):
        await read_frame(empty_reader)

    # encode_frame must reject payloads exceeding MAX_FRAME_BYTES
    import harness.blender.protocol as proto_mod

    monkeypatch.setattr(proto_mod, "MAX_FRAME_BYTES", 64)
    with pytest.raises(ValueError, match="MAX_FRAME_BYTES"):
        encode_frame({"big": "x" * 100})


def test_parse_bridge_ready_line() -> None:
    noisy_lines = [
        "",
        "Blender 4.3.2",
        "Read prefs: C:\\Users\\test\\userpref.blend",
        "WARN (bgl): deprecated",
        "BRIDGE_READY not-json",
        'BRIDGE_READY {"port": 0}',
        'BRIDGE_READY {"port": true}',
        'BRIDGE_READY {"port": 70000}',
        'BRIDGE_READY {"pid": 123}',
    ]
    for line in noisy_lines:
        assert parse_bridge_ready_line(line) is None

    parsed = parse_bridge_ready_line(
        '  BRIDGE_READY {"port": 51234, "pid": 4321, "blender_version": [4, 3, 2]}  \n'
    )
    assert parsed == {"port": 51234, "pid": 4321, "blender_version": [4, 3, 2]}


def test_supervisor_command_and_env_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_config(tmp_path)
    bridge_path = tmp_path / "bridge.py"
    bridge_path.write_text("# dummy", encoding="utf-8")

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    cpu_sup = BlenderSupervisor(cfg, cpu_only=True, bridge_script=bridge_path)
    cpu_sup._token = "deadbeef"
    cmd = cpu_sup._build_command(bridge_path)
    assert cmd[0] == str(cfg.blender_exe)
    assert "-b" in cmd
    assert "--factory-startup" in cmd
    assert "--disable-autoexec" in cmd
    assert "--python" in cmd
    assert "deadbeef" not in " ".join(cmd)  # Token must NEVER appear in CLI args

    cpu_env = cpu_sup._build_env(bridge_path.parent)
    assert cpu_env["BLENDER_BRIDGE_TOKEN"] == "deadbeef"
    assert cpu_env["BLENDER_USER_CONFIG"] == str(cfg.blender_cfg_dir)
    assert cpu_env["BLENDER_USER_SCRIPTS"] == str(bridge_path.parent)
    assert cpu_env["TMP"] == "F:\\tmp"
    assert cpu_env["TEMP"] == "F:\\tmp"
    assert cpu_env["CUDA_VISIBLE_DEVICES"] == ""

    gpu_sup = BlenderSupervisor(cfg, cpu_only=False, bridge_script=bridge_path)
    gpu_sup._token = "cafebabe"
    gpu_env = gpu_sup._build_env(bridge_path.parent)
    assert "CUDA_VISIBLE_DEVICES" not in gpu_env


async def test_supervisor_rpc_error_recovery_and_isolated_cycles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _make_config(tmp_path)
    calls: list[dict[str, Any]] = []
    servers: list[asyncio.Server] = []
    start_count = 0

    sup = BlenderSupervisor(cfg, cpu_only=True, startup_timeout_s=5.0)

    async def fake_start(self: BlenderSupervisor) -> None:
        nonlocal start_count
        start_count += 1
        self._token = f"tok-{start_count}"
        srv, port = await _start_fake_bridge(self._token, calls)
        servers.append(srv)
        self._port = port
        self._proc = SimpleNamespace(returncode=None, pid=1000 + start_count)  # type: ignore[assignment]
        self._job = Win32JobObject()

    async def fake_teardown(self: BlenderSupervisor, *, graceful: bool) -> None:
        await self._close_connection()
        self._proc = None
        self._port = None
        if self._job is not None:
            self._job.close()
            self._job = None

    monkeypatch.setattr(BlenderSupervisor, "start", fake_start)
    monkeypatch.setattr(BlenderSupervisor, "_teardown_process", fake_teardown)

    try:
        await sup.start()
        res = await sup.call("ping", {"hello": "world"})
        assert res == {"ok": True, "pong": {"hello": "world"}}

        # Save a checkpoint so crash recovery reloads it
        ckpt = tmp_path / "ckpt.blend"
        await sup.save_checkpoint(ckpt)
        assert sup.last_checkpoint_path == ckpt.resolve()
        assert ckpt.exists()

        # RPC error propagation must NOT restart Blender
        prev_starts = start_count
        with pytest.raises(BlenderRpcError) as exc_info:
            await sup.call("raise_rpc_error", {})
        assert exc_info.value.code == -32602
        assert exc_info.value.message == "Invalid params"
        assert exc_info.value.data == {"field": "object_name"}
        assert start_count == prev_starts

        # Broken pipe / connection drop triggers respawn + checkpoint reload
        with pytest.raises((ConnectionError, EOFError, asyncio.IncompleteReadError, OSError)):
            await sup.call("drop_connection", {})
        assert start_count == prev_starts + 1
        assert calls[-1]["method"] == "load_file"
        assert calls[-1]["params"]["path"] == str(ckpt.resolve())

        # Isolated GPU Cycles op spawns a fresh cpu_only=False supervisor, runs op, saves, and stops
        cycles_res = await sup.run_isolated_cycles_op(
            ckpt,
            "bake_pbr_maps",
            {"resolution": 1024},
        )
        assert cycles_res == {"baked": True, "params": {"resolution": 1024}}
        assert start_count == prev_starts + 2
        assert [c["method"] for c in calls[-3:]] == [
            "load_file",
            "bake_pbr_maps",
            "save_checkpoint",
        ]
    finally:
        await sup.stop()
        for srv in servers:
            srv.close()
            await srv.wait_closed()


async def test_supervisor_subprocess_bridge_ready_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify start() skips noisy stdout, parses BRIDGE_READY, checks token, and stops cleanly."""
    fake_bridge = tmp_path / "fake_bridge.py"
    fake_bridge.write_text(
        """
import json, os, socket, struct, sys

print("Blender 4.3.2", flush=True)
print("Read prefs: C:\\\\temp\\\\userpref.blend", flush=True)

token = os.environ.get("BLENDER_BRIDGE_TOKEN", "")
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.bind(("127.0.0.1", 0))
srv.listen(4)
port = srv.getsockname()[1]
print("BRIDGE_READY " + json.dumps({"port": port, "pid": os.getpid()}), flush=True)

while True:
    conn, _ = srv.accept()
    with conn:
        while True:
            hdr = conn.recv(4)
            if len(hdr) < 4:
                break
            (length,) = struct.unpack("<I", hdr)
            data = bytearray()
            while len(data) < length:
                chunk = conn.recv(length - len(data))
                if not chunk:
                    break
                data.extend(chunk)
            req = json.loads(data.decode("utf-8"))
            if req.get("token") != token:
                resp = {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32001, "message": "Unauthorized"}}
            elif req.get("method") == "ping":
                resp = {"jsonrpc": "2.0", "id": req.get("id"), "result": {"argv_has_token": token in " ".join(sys.argv)}}
            elif req.get("method") == "shutdown":
                resp = {"jsonrpc": "2.0", "id": req.get("id"), "result": {"ok": True}}
                raw = json.dumps(resp).encode("utf-8")
                conn.sendall(struct.pack("<I", len(raw)) + raw)
                srv.close()
                sys.exit(0)
            else:
                resp = {"jsonrpc": "2.0", "id": req.get("id"), "error": {"code": -32601, "message": "Not found"}}
            raw = json.dumps(resp).encode("utf-8")
            conn.sendall(struct.pack("<I", len(raw)) + raw)
""".strip(),
        encoding="utf-8",
    )

    cfg = _make_config(tmp_path)
    sup = BlenderSupervisor(cfg, cpu_only=True, bridge_script=fake_bridge, startup_timeout_s=10.0)
    monkeypatch.setattr(
        sup,
        "_build_command",
        lambda bp: [sys.executable, "-u", str(bp)],
    )

    try:
        await sup.start()
        assert sup.is_running
        assert sup.port is not None
        res = await sup.call("ping", {})
        assert res == {"argv_has_token": False}
    finally:
        await sup.stop()
        assert not sup.is_running

