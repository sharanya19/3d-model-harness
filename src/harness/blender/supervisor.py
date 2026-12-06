"""Process supervisor for headless Blender 4.3+ / 5.0 JSON-RPC bridge."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
import json
import os
from pathlib import Path
import secrets
from typing import Any

from harness.blender.protocol import (
    MAX_FRAME_BYTES,
    BlenderRpcError,
    make_request,
    read_frame,
    write_frame,
)
from harness.config import HarnessConfig
from harness.gpu_lease import Win32JobObject

_READY_PREFIX = "BRIDGE_READY "
_DEFAULT_TMP_DIR = Path("F:/tmp")
_TRANSPORT_ERRORS = (
    BrokenPipeError,
    ConnectionError,
    asyncio.IncompleteReadError,
    EOFError,
    OSError,
    asyncio.TimeoutError,
    TimeoutError,
)


def parse_bridge_ready_line(line: str) -> dict[str, Any] | None:
    """Parse a `BRIDGE_READY {...}` stdout line, ignoring noisy Blender output."""
    stripped = line.strip()
    if not stripped.startswith(_READY_PREFIX):
        return None
    payload_raw = stripped[len(_READY_PREFIX) :].strip()
    if not payload_raw:
        return None
    try:
        info = json.loads(payload_raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(info, dict):
        return None
    port = info.get("port")
    if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
        return None
    return info


class BlenderSupervisor:
    """Manages a headless Blender background process and its length-prefixed TCP RPC."""

    def __init__(
        self,
        config: HarnessConfig,
        *,
        cpu_only: bool = True,
        bridge_script: Path | None = None,
        startup_timeout_s: float = 30.0,
        workspace_dir: Path | None = None,
    ) -> None:
        self.config = config
        self.cpu_only = cpu_only
        self.bridge_script = Path(bridge_script) if bridge_script is not None else None
        self.startup_timeout_s = startup_timeout_s
        self.workspace_dir = (
            Path(workspace_dir) if workspace_dir is not None else Path(config.workspace_dir)
        )
        self.last_checkpoint_path: Path | None = None

        self._token: str = ""
        self._port: int | None = None
        self._ready_info: dict[str, Any] | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._job: Win32JobObject | None = None
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None
        self._stdout_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._log_tail: deque[str] = deque(maxlen=200)
        self._call_lock = asyncio.Lock()

    @property
    def port(self) -> int | None:
        return self._port

    @property
    def is_running(self) -> bool:
        return (
            self._proc is not None
            and self._proc.returncode is None
            and self._port is not None
        )

    async def __aenter__(self) -> BlenderSupervisor:
        await self.start()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.stop()

    def _resolve_bridge_script(self) -> Path:
        if self.bridge_script is not None:
            return self.bridge_script
        repo_candidate = (
            Path(__file__).resolve().parents[3] / "python" / "blender_bridge" / "bridge.py"
        )
        if repo_candidate.exists():
            return repo_candidate
        ws_candidate = self.workspace_dir / "python" / "blender_bridge" / "bridge.py"
        if ws_candidate.exists():
            return ws_candidate
        return repo_candidate

    def _build_command(self, bridge_path: Path) -> list[str]:
        return [
            str(self.config.blender_exe),
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python",
            str(bridge_path),
            "--",
            "--host",
            "127.0.0.1",
            "--port",
            "0",
            "--workspace",
            str(self.workspace_dir),
        ]

    def _build_env(self, bridge_dir: Path) -> dict[str, str]:
        with suppress(OSError):
            Path(self.config.blender_cfg_dir).mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            _DEFAULT_TMP_DIR.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["BLENDER_BRIDGE_TOKEN"] = self._token
        env["BLENDER_USER_CONFIG"] = str(self.config.blender_cfg_dir)
        env["BLENDER_USER_SCRIPTS"] = str(bridge_dir)
        env["TMP"] = "F:\\tmp"
        env["TEMP"] = "F:\\tmp"
        if self.cpu_only:
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif env.get("CUDA_VISIBLE_DEVICES") == "":
            env.pop("CUDA_VISIBLE_DEVICES", None)
        return env

    async def _drain_stream(self, stream: asyncio.StreamReader | None, label: str) -> None:
        if stream is None:
            return
        try:
            while True:
                line = await stream.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                self._log_tail.append(f"[{label}] {text}")
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def _wait_for_ready(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.startup_timeout_s

        while True:
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError(
                    f"Timed out after {self.startup_timeout_s}s waiting for BRIDGE_READY. "
                    f"Recent output:\n{self._format_log_tail()}"
                )
            line_bytes = await asyncio.wait_for(
                self._proc.stdout.readline(),
                timeout=remaining,
            )
            if not line_bytes:
                rc = await self._proc.wait()
                raise RuntimeError(
                    f"Blender exited (code {rc}) before emitting BRIDGE_READY. "
                    f"Recent output:\n{self._format_log_tail()}"
                )
            text = line_bytes.decode("utf-8", errors="replace").rstrip("\r\n")
            self._log_tail.append(f"[stdout] {text}")
            info = parse_bridge_ready_line(text)
            if info is not None:
                return info

    def _format_log_tail(self) -> str:
        return "\n".join(self._log_tail) if self._log_tail else "<no output>"

    async def start(self) -> None:
        """Spawn the Blender bridge process, bind it to a Win32JobObject, and await readiness."""
        if self.is_running:
            return

        await self._teardown_process(graceful=False)
        self._log_tail.clear()
        self._token = secrets.token_hex(32)

        bridge_path = self._resolve_bridge_script()
        cmd = self._build_command(bridge_path)
        env = self._build_env(bridge_path.parent)

        job = Win32JobObject()
        self._job = job
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
                limit=1024 * 1024,
            )
            if self._proc.pid is not None:
                job.assign_pid(self._proc.pid)

            self._stderr_task = asyncio.create_task(
                self._drain_stream(self._proc.stderr, "stderr")
            )
            ready_info = await self._wait_for_ready()
            self._port = int(ready_info["port"])
            self._ready_info = ready_info
            self._stdout_task = asyncio.create_task(
                self._drain_stream(self._proc.stdout, "stdout")
            )
        except Exception:
            await self._teardown_process(graceful=False)
            raise

    async def _close_connection(self) -> None:
        writer = self._writer
        self._writer = None
        self._reader = None
        if writer is not None:
            writer.close()
            with suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)

    async def _ensure_connection(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if self._port is None:
            raise ConnectionError("Blender bridge port is not available")
        if (
            self._reader is not None
            and self._writer is not None
            and not self._writer.is_closing()
            and not self._reader.at_eof()
        ):
            return self._reader, self._writer

        await self._close_connection()
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", self._port, limit=MAX_FRAME_BYTES),
            timeout=10.0,
        )
        self._reader = reader
        self._writer = writer
        return reader, writer

    async def _send_rpc(
        self,
        method: str,
        params: dict[str, Any] | None,
        timeout_s: float,
    ) -> Any:
        if not self.is_running:
            raise ConnectionError("Blender bridge process is not running")

        reader, writer = await self._ensure_connection()
        req = make_request(method, params, self._token)
        await asyncio.wait_for(write_frame(writer, req), timeout=min(timeout_s, 10.0))
        resp = await asyncio.wait_for(read_frame(reader), timeout=timeout_s)

        if resp.get("id") != req["id"]:
            await self._close_connection()
            raise ConnectionError(
                f"Mismatched JSON-RPC response id: expected {req['id']!r}, got {resp.get('id')!r}"
            )

        error = resp.get("error")
        if error is not None:
            if isinstance(error, dict):
                raise BlenderRpcError(
                    code=int(error.get("code", -32000)),
                    message=str(error.get("message", "Unknown Blender RPC error")),
                    data=error.get("data"),
                )
            raise BlenderRpcError(code=-32000, message=str(error))

        return resp.get("result")

    async def _recover_after_transport_failure(self, reload_checkpoint: bool) -> None:
        await self._teardown_process(graceful=False)
        await self.start()
        if (
            reload_checkpoint
            and self.last_checkpoint_path is not None
            and self.last_checkpoint_path.exists()
        ):
            await self._send_rpc(
                "load_file",
                {"path": str(self.last_checkpoint_path)},
                timeout_s=60.0,
            )

    async def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        timeout_s: float = 60.0,
    ) -> Any:
        """Send a JSON-RPC request, auto-recovering and reloading checkpoint on crash/timeout."""
        async with self._call_lock:
            if not self.is_running:
                await self.start()
                if (
                    self.last_checkpoint_path is not None
                    and self.last_checkpoint_path.exists()
                    and method != "load_file"
                ):
                    await self._send_rpc(
                        "load_file",
                        {"path": str(self.last_checkpoint_path)},
                        timeout_s=60.0,
                    )

            try:
                return await self._send_rpc(method, params, timeout_s)
            except _TRANSPORT_ERRORS:
                await self._recover_after_transport_failure(
                    reload_checkpoint=(method != "load_file")
                )
                raise

    async def save_checkpoint(self, path: Path) -> Path:
        """Save the active Blender scene to `path` and record it for crash recovery."""
        target = Path(path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        await self.call("save_checkpoint", {"path": str(target)})
        self.last_checkpoint_path = target
        return target

    async def load_checkpoint(self, path: Path) -> None:
        """Load a `.blend` checkpoint into the active Blender scene."""
        target = Path(path).resolve()
        await self.call("load_file", {"path": str(target)})
        self.last_checkpoint_path = target

    async def run_isolated_cycles_op(
        self,
        blend_path: Path,
        method: str,
        params: dict[str, Any],
        timeout_s: float = 300.0,
    ) -> Any:
        """Run one GPU-enabled Cycles operation in a short-lived process, freeing all VRAM on exit."""
        target = Path(blend_path).resolve()
        isolated = BlenderSupervisor(
            config=self.config,
            cpu_only=False,
            bridge_script=self.bridge_script,
            startup_timeout_s=self.startup_timeout_s,
            workspace_dir=self.workspace_dir,
        )
        try:
            await isolated.start()
            await isolated.load_checkpoint(target)
            result = await isolated.call(method, params, timeout_s=timeout_s)
            await isolated.save_checkpoint(target)
            return result
        finally:
            await isolated.stop()

    async def _teardown_process(self, *, graceful: bool) -> None:
        if graceful and self.is_running:
            with suppress(Exception):
                await self._send_rpc("shutdown", {}, timeout_s=2.0)

        await self._close_connection()

        for task_attr in ("_stdout_task", "_stderr_task"):
            task = getattr(self, task_attr)
            setattr(self, task_attr, None)
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task

        proc = self._proc
        self._proc = None
        self._port = None
        self._ready_info = None

        try:
            if proc is not None and proc.returncode is None:
                if graceful:
                    with suppress(OSError):
                        proc.terminate()
                    with suppress(asyncio.TimeoutError, Exception):
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
                if proc.returncode is None:
                    with suppress(OSError):
                        proc.kill()
                    with suppress(asyncio.TimeoutError, Exception):
                        await asyncio.wait_for(proc.wait(), timeout=2.0)
        finally:
            job = self._job
            self._job = None
            if job is not None:
                job.close()

    async def stop(self) -> None:
        """Gracefully shut down Blender and close its Win32JobObject."""
        async with self._call_lock:
            await self._teardown_process(graceful=True)
