"""Windows Job Object process lifecycle, VRAM/RAM probes, and GPU lease mutex."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import subprocess
import sys
import time
from types import TracebackType
from typing import Any


JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
PROCESS_SET_QUOTA = 0x0100
PROCESS_TERMINATE = 0x0001
CREATE_NO_WINDOW = 0x08000000


if sys.platform == "win32":

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_uint64),
            ("WriteOperationCount", ctypes.c_uint64),
            ("OtherOperationCount", ctypes.c_uint64),
            ("ReadTransferCount", ctypes.c_uint64),
            ("WriteTransferCount", ctypes.c_uint64),
            ("OtherTransferCount", ctypes.c_uint64),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    def _get_kernel32() -> Any:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = ctypes.c_void_p

        kernel32.SetInformationJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL

        kernel32.OpenProcess.argtypes = [
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        ]
        kernel32.OpenProcess.restype = ctypes.c_void_p

        kernel32.AssignProcessToJobObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = wintypes.BOOL

        kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
        kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
        return kernel32


class Win32JobObject:
    """Win32 Job Object configured with ``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE``.

    On non-Windows platforms this degrades to a safe no-op wrapper.
    """

    def __init__(self, name: str | None = None) -> None:
        self._handle: int | None = None
        if sys.platform != "win32":
            return

        kernel32 = _get_kernel32()
        handle = kernel32.CreateJobObjectW(None, name)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = kernel32.SetInformationJobObject(
            handle,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            err = ctypes.get_last_error()
            kernel32.CloseHandle(handle)
            raise ctypes.WinError(err)

        self._handle = int(handle)

    @property
    def is_open(self) -> bool:
        return self._handle is not None

    def assign_pid(self, pid: int) -> None:
        """Attach an existing process ID to this Job Object."""
        if sys.platform != "win32" or self._handle is None:
            return

        kernel32 = _get_kernel32()
        proc_handle = kernel32.OpenProcess(
            PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid)
        )
        if not proc_handle:
            raise ctypes.WinError(ctypes.get_last_error())

        try:
            ok = kernel32.AssignProcessToJobObject(self._handle, proc_handle)
            if not ok:
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel32.CloseHandle(proc_handle)

    def close(self) -> None:
        """Close the Job Object handle, terminating all assigned processes."""
        if sys.platform != "win32" or self._handle is None:
            self._handle = None
            return

        handle = self._handle
        self._handle = None
        kernel32 = _get_kernel32()
        kernel32.CloseHandle(handle)

    def __enter__(self) -> Win32JobObject:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


def _run_nvidia_smi_query(fields: str) -> list[str]:
    """Run ``nvidia-smi`` CSV query and return stripped non-empty output lines."""
    creationflags = CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--query-gpu={fields}",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
            creationflags=creationflags,
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to invoke nvidia-smi: {exc}") from exc

    if proc.returncode != 0:
        raise RuntimeError(
            f"nvidia-smi exited with {proc.returncode}: {proc.stderr.strip()}"
        )

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError("nvidia-smi returned no GPU lines")
    return lines


def query_vram_mb() -> tuple[int, int, int]:
    """Return ``(total_mb, used_mb, free_mb)`` for GPU 0 via ``nvidia-smi``."""
    lines = _run_nvidia_smi_query("memory.total,memory.used,memory.free")
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) < 3:
        raise RuntimeError(f"Unexpected nvidia-smi output: {lines[0]!r}")

    try:
        total_mb = int(float(parts[0]))
        used_mb = int(float(parts[1]))
        free_mb = int(float(parts[2]))
    except ValueError as exc:
        raise RuntimeError(f"Unable to parse nvidia-smi output: {lines[0]!r}") from exc

    return total_mb, used_mb, free_mb


def query_gpu_temp_c() -> int | None:
    """Return GPU 0 temperature in Celsius via ``nvidia-smi``, or ``None`` if unavailable."""
    try:
        lines = _run_nvidia_smi_query("temperature.gpu")
        return int(float(lines[0].split(",")[0].strip()))
    except (RuntimeError, ValueError):
        return None


def query_system_ram_mb() -> tuple[int, int]:
    """Return ``(total_mb, free_mb)`` of physical system RAM."""
    if sys.platform == "win32":
        kernel32 = _get_kernel32()
        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        mib = 1024 * 1024
        return int(status.ullTotalPhys // mib), int(status.ullAvailPhys // mib)

    # POSIX fallback for portability.
    meminfo: dict[str, int] = {}
    with open("/proc/meminfo", encoding="utf-8") as fh:
        for line in fh:
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            tokens = val.strip().split()
            if tokens:
                meminfo[key] = int(tokens[0])
    total_mb = meminfo.get("MemTotal", 0) // 1024
    avail_kb = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
    return total_mb, avail_kb // 1024


@dataclass
class GpuLease:
    """Exclusive GPU lease held by a single consumer."""

    owner: str
    vram_total_mb: int
    vram_used_mb: int
    vram_free_mb: int
    acquired_at: float
    _release_cb: Callable[[], None]
    gpu_temp_c: int | None = None
    _released: bool = field(default=False, repr=False)

    def release(self) -> None:
        """Release the underlying GPU lease lock (idempotent)."""
        if not self._released:
            self._released = True
            self._release_cb()

    async def __aenter__(self) -> GpuLease:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.release()


class _PendingGpuLease:
    """Adapter supporting both ``async with mgr.acquire(...)`` and ``await mgr.acquire(...)``."""

    def __init__(self, acquire_coro_fn: Callable[[], Awaitable[GpuLease]]) -> None:
        self._acquire_coro_fn = acquire_coro_fn
        self._lease: GpuLease | None = None

    def __await__(self):
        return self._acquire_coro_fn().__await__()

    async def __aenter__(self) -> GpuLease:
        self._lease = await self._acquire_coro_fn()
        return self._lease

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._lease is not None:
            self._lease.release()
            self._lease = None


class GpuLeaseManager:
    """Serializes GPU workloads on a single 6 GB VRAM device."""

    def __init__(
        self,
        vram_query_fn: Callable[[], tuple[int, int, int]] | None = None,
        poll_interval_s: float = 0.25,
        temp_query_fn: Callable[[], int | None] | None = None,
    ) -> None:
        self._lock = asyncio.Lock()
        self._vram_query_fn = vram_query_fn
        self._temp_query_fn = temp_query_fn
        self._poll_interval_s = poll_interval_s
        self._current_owner: str | None = None

    @property
    def current_owner(self) -> str | None:
        """Name of the consumer currently holding the GPU lease, if any."""
        return self._current_owner

    @property
    def is_locked(self) -> bool:
        """Whether a consumer currently holds the GPU mutex."""
        return self._lock.locked()

    async def _probe_vram(self) -> tuple[int, int, int]:
        fn = self._vram_query_fn or query_vram_mb
        return await asyncio.to_thread(fn)

    async def _probe_temp(self) -> int | None:
        fn = self._temp_query_fn or query_gpu_temp_c
        return await asyncio.to_thread(fn)

    def acquire(
        self,
        owner: str,
        min_free_vram_mb: int = 4000,
        timeout_s: float = 60.0,
        on_reclaim: Callable[[], Awaitable[None] | None] | None = None,
        max_temp_c: int | None = 82,
        cooldown_target_c: int = 68,
    ) -> _PendingGpuLease:
        """Acquire exclusive GPU access once free VRAM and thermal limits are satisfied.

        If GPU temperature exceeds ``max_temp_c``, acquisition waits until it cools
        to ``<= cooldown_target_c`` (hysteresis cooldown) before granting the lease.
        Supports both ``async with manager.acquire(...) as lease:`` and
        ``lease = await manager.acquire(...)``.
        """

        async def _do_acquire() -> GpuLease:
            await self._lock.acquire()
            try:
                deadline = time.monotonic() + max(0.0, timeout_s)
                reclaim_invoked = False
                cooling_down = False

                while True:
                    total_mb, used_mb, free_mb = await self._probe_vram()
                    temp_c = (
                        await self._probe_temp() if max_temp_c is not None else None
                    )

                    if max_temp_c is not None and temp_c is not None:
                        if temp_c > max_temp_c:
                            cooling_down = True
                        elif cooling_down and temp_c <= cooldown_target_c:
                            cooling_down = False

                    vram_ok = free_mb >= min_free_vram_mb
                    temp_ok = not cooling_down and (
                        max_temp_c is None or temp_c is None or temp_c <= max_temp_c
                    )

                    if vram_ok and temp_ok:
                        self._current_owner = owner

                        def _release() -> None:
                            self._current_owner = None
                            if self._lock.locked():
                                self._lock.release()

                        return GpuLease(
                            owner=owner,
                            vram_total_mb=total_mb,
                            vram_used_mb=used_mb,
                            vram_free_mb=free_mb,
                            acquired_at=time.time(),
                            _release_cb=_release,
                            gpu_temp_c=temp_c,
                        )

                    if not vram_ok and on_reclaim is not None and not reclaim_invoked:
                        reclaim_invoked = True
                        result = on_reclaim()
                        if asyncio.iscoroutine(result) or isinstance(result, Awaitable):
                            await result
                        # Re-probe immediately after reclaim callback before sleeping.
                        continue

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        if not temp_ok:
                            raise TimeoutError(
                                f"Timed out waiting for GPU cooldown for {owner!r} "
                                f"(temp={temp_c}C, max={max_temp_c}C, "
                                f"cooldown_target={cooldown_target_c}C)"
                            )
                        raise TimeoutError(
                            f"Timed out waiting for {min_free_vram_mb} MB free VRAM "
                            f"for {owner!r} (last free={free_mb} MB, used={used_mb} MB)"
                        )

                    await asyncio.sleep(min(self._poll_interval_s, remaining))
            except BaseException:
                self._current_owner = None
                if self._lock.locked():
                    self._lock.release()
                raise

        return _PendingGpuLease(_do_acquire)
