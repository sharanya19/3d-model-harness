"""Headless Blender 4.3.2 / 5.0 dual-mode JSON-RPC 2.0 bridge server.

Runs inside Blender via:
    blender -b --factory-startup --disable-autoexec --python bridge.py -- \
        --host 127.0.0.1 --port 0 --workspace <path>

Auth token is read exclusively from ``BLENDER_BRIDGE_TOKEN`` environment variable.
"""

from __future__ import annotations

import argparse
import hmac
import importlib
import json
import os
import queue
import socket
import struct
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

try:
    import bpy  # type: ignore[import-not-found]
except ImportError:  # Allows pure-Python py_compile and unit testing outside Blender
    bpy = None  # type: ignore[assignment]

try:
    from mathutils import Vector  # type: ignore[import-not-found]
except ImportError:
    Vector = None  # type: ignore[assignment]

_THIS_DIR = Path(__file__).resolve().parent
_PYTHON_DIR = _THIS_DIR.parent
for _p in (str(_PYTHON_DIR), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from blender_bridge.sandbox import exec_sandboxed_bpy
except ImportError:
    from sandbox import exec_sandboxed_bpy  # type: ignore[no-redef]

MAX_FRAME_BYTES: int = 64 * 1024 * 1024  # 64 MiB
SIBLING_HANDLER_MODULES: tuple[str, ...] = (
    "ops_mesh",
    "ops_bake",
    "ops_render",
    "qa_validate",
)

HandlerFn = Callable[[dict[str, Any]], dict[str, Any]]


def parse_bridge_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments appearing after ``--`` in Blender's invocation."""
    raw_argv = sys.argv[1:] if argv is None else argv
    if "--" in raw_argv:
        cli_args = raw_argv[raw_argv.index("--") + 1 :]
    else:
        cli_args = raw_argv

    parser = argparse.ArgumentParser(description="Blender JSON-RPC bridge server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=0, help="Bind port (default 0 ephemeral)")
    parser.add_argument(
        "--workspace",
        default=os.getcwd(),
        help="Workspace directory root for sandboxed exec_bpy",
    )
    parser.add_argument(
        "--keep-default-scene",
        action="store_true",
        default=False,
        help="Keep Blender's factory startup Cube, Light, and Camera objects",
    )
    return parser.parse_args(cli_args)


def enable_builtin_addons() -> dict[str, str]:
    """Enable ``io_scene_gltf2`` and ``rigify`` under ``--factory-startup``."""
    statuses: dict[str, str] = {}
    try:
        import addon_utils  # type: ignore[import-not-found]
    except ImportError as exc:
        return {"_addon_utils": f"unavailable: {exc}"}

    for addon_name in ("io_scene_gltf2", "rigify"):
        try:
            _loaded_default, loaded_state = addon_utils.check(addon_name)
            if not loaded_state:
                addon_utils.enable(addon_name, default_set=False, persistent=False)
            statuses[addon_name] = "enabled"
        except Exception as exc:
            # In Blender 4.3+, glTF 2.0 or other extensions may already be built-in.
            statuses[addon_name] = f"skipped: {exc}"
            print(
                f"[bridge] addon '{addon_name}' note: {exc}",
                file=sys.stderr,
                flush=True,
            )
    return statuses


def load_sibling_handlers(
    registry: dict[str, HandlerFn],
) -> dict[str, str]:
    """Dynamically import sibling handler modules and register their ``HANDLERS`` dicts."""
    module_errors: dict[str, str] = {}
    for mod_name in SIBLING_HANDLER_MODULES:
        mod = None
        last_exc: Exception | None = None
        for import_name in (f"blender_bridge.{mod_name}", mod_name):
            try:
                mod = importlib.import_module(import_name)
                break
            except Exception as exc:
                last_exc = exc

        if mod is None:
            err_msg = f"Failed to import '{mod_name}': {last_exc}"
            module_errors[mod_name] = err_msg
            print(f"[bridge] {err_msg}", file=sys.stderr, flush=True)
            continue

        handlers = getattr(mod, "HANDLERS", None)
        if not isinstance(handlers, dict):
            err_msg = f"Module '{mod_name}' does not export a dict named HANDLERS"
            module_errors[mod_name] = err_msg
            print(f"[bridge] {err_msg}", file=sys.stderr, flush=True)
            continue

        for op_name, fn in handlers.items():
            if callable(fn):
                registry[str(op_name)] = fn
            else:
                err_msg = f"Handler '{mod_name}.{op_name}' is not callable"
                module_errors[f"{mod_name}.{op_name}"] = err_msg
                print(f"[bridge] {err_msg}", file=sys.stderr, flush=True)

    return module_errors


def _round_vec(vals: Any, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in vals]


def _compute_world_aabb(obj: Any) -> dict[str, list[float]]:
    """Compute world-space axis-aligned bounding box from ``obj.bound_box``."""
    try:
        if Vector is not None and getattr(obj, "bound_box", None):
            mat = obj.matrix_world
            corners = [mat @ Vector(corner) for corner in obj.bound_box]
            xs = [c.x for c in corners]
            ys = [c.y for c in corners]
            zs = [c.z for c in corners]
        else:
            loc = getattr(obj, "location", (0.0, 0.0, 0.0))
            xs = [float(loc[0])]
            ys = [float(loc[1])]
            zs = [float(loc[2])]
        min_v = [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)]
        max_v = [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)]
        dims = [round(max_v[i] - min_v[i], 4) for i in range(3)]
        return {"min": min_v, "max": max_v, "dimensions": dims}
    except Exception:
        return {
            "min": [0.0, 0.0, 0.0],
            "max": [0.0, 0.0, 0.0],
            "dimensions": [0.0, 0.0, 0.0],
        }


def _mesh_tri_count(mesh: Any) -> int:
    try:
        mesh.calc_loop_triangles()
        return len(mesh.loop_triangles)
    except Exception:
        return sum(max(0, len(p.vertices) - 2) for p in getattr(mesh, "polygons", ()))


def _require_bpy() -> Any:
    if bpy is None:
        raise RuntimeError("Blender 'bpy' module is not available in this process.")
    return bpy


def build_builtin_handlers(
    workspace_dir: Path,
    stop_event: threading.Event,
    registry: dict[str, HandlerFn],
    module_errors: dict[str, str],
) -> dict[str, HandlerFn]:
    """Create built-in RPC handlers bound to the server state."""

    def handle_ping(_params: dict[str, Any]) -> dict[str, Any]:
        version = list(bpy.app.version) if bpy is not None else [0, 0, 0]
        background = bool(bpy.app.background) if bpy is not None else True
        return {
            "ok": True,
            "pid": os.getpid(),
            "blender_version": version,
            "background": background,
            "registered_methods": sorted(registry.keys()),
            "module_errors": dict(module_errors),
        }

    def handle_get_scene_summary(params: dict[str, Any]) -> dict[str, Any]:
        b = _require_bpy()
        max_objects = int(params.get("max_objects", 48))
        scene = b.context.scene
        all_objects = list(b.data.objects)
        objs_out: list[dict[str, Any]] = []
        mesh_count = 0
        armature_count = 0

        for obj in all_objects:
            if obj.type == "MESH":
                mesh_count += 1
            elif obj.type == "ARMATURE":
                armature_count += 1

        for obj in all_objects[:max_objects]:
            entry: dict[str, Any] = {
                "name": obj.name,
                "type": obj.type,
                "world_aabb": _compute_world_aabb(obj),
                "location": _round_vec(obj.location),
                "rotation_euler": _round_vec(obj.rotation_euler),
                "scale": _round_vec(obj.scale),
            }
            if obj.type == "MESH" and obj.data is not None:
                mesh = obj.data
                entry["verts"] = len(mesh.vertices)
                entry["faces"] = len(mesh.polygons)
                entry["tris"] = _mesh_tri_count(mesh)
                entry["uv_layers"] = [uv.name for uv in mesh.uv_layers]
                entry["materials"] = [
                    slot.material.name if slot.material is not None else None
                    for slot in obj.material_slots
                ]
            objs_out.append(entry)

        active_obj = b.context.active_object
        return {
            "object_count": len(all_objects),
            "mesh_count": mesh_count,
            "armature_count": armature_count,
            "truncated": len(all_objects) > max_objects,
            "unit_system": scene.unit_settings.system,
            "scale_length": round(float(scene.unit_settings.scale_length), 6),
            "active_object": active_obj.name if active_obj is not None else None,
            "objects": objs_out,
        }

    def handle_save_checkpoint(params: dict[str, Any]) -> dict[str, Any]:
        b = _require_bpy()
        raw_path = params.get("path") or params.get("filepath")
        if not raw_path or not isinstance(raw_path, str):
            raise ValueError("save_checkpoint requires a string 'path' parameter.")
        target = Path(raw_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        b.ops.wm.save_as_mainfile(filepath=str(target))
        size_bytes = target.stat().st_size if target.exists() else 0
        return {"path": str(target), "size_bytes": size_bytes}

    def handle_load_file(params: dict[str, Any]) -> dict[str, Any]:
        b = _require_bpy()
        raw_path = params.get("path") or params.get("filepath")
        if not raw_path or not isinstance(raw_path, str):
            raise ValueError("load_file requires a string 'path' parameter.")
        target = Path(raw_path).resolve()
        if not target.exists():
            raise FileNotFoundError(f"Checkpoint/blend file not found: {target}")
        b.ops.wm.open_mainfile(filepath=str(target))
        return {
            "loaded": str(target),
            "object_count": len(b.data.objects),
        }

    def handle_exec_bpy(params: dict[str, Any]) -> dict[str, Any]:
        code = params.get("code")
        if not isinstance(code, str):
            raise ValueError("exec_bpy requires a string 'code' parameter.")
        timeout_s = float(params.get("timeout_s", 20.0))
        timeout_s = max(0.05, min(timeout_s, 120.0))
        return exec_sandboxed_bpy(code, workspace_dir=workspace_dir, timeout_s=timeout_s)

    def handle_clear_scene(_params: dict[str, Any]) -> dict[str, Any]:
        b = _require_bpy()
        removed = 0
        for obj in list(b.data.objects):
            try:
                b.data.objects.remove(obj, do_unlink=True)
                removed += 1
            except Exception:
                pass

        if hasattr(b.data, "orphans_purge"):
            try:
                b.data.orphans_purge(
                    do_local_ids=True, do_linked_ids=True, do_recursive=True
                )
            except TypeError:
                b.data.orphans_purge()
        else:
            for pool_name in (
                "meshes",
                "materials",
                "lights",
                "cameras",
                "images",
                "armatures",
            ):
                pool = getattr(b.data, pool_name, None)
                if pool is not None:
                    for datablock in list(pool):
                        if getattr(datablock, "users", 0) == 0:
                            try:
                                pool.remove(datablock)
                            except Exception:
                                pass

        return {
            "cleared_objects": removed,
            "remaining_objects": len(b.data.objects),
        }

    def handle_shutdown(_params: dict[str, Any]) -> dict[str, Any]:
        stop_event.set()
        return {"ok": True, "shutting_down": True}

    return {
        "ping": handle_ping,
        "get_scene_summary": handle_get_scene_summary,
        "save_checkpoint": handle_save_checkpoint,
        "load_file": handle_load_file,
        "exec_bpy": handle_exec_bpy,
        "clear_scene": handle_clear_scene,
        "shutdown": handle_shutdown,
    }


def _jsonrpc_result(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(
    req_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    err: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    """Read exactly ``n`` bytes, returning ``None`` on clean EOF at byte 0."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            if not chunks:
                return None
            raise EOFError("Unexpected EOF mid-frame")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _send_frame(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError(f"Response frame size {len(raw)} exceeds {MAX_FRAME_BYTES}")
    header = struct.pack("<I", len(raw))
    sock.sendall(header + raw)


class BlenderBridgeServer:
    """Thread-safe JSON-RPC 2.0 TCP server pumping requests onto Blender's main thread."""

    def __init__(
        self,
        host: str,
        port: int,
        workspace_dir: Path,
        token: str,
        load_addons_and_siblings: bool = True,
    ) -> None:
        self.host = host
        self.requested_port = port
        self.workspace_dir = Path(workspace_dir).resolve()
        self.token = token
        self.stop_event = threading.Event()
        self.request_queue: queue.Queue[
            tuple[dict[str, Any], threading.Event, dict[str, Any]]
        ] = queue.Queue()
        self.registry: dict[str, HandlerFn] = {}
        self.module_errors: dict[str, str] = {}
        self.addon_statuses: dict[str, str] = {}
        self._server_sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self.bound_port: int = 0
        self._inflight_lock = threading.Lock()
        self._inflight_responses = 0

        if load_addons_and_siblings:
            self.addon_statuses = enable_builtin_addons()
            self.module_errors = load_sibling_handlers(self.registry)

        self.registry.update(
            build_builtin_handlers(
                workspace_dir=self.workspace_dir,
                stop_event=self.stop_event,
                registry=self.registry,
                module_errors=self.module_errors,
            )
        )

    def start_tcp_server(self) -> int:
        """Bind TCP socket and start daemon accept loop. Returns actual bound port."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.requested_port))
        sock.listen(16)
        sock.settimeout(0.25)
        self._server_sock = sock
        self.bound_port = int(sock.getsockname()[1])

        thread = threading.Thread(
            target=self._accept_loop,
            name="blender-bridge-tcp",
            daemon=True,
        )
        thread.start()
        self._accept_thread = thread
        return self.bound_port

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while not self.stop_event.is_set():
            try:
                conn, _addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            client_thread = threading.Thread(
                target=self._handle_client,
                args=(conn,),
                name="blender-bridge-client",
                daemon=True,
            )
            client_thread.start()

    def _handle_client(self, conn: socket.socket) -> None:
        try:
            with conn:
                conn.settimeout(None)
                while not self.stop_event.is_set():
                    header = _recv_exact(conn, 4)
                    if header is None:
                        break
                    (frame_len,) = struct.unpack("<I", header)
                    if frame_len == 0 or frame_len > MAX_FRAME_BYTES:
                        _send_frame(
                            conn,
                            _jsonrpc_error(
                                None,
                                -32600,
                                f"Invalid frame length {frame_len} (max {MAX_FRAME_BYTES}).",
                            ),
                        )
                        break
                    body = _recv_exact(conn, frame_len)
                    if body is None:
                        break

                    try:
                        req = json.loads(body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        _send_frame(
                            conn,
                            _jsonrpc_error(None, -32700, f"Parse error: {exc}"),
                        )
                        continue

                    if not isinstance(req, dict):
                        _send_frame(
                            conn,
                            _jsonrpc_error(None, -32600, "JSON-RPC payload must be an object."),
                        )
                        continue

                    req_id = req.get("id")
                    provided_token = req.get("token")
                    if provided_token is None and isinstance(req.get("params"), dict):
                        provided_token = req["params"].get("token")

                    if not isinstance(provided_token, str) or not hmac.compare_digest(
                        provided_token, self.token
                    ):
                        _send_frame(
                            conn,
                            _jsonrpc_error(
                                req_id, -32001, "Unauthorized: invalid bridge token."
                            ),
                        )
                        continue

                    method = req.get("method")
                    if not isinstance(method, str) or not method:
                        _send_frame(
                            conn,
                            _jsonrpc_error(req_id, -32600, "Invalid Request: missing 'method'."),
                        )
                        continue

                    params = req.get("params")
                    if params is not None and not isinstance(params, dict):
                        _send_frame(
                            conn,
                            _jsonrpc_error(req_id, -32602, "Invalid params: expected object."),
                        )
                        continue

                    reply_event = threading.Event()
                    reply_box: dict[str, Any] = {}
                    with self._inflight_lock:
                        self._inflight_responses += 1
                    try:
                        self.request_queue.put((req, reply_event, reply_box))

                        while not reply_event.wait(timeout=0.1):
                            if self.stop_event.is_set() and not reply_event.is_set():
                                reply_box.setdefault(
                                    "response",
                                    _jsonrpc_error(req_id, -32000, "Bridge shutting down."),
                                )
                                break

                        _send_frame(conn, reply_box["response"])
                    finally:
                        with self._inflight_lock:
                            self._inflight_responses = max(0, self._inflight_responses - 1)
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError):
            pass

    def dispatch_one(self, req: dict[str, Any]) -> dict[str, Any]:
        """Execute a single validated JSON-RPC request on the calling (main) thread."""
        req_id = req.get("id")
        method = req["method"]
        params = req.get("params") or {}

        handler = self.registry.get(method)
        if handler is None:
            return _jsonrpc_error(req_id, -32601, f"Method not found: '{method}'.")

        try:
            result = handler(params)
            return _jsonrpc_result(req_id, result)
        except Exception as exc:
            return _jsonrpc_error(
                req_id,
                -32000,
                str(exc),
                data={
                    "error_type": type(exc).__name__,
                    "traceback": traceback.format_exc(),
                },
            )

    def _process_item(
        self, item: tuple[dict[str, Any], threading.Event, dict[str, Any]]
    ) -> None:
        req, reply_event, reply_box = item
        try:
            reply_box["response"] = self.dispatch_one(req)
        finally:
            reply_event.set()

    def drain_once(self) -> int:
        """Drain all queued requests without blocking (for GUI ``bpy.app.timers``)."""
        processed = 0
        while True:
            try:
                item = self.request_queue.get_nowait()
            except queue.Empty:
                break
            self._process_item(item)
            processed += 1
        return processed

    def run_background_pump(self) -> None:
        """Block the main thread in ``bpy.app.background`` mode pumping requests."""
        while not self.stop_event.is_set():
            try:
                item = self.request_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            self._process_item(item)
        self.drain_once()

    def close(self) -> None:
        self.stop_event.set()
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            with self._inflight_lock:
                if self._inflight_responses <= 0:
                    break
            time.sleep(0.005)
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
            self._server_sock = None


def main(argv: list[str] | None = None) -> None:
    b = _require_bpy()
    args = parse_bridge_args(argv)
    token = os.environ.get("BLENDER_BRIDGE_TOKEN", "")
    workspace_dir = Path(args.workspace).resolve()
    workspace_dir.mkdir(parents=True, exist_ok=True)

    server = BlenderBridgeServer(
        host=args.host,
        port=args.port,
        workspace_dir=workspace_dir,
        token=token,
        load_addons_and_siblings=True,
    )
    if not args.keep_default_scene:
        server.registry["clear_scene"]({})
    actual_port = server.start_tcp_server()

    ready_payload = {
        "port": actual_port,
        "pid": os.getpid(),
        "blender_version": list(b.app.version),
    }
    print(f"BRIDGE_READY {json.dumps(ready_payload)}", flush=True)

    if b.app.background:
        try:
            server.run_background_pump()
        finally:
            server.close()
    else:
        def _timer_pump() -> float | None:
            server.drain_once()
            if server.stop_event.is_set():
                server.close()
                return None
            return 0.02

        b.app.timers.register(_timer_pump, first_interval=0.02, persistent=True)


if __name__ == "__main__":
    main()
