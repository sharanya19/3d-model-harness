"""Comprehensive pytest suite for the Blender AST/runtime sandbox and bridge framing."""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
import types
from pathlib import Path
from unittest import mock

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

import blender_bridge.bridge as bridge_mod  # noqa: E402
from blender_bridge.bridge import BlenderBridgeServer, parse_bridge_args  # noqa: E402
from blender_bridge.sandbox import (  # noqa: E402
    SandboxViolation,
    exec_sandboxed_bpy,
    validate_ast,
)


def test_allows_clean_math_and_itertools_script(tmp_path: Path) -> None:
    code = """
import math
from itertools import product

pts = [(math.cos(a), math.sin(a), z) for a, z in product([0.0, math.pi / 2], [0.0, 1.0])]
label = "mesh_{}".format(len(pts))
f_label = f"{label}_{round(pts[0][0], 2)}"
print(f_label)
"""
    validate_ast(code)
    res = exec_sandboxed_bpy(code, tmp_path, timeout_s=5.0)
    assert res["ok"] is True
    assert res["stdout"].strip() == "mesh_4_1.0"
    assert res["stderr"] == ""


def test_allows_clean_mocked_bpy_bmesh_mathutils_script(tmp_path: Path) -> None:
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.ops = types.SimpleNamespace(
        mesh=types.SimpleNamespace(primitive_cube_add=lambda **kw: {"FINISHED"})
    )
    fake_bmesh = types.ModuleType("bmesh")
    fake_bmesh.new = lambda: types.SimpleNamespace(free=lambda: None)
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda xyz: tuple(float(v) for v in xyz)

    code = """
import bpy
import bmesh
from mathutils import Vector

v = Vector((1, 2, 3))
bm = bmesh.new()
bpy.ops.mesh.primitive_cube_add(size=1.0, location=v)
bm.free()
print("ok", v)
"""
    with mock.patch.dict(
        sys.modules,
        {"bpy": fake_bpy, "bmesh": fake_bmesh, "mathutils": fake_mathutils},
    ):
        res = exec_sandboxed_bpy(code, tmp_path, timeout_s=5.0)
    assert res["ok"] is True
    assert "ok (1.0, 2.0, 3.0)" in res["stdout"]


def test_safe_rng_and_safe_path_helpers(tmp_path: Path) -> None:
    code = """
rng.seed(123)
val = rng.randint(1, 100)
p = safe_path("exports/asset.glb")
print(val, p)
"""
    res = exec_sandboxed_bpy(code, tmp_path, timeout_s=5.0)
    assert res["ok"] is True
    expected_path = str((tmp_path / "exports" / "asset.glb").resolve())
    assert expected_path in res["stdout"]

    for escape_code in (
        'safe_path("../outside.txt")',
        'safe_path("C:/Windows/System32/cmd.exe")',
    ):
        esc_res = exec_sandboxed_bpy(escape_code, tmp_path, timeout_s=5.0)
        assert esc_res["ok"] is False
        assert esc_res["error_type"] == "SandboxViolation"


@pytest.mark.parametrize(
    "blocked_code",
    [
        "().__class__.__base__.__subclasses__()",
        'getattr((), "_" + "_class__")',
        'setattr((), "x", 1)',
        "import os",
        "from os import path",
        "import os.path",
        "import sys",
        "import subprocess",
        "import socket",
        "import pathlib",
        "import shutil",
        "import ctypes",
        "import importlib",
        "import builtins",
        "import inspect",
        "import io",
        "import pickle",
        "import gc",
        "import threading",
        "import random; random._os",
        'open("secret.txt", "w")',
        'eval("1 + 1")',
        'exec("x = 1")',
        'compile("x = 1", "<x>", "exec")',
        '__import__("os")',
        "globals()",
        "locals()",
        "vars()",
        "dir()",
        "type(1)",
        "object()",
        'memoryview(b"abc")',
        'bpy.ops.wm.url_open(url="https://example.com")',
        "bpy.ops.wm.quit_blender()",
        'bpy.ops.preferences.addon_enable(module="evil")',
        'bpy.ops.script.python_file_run(filepath="evil.py")',
        "bpy.app.handlers.frame_change_post.append(lambda s: None)",
        'bpy.app.driver_namespace["x"] = 1',
        'bpy.ops.wm.open_mainfile(filepath="a.blend")',
        'bpy.ops.wm.save_as_mainfile(filepath="b.blend")',
        'wm = bpy.ops.wm; wm.url_open(url="https://example.com")',
        'from bpy.ops.wm import url_open; url_open(url="https://example.com")',
        '"{0.__class__}".format(())',
        'f = "{0.__class__}".format; f(())',
        "from math import *",
        "__builtins__",
    ],
)
def test_blocks_sandbox_escape_vectors(blocked_code: str, tmp_path: Path) -> None:
    with pytest.raises(SandboxViolation):
        validate_ast(blocked_code)

    res = exec_sandboxed_bpy(blocked_code, tmp_path, timeout_s=2.0)
    assert res["ok"] is False
    assert res["error_type"] == "SandboxViolation"


def test_aborts_infinite_loop_with_timeout(tmp_path: Path) -> None:
    code = """
try:
    while True:
        pass
except Exception:
    pass
"""
    res = exec_sandboxed_bpy(code, tmp_path, timeout_s=0.15)
    assert res["ok"] is False
    assert res["error_type"] == "TimeoutError"
    assert "timeout" in res["message"].lower()


def test_aborts_tight_comprehension_with_timeout(tmp_path: Path) -> None:
    code = "[i for i in range(10**9)]"
    res = exec_sandboxed_bpy(code, tmp_path, timeout_s=0.15)
    assert res["ok"] is False
    assert res["error_type"] == "TimeoutError"


def test_structured_syntax_and_runtime_errors(tmp_path: Path) -> None:
    syn_res = exec_sandboxed_bpy("def broken(:\n    pass\n", tmp_path, timeout_s=2.0)
    assert syn_res["ok"] is False
    assert syn_res["error_type"] == "SyntaxError"
    assert syn_res["line"] == 1
    assert syn_res["traceback"]

    rt_res = exec_sandboxed_bpy("x = 1\ny = x / 0\n", tmp_path, timeout_s=2.0)
    assert rt_res["ok"] is False
    assert rt_res["error_type"] == "ZeroDivisionError"
    assert rt_res["line"] == 2
    assert "division by zero" in rt_res["message"]


def _rpc_call(
    sock: socket.socket, payload: dict[str, object]
) -> dict[str, object]:
    raw = json.dumps(payload).encode("utf-8")
    sock.sendall(struct.pack("<I", len(raw)) + raw)
    header = b""
    while len(header) < 4:
        chunk = sock.recv(4 - len(header))
        assert chunk, "Unexpected EOF reading frame header"
        header += chunk
    (length,) = struct.unpack("<I", header)
    body = b""
    while len(body) < length:
        chunk = sock.recv(length - len(body))
        assert chunk, "Unexpected EOF reading frame body"
        body += chunk
    return json.loads(body.decode("utf-8"))


def test_bridge_tcp_token_auth_and_exec_bpy(tmp_path: Path) -> None:
    server = BlenderBridgeServer(
        host="127.0.0.1",
        port=0,
        workspace_dir=tmp_path,
        token="secret-token-123",
        load_addons_and_siblings=False,
    )
    port = server.start_tcp_server()
    pump_thread = threading.Thread(target=server.run_background_pump, daemon=True)
    pump_thread.start()

    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as sock:
            bad_resp = _rpc_call(
                sock,
                {"jsonrpc": "2.0", "id": "1", "method": "ping", "params": {}, "token": "wrong"},
            )
            assert bad_resp["error"]["code"] == -32001

            ping_resp = _rpc_call(
                sock,
                {
                    "jsonrpc": "2.0",
                    "id": "2",
                    "method": "ping",
                    "params": {},
                    "token": "secret-token-123",
                },
            )
            assert ping_resp["result"]["ok"] is True

            exec_ok = _rpc_call(
                sock,
                {
                    "jsonrpc": "2.0",
                    "id": "3",
                    "method": "exec_bpy",
                    "params": {"code": "import math\nprint(round(math.pi, 3))"},
                    "token": "secret-token-123",
                },
            )
            assert exec_ok["result"]["ok"] is True
            assert exec_ok["result"]["stdout"].strip() == "3.142"

            exec_bad = _rpc_call(
                sock,
                {
                    "jsonrpc": "2.0",
                    "id": "4",
                    "method": "exec_bpy",
                    "params": {"code": "import os"},
                    "token": "secret-token-123",
                },
            )
            assert exec_bad["result"]["ok"] is False
            assert exec_bad["result"]["error_type"] == "SandboxViolation"

            shut_resp = _rpc_call(
                sock,
                {
                    "jsonrpc": "2.0",
                    "id": "5",
                    "method": "shutdown",
                    "params": {},
                    "token": "secret-token-123",
                },
            )
            assert shut_resp["result"]["shutting_down"] is True
    finally:
        server.close()
        pump_thread.join(timeout=2.0)


def test_prepopulated_sandbox_globals_without_imports(tmp_path: Path) -> None:
    fake_bpy = types.ModuleType("bpy")
    fake_bpy.ops = types.SimpleNamespace(
        mesh=types.SimpleNamespace(primitive_cube_add=lambda **kw: {"FINISHED"})
    )
    fake_bmesh = types.ModuleType("bmesh")
    fake_bmesh.new = lambda: types.SimpleNamespace(free=lambda: None)
    fake_mathutils = types.ModuleType("mathutils")
    fake_mathutils.Vector = lambda xyz: tuple(float(v) for v in xyz)

    code = """
v = mathutils.Vector((1, 2, 3))
bm = bmesh.new()
bpy.ops.mesh.primitive_cube_add(size=round(math.pi, 2), location=v)
bm.free()
print("prepopulated", v[0], round(math.pi, 2))
"""
    with mock.patch.dict(
        sys.modules,
        {"bpy": fake_bpy, "bmesh": fake_bmesh, "mathutils": fake_mathutils},
    ):
        res = exec_sandboxed_bpy(code, tmp_path, timeout_s=5.0)

    assert res["ok"] is True
    assert "prepopulated 1.0 3.14" in res["stdout"]


def test_bridge_clear_scene_and_keep_default_scene_flag(tmp_path: Path) -> None:
    args_default = parse_bridge_args(["--", "--host", "127.0.0.1", "--port", "0"])
    assert args_default.keep_default_scene is False

    args_keep = parse_bridge_args(["--", "--keep-default-scene"])
    assert args_keep.keep_default_scene is True

    objects = [types.SimpleNamespace(name=n) for n in ("Cube", "Light", "Camera")]
    purged_calls: list[tuple[bool, bool, bool]] = []

    class FakeObjects(list):
        def remove(self, obj, do_unlink=True):  # type: ignore[override]
            super().remove(obj)

    fake_data = types.SimpleNamespace(
        objects=FakeObjects(objects),
        orphans_purge=lambda do_local_ids=True, do_linked_ids=True, do_recursive=True: purged_calls.append(
            (do_local_ids, do_linked_ids, do_recursive)
        ),
    )
    fake_bpy = types.SimpleNamespace(data=fake_data)

    server = BlenderBridgeServer(
        host="127.0.0.1",
        port=0,
        workspace_dir=tmp_path,
        token="tok",
        load_addons_and_siblings=False,
    )
    with mock.patch.object(bridge_mod, "bpy", fake_bpy):
        res = server.registry["clear_scene"]({})

    assert res == {"cleared_objects": 3, "remaining_objects": 0}
    assert len(fake_data.objects) == 0
    assert purged_calls == [(True, True, True)]
