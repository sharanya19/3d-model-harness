"""Defense-in-depth AST and runtime sandbox for Tier-2 ``exec_bpy`` scripts."""

from __future__ import annotations

import ast
import contextlib
import importlib
import io
import math
import random
import string
import sys
import time
import traceback
from pathlib import Path
from typing import Any


class SandboxViolation(Exception):
    """Raised when untrusted ``bpy`` code violates AST or runtime sandbox policy."""

    def __init__(self, message: str, lineno: int | None = None) -> None:
        super().__init__(message)
        self.lineno = lineno


class _SandboxTimeout(BaseException):
    """Internal timeout signal inheriting from BaseException so user code cannot catch it."""

    def __init__(self, message: str, lineno: int | None = None) -> None:
        super().__init__(message)
        self.lineno = lineno


ALLOWED_MODULES: frozenset[str] = frozenset(
    {"bpy", "bmesh", "mathutils", "math", "itertools"}
)

BANNED_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "vars",
        "dir",
        "globals",
        "locals",
        "breakpoint",
        "input",
        "memoryview",
        "type",
        "object",
        "classmethod",
        "staticmethod",
        "property",
        "super",
        "exit",
        "quit",
        "help",
        "copyright",
        "credits",
        "license",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__package__",
        "__file__",
        "__doc__",
        "__name__",
        "__cached__",
    }
)

BLOCKED_BPY_PREFIXES: tuple[str, ...] = (
    "bpy.ops.wm.url_open",
    "bpy.ops.wm.quit_blender",
    "bpy.ops.wm.open_mainfile",
    "bpy.ops.wm.save_as_mainfile",
    "bpy.ops.preferences",
    "bpy.ops.script",
    "bpy.app.handlers",
    "bpy.app.driver_namespace",
)

_FORMATTER = string.Formatter()


def _is_blocked_bpy_path(dotted_path: str) -> bool:
    for prefix in BLOCKED_BPY_PREFIXES:
        if dotted_path == prefix or dotted_path.startswith(prefix + "."):
            return True
    return False


class _AstValidator(ast.NodeVisitor):
    """AST visitor enforcing strict allowlist, attribute, identifier, and bpy-path rules."""

    def __init__(self) -> None:
        self._aliases: dict[str, str] = {}

    def _resolve_dotted_path(self, node: ast.AST) -> str | None:
        parts: list[str] = []
        cur: ast.AST = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            root = self._aliases.get(cur.id, cur.id)
            parts.append(root)
            return ".".join(reversed(parts))
        return None

    def _check_identifier(self, name: str, lineno: int | None) -> None:
        if name.startswith("__") or name in BANNED_NAMES:
            raise SandboxViolation(
                f"Use of forbidden identifier '{name}' is not allowed.",
                lineno=lineno,
            )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            top = alias.name.split(".")[0]
            if top not in ALLOWED_MODULES:
                raise SandboxViolation(
                    f"Import of module '{alias.name}' is not allowed. "
                    f"Allowed modules: {sorted(ALLOWED_MODULES)}.",
                    lineno=node.lineno,
                )
            if any(part.startswith("_") for part in alias.name.split(".")):
                raise SandboxViolation(
                    f"Import of private module path '{alias.name}' is forbidden.",
                    lineno=node.lineno,
                )
            if _is_blocked_bpy_path(alias.name):
                raise SandboxViolation(
                    f"Import of blocked bpy path '{alias.name}' is forbidden.",
                    lineno=node.lineno,
                )
            bound = alias.asname or top
            self._check_identifier(bound, node.lineno)
            self._aliases[bound] = alias.name if alias.asname else top

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level != 0 or not node.module:
            raise SandboxViolation(
                "Relative imports are not allowed in sandboxed code.",
                lineno=node.lineno,
            )
        top = node.module.split(".")[0]
        if top not in ALLOWED_MODULES:
            raise SandboxViolation(
                f"Import from module '{node.module}' is not allowed. "
                f"Allowed modules: {sorted(ALLOWED_MODULES)}.",
                lineno=node.lineno,
            )
        if any(part.startswith("_") for part in node.module.split(".")):
            raise SandboxViolation(
                f"Import from private module path '{node.module}' is forbidden.",
                lineno=node.lineno,
            )
        if _is_blocked_bpy_path(node.module):
            raise SandboxViolation(
                f"Import from blocked bpy path '{node.module}' is forbidden.",
                lineno=node.lineno,
            )
        for alias in node.names:
            if alias.name == "*":
                raise SandboxViolation(
                    "Wildcard imports ('from ... import *') are not allowed.",
                    lineno=node.lineno,
                )
            if alias.name.startswith("_"):
                raise SandboxViolation(
                    f"Import of private attribute '{alias.name}' is forbidden.",
                    lineno=node.lineno,
                )
            full_path = f"{node.module}.{alias.name}"
            if _is_blocked_bpy_path(full_path):
                raise SandboxViolation(
                    f"Import of blocked bpy path '{full_path}' is forbidden.",
                    lineno=node.lineno,
                )
            bound = alias.asname or alias.name
            self._check_identifier(bound, node.lineno)
            self._aliases[bound] = full_path

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            raise SandboxViolation(
                f"Access to private or dunder attribute '.{node.attr}' is forbidden.",
                lineno=node.lineno,
            )
        if node.attr in ("format", "format_map"):
            raise SandboxViolation(
                f"Standalone or dynamic '.{node.attr}' attribute access is forbidden.",
                lineno=node.lineno,
            )
        dotted = self._resolve_dotted_path(node)
        if dotted and _is_blocked_bpy_path(dotted):
            raise SandboxViolation(
                f"Access to dangerous bpy path '{dotted}' is forbidden.",
                lineno=node.lineno,
            )
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self._check_identifier(node.id, node.lineno)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_identifier(node.name, node.lineno)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_identifier(node.name, node.lineno)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._check_identifier(node.name, node.lineno)
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        self._check_identifier(node.arg, getattr(node, "lineno", None))
        self.generic_visit(node)

    def visit_Global(self, node: ast.Global) -> None:
        for name in node.names:
            self._check_identifier(name, node.lineno)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        for name in node.names:
            self._check_identifier(name, node.lineno)

    def visit_keyword(self, node: ast.keyword) -> None:
        if node.arg is not None and node.arg.startswith("__"):
            raise SandboxViolation(
                f"Forbidden dunder keyword argument '{node.arg}'.",
                lineno=getattr(node, "lineno", None),
            )
        self.generic_visit(node)

    def visit_MatchClass(self, node: ast.MatchClass) -> None:
        for attr in node.kwd_attrs:
            if attr.startswith("_"):
                raise SandboxViolation(
                    f"Forbidden private match attribute '{attr}'.",
                    lineno=node.lineno,
                )
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        rhs_path = self._resolve_dotted_path(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                if rhs_path:
                    self._aliases[target.id] = rhs_path
                else:
                    self._aliases.pop(target.id, None)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Attribute) and node.func.attr in (
            "format",
            "format_map",
        ):
            target = node.func.value
            if isinstance(target, ast.Constant) and isinstance(target.value, str):
                try:
                    for _, field_name, _, _ in _FORMATTER.parse(target.value):
                        if field_name and (
                            "." in field_name
                            or "[" in field_name
                            or field_name.startswith("_")
                        ):
                            raise SandboxViolation(
                                f"Attribute/index traversal in format string '{field_name}' is forbidden.",
                                lineno=node.lineno,
                            )
                except ValueError as exc:
                    raise SandboxViolation(
                        f"Invalid format string: {exc}",
                        lineno=node.lineno,
                    ) from exc
                # Safe literal .format(...): validate receiver and arguments without tripping visit_Attribute on .format
                self.visit(target)
                for arg in node.args:
                    self.visit(arg)
                for kw in node.keywords:
                    self.visit(kw)
                return
            raise SandboxViolation(
                f"Calling '.{node.func.attr}()' on non-literal strings is forbidden.",
                lineno=node.lineno,
            )
        self.generic_visit(node)


def validate_ast(code: str) -> ast.Module:
    """Parse and validate Python source against the Tier-2 ``exec_bpy`` sandbox policy.

    Raises:
        SyntaxError: If ``code`` cannot be parsed.
        SandboxViolation: If any forbidden import, attribute, identifier, or ``bpy`` path is found.
    """
    tree = ast.parse(code, filename="<exec_bpy>", mode="exec")
    _AstValidator().visit(tree)
    return tree


class SafeRng:
    """Restricted PRNG wrapper exposing ``random.Random`` methods without exposing ``random``."""

    __slots__ = ("_inner",)

    def __init__(self, seed: int | float | str | None = 42) -> None:
        self._inner = random.Random(seed)

    def __call__(self, seed: int | float | str | None = None) -> SafeRng:
        return SafeRng(seed)

    def seed(self, a: int | float | str | None = None) -> None:
        self._inner.seed(a)

    def random(self) -> float:
        return self._inner.random()

    def uniform(self, a: float, b: float) -> float:
        return self._inner.uniform(a, b)

    def randint(self, a: int, b: int) -> int:
        return self._inner.randint(a, b)

    def randrange(self, start: int, stop: int | None = None, step: int = 1) -> int:
        return self._inner.randrange(start, stop, step)

    def choice(self, seq: Any) -> Any:
        return self._inner.choice(seq)

    def choices(self, population: Any, weights: Any = None, *, k: int = 1) -> list[Any]:
        return self._inner.choices(population, weights=weights, k=k)

    def sample(self, population: Any, k: int) -> list[Any]:
        return self._inner.sample(population, k)

    def shuffle(self, x: list[Any]) -> None:
        self._inner.shuffle(x)

    def gauss(self, mu: float = 0.0, sigma: float = 1.0) -> float:
        return self._inner.gauss(mu, sigma)

    def triangular(
        self, low: float = 0.0, high: float = 1.0, mode: float | None = None
    ) -> float:
        return self._inner.triangular(low, high, mode)


def _make_safe_import() -> Any:
    real_import = __import__

    def _safe_import(
        name: str,
        globals_: dict[str, Any] | None = None,
        locals_: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if level != 0:
            raise SandboxViolation("Relative imports are not allowed.")
        top = name.split(".")[0]
        if top not in ALLOWED_MODULES:
            raise SandboxViolation(f"Import of '{name}' is not allowed.")
        if any(part.startswith("_") for part in name.split(".")):
            raise SandboxViolation(f"Import of private module '{name}' is forbidden.")
        if _is_blocked_bpy_path(name):
            raise SandboxViolation(f"Import of blocked bpy path '{name}' is forbidden.")
        if fromlist:
            for item in fromlist:
                if item == "*" or item.startswith("_"):
                    raise SandboxViolation(
                        f"Import of '{item}' from '{name}' is forbidden."
                    )
                if _is_blocked_bpy_path(f"{name}.{item}"):
                    raise SandboxViolation(
                        f"Import of blocked bpy path '{name}.{item}' is forbidden."
                    )
        return real_import(name, globals_, locals_, fromlist, level)

    return _safe_import


def _make_safe_path(workspace_dir: Path) -> Any:
    root = Path(workspace_dir).resolve()

    def safe_path(rel: str) -> str:
        if not isinstance(rel, str) or not rel or "\x00" in rel:
            raise SandboxViolation(f"Invalid relative path: {rel!r}")
        candidate = (root / rel).resolve()
        if not candidate.is_relative_to(root):
            raise SandboxViolation(
                f"Path '{rel}' resolves outside workspace '{root}'."
            )
        return str(candidate)

    return safe_path


def _build_safe_builtins() -> dict[str, Any]:
    return {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "chr": chr,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "ord": ord,
        "pow": pow,
        "print": print,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
        "Exception": Exception,
        "ValueError": ValueError,
        "RuntimeError": RuntimeError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "IndexError": IndexError,
        "ZeroDivisionError": ZeroDivisionError,
        "StopIteration": StopIteration,
        "__import__": _make_safe_import(),
    }


def _extract_exec_lineno(exc: BaseException) -> int | None:
    tb = exc.__traceback__
    last_line: int | None = None
    while tb is not None:
        if tb.tb_frame.f_code.co_filename == "<exec_bpy>":
            last_line = tb.tb_lineno
        tb = tb.tb_next
    return last_line


def exec_sandboxed_bpy(
    code: str,
    workspace_dir: Path,
    timeout_s: float = 20.0,
) -> dict[str, Any]:
    """Validate and execute ``code`` inside a strict AST and runtime sandbox.

    Returns:
        ``{"ok": True, "stdout": ..., "stderr": ...}`` on success, or
        ``{"ok": False, "error_type": ..., "line": ..., "message": ..., "traceback": ...}`` on failure.
    """
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    try:
        tree = validate_ast(code)
        compiled = compile(tree, filename="<exec_bpy>", mode="exec")
    except SandboxViolation as exc:
        return {
            "ok": False,
            "error_type": "SandboxViolation",
            "line": exc.lineno,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "stdout": "",
            "stderr": "",
        }
    except SyntaxError as exc:
        return {
            "ok": False,
            "error_type": "SyntaxError",
            "line": exc.lineno,
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "stdout": "",
            "stderr": "",
        }

    exec_globals: dict[str, Any] = {
        "__builtins__": _build_safe_builtins(),
        "rng": SafeRng(42),
        "safe_path": _make_safe_path(workspace_dir),
        "math": math,
    }
    for _mod_name in ("bpy", "bmesh", "mathutils"):
        try:
            exec_globals[_mod_name] = importlib.import_module(_mod_name)
        except ImportError:
            pass

    deadline = time.monotonic() + max(0.001, float(timeout_s))
    step_count = 0

    def _trace_guard(frame: Any, event: str, arg: Any) -> Any:
        nonlocal step_count
        if event == "call" and frame.f_code.co_filename == "<exec_bpy>":
            frame.f_trace_opcodes = True
        step_count += 1
        if (step_count & 0x3F) == 0 or event == "line":
            if time.monotonic() >= deadline:
                raise _SandboxTimeout(
                    f"Execution exceeded sandbox timeout of {timeout_s:.2f}s.",
                    lineno=frame.f_lineno,
                )
        return _trace_guard

    prev_trace = sys.gettrace()
    try:
        with (
            contextlib.redirect_stdout(stdout_buf),
            contextlib.redirect_stderr(stderr_buf),
        ):
            sys.settrace(_trace_guard)
            exec(compiled, exec_globals, exec_globals)
    except _SandboxTimeout as exc:
        return {
            "ok": False,
            "error_type": "TimeoutError",
            "line": exc.lineno or _extract_exec_lineno(exc),
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error_type": type(exc).__name__,
            "line": getattr(exc, "lineno", None) or _extract_exec_lineno(exc),
            "message": str(exc),
            "traceback": traceback.format_exc(),
            "stdout": stdout_buf.getvalue(),
            "stderr": stderr_buf.getvalue(),
        }
    finally:
        sys.settrace(prev_trace)

    return {
        "ok": True,
        "stdout": stdout_buf.getvalue(),
        "stderr": stderr_buf.getvalue(),
    }
