"""Loading agent-authored code: a syntax gate, a static sandbox check, an exec.

The agent writes a whole Python file each iteration. Three things stand between
that text and the evaluator:

1. ``compile()`` -- a syntax gate, so a malformed proposal costs one cheap
   parse instead of a backtest.
2. :func:`static_safety_check` -- an AST walk that refuses a candidate which
   could reach outside its own arithmetic: file access, imports beyond a
   numeric allowlist, ``eval``/``exec``, subprocess, environment, network,
   dunder attribute access. A candidate that can call ``open()`` can read the
   holdout file, and then no amount of process separation matters.
3. ``exec`` into a fresh namespace with no ``__file__`` and no inherited
   globals, so the module cannot locate itself on disk.

This is a static check, not a security sandbox. It is sized for the actual
threat -- an optimiser that will take any available shortcut to a higher
number -- not for a hostile author with a Python exploit. The process
boundary in :mod:`fenced_loop.holdout_runner` is what makes the failure of any
single check non-catastrophic.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Sequence

ALLOWED_IMPORTS = frozenset({"math", "numpy", "np", "statistics"})

FORBIDDEN_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "input",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "memoryview", "breakpoint",
})

FORBIDDEN_MODULE_PREFIXES = (
    "os", "sys", "io", "subprocess", "socket", "shutil", "pathlib",
    "importlib", "urllib", "requests", "http", "ctypes", "pickle",
    "builtins", "tempfile", "glob", "inspect", "gc", "multiprocessing",
    "threading", "asyncio", "pandas",
)

REQUIRED_CALLABLES = ("check_entry", "compute_bracket")


class ProgramError(ValueError):
    """Raised when candidate source fails the syntax gate or the safety check."""


@dataclass(frozen=True)
class SafetyReport:
    ok: bool
    violations: tuple[str, ...] = ()

    def raise_if_bad(self) -> None:
        if not self.ok:
            raise ProgramError("; ".join(self.violations))


def static_safety_check(source: str) -> SafetyReport:
    """AST walk. Returns every violation found, not just the first."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return SafetyReport(False, (f"syntax_error: {exc}",))

    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULE_PREFIXES or root not in ALLOWED_IMPORTS:
                    violations.append(f"forbidden_import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if node.level or root in FORBIDDEN_MODULE_PREFIXES or root not in ALLOWED_IMPORTS:
                violations.append(f"forbidden_import: {node.module or '.'}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in FORBIDDEN_NAMES:
                violations.append(f"forbidden_name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                violations.append(f"forbidden_dunder_access: {node.attr}")

    if not violations:
        names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        missing = [c for c in REQUIRED_CALLABLES if c not in names]
        if missing:
            violations.append(f"missing_callable: {', '.join(missing)}")

    return SafetyReport(not violations, tuple(violations))


def load_program(source: str, name: str = "candidate") -> SimpleNamespace:
    """Compile, safety-check and exec candidate source into an isolated namespace."""
    report = static_safety_check(source)
    report.raise_if_bad()

    code = compile(source, f"<{name}>", "exec")
    namespace: dict[str, Any] = {"__name__": name, "__builtins__": _safe_builtins()}
    exec(code, namespace)  # noqa: S102 - the whole point; guarded above
    namespace.pop("__builtins__", None)
    program = SimpleNamespace(**namespace)
    program._source = source
    return program


def _safe_builtins() -> dict[str, Any]:
    """A minimal builtins mapping: arithmetic and control flow, nothing else."""
    allowed = (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
        "float", "int", "len", "list", "map", "max", "min", "pow", "range",
        "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple",
        "zip", "True", "False", "None", "print", "isinstance", "ValueError",
        "TypeError", "ZeroDivisionError", "Exception",
    )
    import builtins as _b
    return {k: getattr(_b, k) for k in allowed if hasattr(_b, k)}


def param(program: Any, name: str, default: Any) -> Any:
    """Read a candidate parameter with a fallback, so a deleted knob is not a crash."""
    return getattr(program, name, default)


def describe_params(program: Any, names: Sequence[str]) -> dict[str, Any]:
    return {n: param(program, n, None) for n in names}
