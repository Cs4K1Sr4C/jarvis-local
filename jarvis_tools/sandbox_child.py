"""Child-process runner for forged Python tools.

This file is executed as a script in a separate interpreter started with
``-I`` (isolated: no site-packages path tricks, no environment influence) and
is also imported by the parent for :func:`check_code`. It must therefore stay
self-contained and standard-library only.

Layers of containment, outermost first:

1. a separate process with an empty environment and a throw-away working
   directory, killed on timeout by the parent;
2. POSIX resource limits: CPU seconds, address space, no child processes,
   few file descriptors, no file writes (not available on Windows — there
   the process boundary and the timeout are the only OS-level limits);
3. a static check of the code (:func:`check_code`): only allow-listed
   imports, no underscore-prefixed attribute access (which blocks the usual
   ``().__class__.__subclasses__()`` escapes), no dangerous builtins;
4. execution with a reduced ``__builtins__`` and an allow-listed importer.

This is defence in depth, not a proof of confinement: in-language Python
sandboxes have a history of escapes. That is why publishing a Python tool
always requires a human to approve the exact code.
"""

import ast
import json
import sys

ALLOWED_MODULES = frozenset({
    "math", "cmath", "json", "re", "datetime", "statistics", "itertools", "functools",
    "collections", "string", "decimal", "fractions", "random", "textwrap", "unicodedata",
    "base64", "hashlib", "uuid", "operator", "bisect", "heapq", "calendar", "difflib", "html",
})

FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "open", "input", "breakpoint", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "dir", "memoryview", "help", "exit", "quit", "type", "object",
    "super", "classmethod", "staticmethod", "property",
})

MAX_OUTPUT_BYTES = 256 * 1024

_SAFE_BUILTINS = (
    "abs", "all", "any", "bool", "bytes", "chr", "dict", "divmod", "enumerate", "filter", "float",
    "frozenset", "hash", "hex", "int", "isinstance", "iter", "len", "list", "map", "max",
    "min", "next", "oct", "ord", "pow", "print", "range", "repr", "reversed", "round", "set",
    "slice", "sorted", "str", "sum", "tuple", "zip",
    "ArithmeticError", "Exception", "IndexError", "KeyError", "LookupError", "RuntimeError",
    "StopIteration", "TypeError", "ValueError", "ZeroDivisionError",
)


def check_code(code: str) -> list:
    """Return a list of policy violations in ``code`` (empty when acceptable)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error on line {exc.lineno}: {exc.msg}"]
    problems = []
    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    problems.append(f"line {line}: import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "").split(".")[0] not in ALLOWED_MODULES:
                problems.append(f"line {line}: import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            problems.append(f"line {line}: access to private attribute '{node.attr}' is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr in ("format", "format_map"):
            # "{0.__class__}".format(x) reaches private attributes without any
            # Attribute node; f-strings are checked by this walk, so use those.
            problems.append(f"line {line}: str.{node.attr} is not allowed (use an f-string)")
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            problems.append(f"line {line}: use of '{node.id}' is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append(f"line {line}: global/nonlocal statements are not allowed")
        elif isinstance(node, ast.ClassDef):
            problems.append(f"line {line}: class definitions are not allowed")
        elif isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)):
            problems.append(f"line {line}: async code is not allowed")
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"]
    if len(functions) != 1:
        problems.append("the code must define exactly one top-level function `run(args)`")
    elif len(functions[0].args.args) != 1 or functions[0].args.vararg or functions[0].args.kwarg:
        problems.append("`run` must take exactly one parameter (the arguments dict)")
    return problems


def _apply_limits(cpu_seconds: int, memory_mb: int) -> None:
    try:
        import resource
    except ImportError:  # Windows: only the parent's timeout applies
        return
    limits = [
        (resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1)),
        (resource.RLIMIT_AS, (memory_mb * 1024 * 1024,) * 2),
        (resource.RLIMIT_FSIZE, (0, 0)),
        (resource.RLIMIT_NOFILE, (16, 16)),
        (resource.RLIMIT_CORE, (0, 0)),
    ]
    if hasattr(resource, "RLIMIT_NPROC"):
        limits.append((resource.RLIMIT_NPROC, (0, 0)))
    for which, value in limits:
        try:
            resource.setrlimit(which, value)
        except (ValueError, OSError):
            pass  # a stricter limit is already in force


def _restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name.split(".")[0] not in ALLOWED_MODULES:
        raise ImportError(f"import of '{name}' is not allowed in a sandboxed tool")
    return __import__(name, globals, locals, fromlist, level)


def main() -> None:
    payload = json.loads(sys.stdin.read())
    out = sys.stdout
    sys.stdout = sys.stderr  # prints from tool code must not corrupt the result channel
    try:
        problems = check_code(payload["code"])
        if problems:
            raise PermissionError("; ".join(problems))
        import builtins

        # Import everything the tool may need *before* the limits apply; the
        # restricted importer below then only hands out already-vetted names.
        safe = {name: getattr(builtins, name) for name in _SAFE_BUILTINS}
        safe["__import__"] = _restricted_import
        code = compile(payload["code"], "<forged-tool>", "exec")
        _apply_limits(int(payload.get("cpu_seconds", 5)), int(payload.get("memory_mb", 256)))
        scope = {"__builtins__": safe, "__name__": "forged_tool"}
        exec(code, scope)  # noqa: S102 - vetted by check_code, confined by the layers above
        value = scope["run"](payload.get("args") or {})
        body = json.dumps({"ok": True, "output": value}, default=str)
        if len(body.encode("utf-8")) > MAX_OUTPUT_BYTES:
            raise ValueError(f"tool output exceeds {MAX_OUTPUT_BYTES} bytes")
    except MemoryError:
        body = json.dumps({"ok": False, "error": "memory limit exceeded"})
    except BaseException as exc:  # report everything, including SystemExit raised by tool code
        body = json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    out.write(body)
    out.flush()


if __name__ == "__main__":
    main()
