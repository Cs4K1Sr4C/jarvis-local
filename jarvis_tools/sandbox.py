"""Parent side of the Python tool sandbox: spawn, feed, time-box, collect."""

import asyncio
import json
import os
import shutil
import sys
import tempfile
from typing import Any, Optional

from jarvis_core.errors import ToolExecutionError
from jarvis_tools import sandbox_child
from jarvis_tools.sandbox_child import check_code  # noqa: F401  (re-exported)

_CHILD = os.path.abspath(sandbox_child.__file__)


def sandbox_interpreter(configured: Optional[str] = None) -> Optional[str]:
    """Path of the interpreter to run sandboxed tools with, or None if there is none."""
    if configured:
        return configured if (os.path.isfile(configured) or shutil.which(configured)) else None
    if getattr(sys, "frozen", False):
        return None  # sys.executable is the packaged app, not Python
    return sys.executable


async def run_sandboxed(
    code: str,
    args: dict,
    *,
    cpu_seconds: int = 5,
    memory_mb: int = 256,
    timeout_s: float = 10.0,
    interpreter: Optional[str] = None,
) -> Any:
    """Run ``run(args)`` from ``code`` in an isolated child process and return its result."""
    python = sandbox_interpreter(interpreter)
    if python is None:
        raise ToolExecutionError(
            "Python tools need a Python interpreter; set tools.sandbox_python in the configuration"
        )
    payload = json.dumps({"code": code, "args": args, "cpu_seconds": cpu_seconds, "memory_mb": memory_mb})
    workdir = tempfile.mkdtemp(prefix="jarvis-sandbox-")
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            python, "-I", "-S", "-B", _CHILD,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            cwd=workdir, env={}, start_new_session=(os.name == "posix"),
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(payload.encode("utf-8")), timeout=timeout_s)
        except asyncio.TimeoutError:
            raise ToolExecutionError(f"sandboxed tool exceeded {timeout_s:.0f}s and was terminated") from None
        if not stdout:
            detail = stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
            raise ToolExecutionError(
                f"sandboxed tool was terminated (exit code {process.returncode}): {detail[0][:200]}"
            )
        try:
            result = json.loads(stdout.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ToolExecutionError("sandboxed tool produced an unreadable result") from exc
        if not result.get("ok"):
            raise ToolExecutionError(str(result.get("error") or "sandboxed tool failed"))
        return result.get("output")
    finally:
        if process is not None and process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
        shutil.rmtree(workdir, ignore_errors=True)
