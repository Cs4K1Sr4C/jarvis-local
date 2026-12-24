"""Start and stop local inference servers as child processes.

Off unless ``ai.allow_launch`` is set, and then only for executables on the
``ai.launchers`` allow-list. A launched server is bound to 127.0.0.1, gets a
minimal environment (no inherited secrets) and writes its output to a log
file the dashboard can show. This manages processes; it does not install
anything.
"""

import asyncio
import os
import shutil
import signal
import socket
import subprocess
import time
from typing import Dict, List, Optional

from jarvis_ai.contracts import AIError, RuntimeFailure
from jarvis_ai.providers import http
from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError

# How each backend is started for one model. {model} is the path or served name, {port} a free loopback port.
TEMPLATES = {
    "llama-cpp": ["llama-server", "-m", "{model}", "--host", "127.0.0.1", "--port", "{port}", "-ngl", "{gpu_layers}", "-c", "{context}"],
    "vllm": ["vllm", "serve", "{model}", "--host", "127.0.0.1", "--port", "{port}", "--served-model-name", "{name}"],
    "ollama": ["ollama", "serve"],
}
_ENV_KEEP = ("PATH", "HOME", "LD_LIBRARY_PATH", "CUDA_HOME", "CUDA_PATH", "SYSTEMROOT", "TMPDIR", "TEMP", "XDG_CACHE_HOME", "HF_HOME")


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class ManagedRuntimes:
    def __init__(self, config, home: str, obs):
        self.config, self._obs = config, obs
        self._logs = os.path.join(home, "runtime-logs")
        self._procs: Dict[str, dict] = {}

    def _check(self, argv: List[str], by_admin: bool) -> str:
        if not by_admin:
            raise PermissionDenied("only the operator may start or stop runtimes")
        if not self.config.allow_launch:
            raise PermissionDenied("starting runtimes is disabled (ai.allow_launch)")
        if not argv or os.path.basename(argv[0]) not in self.config.launchers:
            raise PermissionDenied(f"'{os.path.basename(argv[0]) if argv else ''}' is not an approved launcher")
        binary = argv[0] if os.path.isabs(argv[0]) else shutil.which(argv[0])
        if not binary or not os.path.isfile(binary):
            raise NotFound(f"launcher '{argv[0]}' is not installed")
        return binary

    def command(self, backend: str, manifest, *, port: int, extra: Optional[dict] = None) -> List[str]:
        template = TEMPLATES.get(backend)
        if template is None:
            raise SchemaValidationError(f"no launch template for backend '{backend}'; start it yourself and register its endpoint")
        values = {"model": manifest.files.get("path") or manifest.name, "name": manifest.runtime.get("served_name") or manifest.name,
                  "port": port, "gpu_layers": 999, "context": manifest.configuration.get("maxContextLength") or 4096}
        values.update(extra or {})
        return [part.format(**values) for part in template]

    async def start(self, name: str, argv: List[str], *, port: int, by_admin: bool, devices: Optional[List[str]] = None,
                    ready_path: str = "/v1/models", wait_s: float = 60.0) -> dict:
        if name in self._procs and self._procs[name]["process"].poll() is None:
            raise SchemaValidationError(f"runtime '{name}' is already running")
        binary = self._check(argv, by_admin)
        os.makedirs(self._logs, exist_ok=True)
        log_path = os.path.join(self._logs, f"{name}.log")
        env = {k: os.environ[k] for k in _ENV_KEEP if k in os.environ}
        if devices:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        log = open(log_path, "ab")
        process = subprocess.Popen([binary] + argv[1:], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,  # noqa: S603
                                   env=env, start_new_session=(os.name == "posix"))
        log.close()
        endpoint = f"http://127.0.0.1:{port}"
        entry = {"process": process, "argv": [os.path.basename(binary)] + argv[1:], "endpoint": endpoint, "log": log_path,
                 "started": time.time(), "port": port, "devices": devices or []}
        self._procs[name] = entry
        self._obs.emit("ai.runtime.started", {"runtime": name, "endpoint": endpoint, "pid": process.pid})
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeFailure(f"runtime '{name}' exited with code {process.returncode}: {self.log(name, 600)[-300:]}", retryable=False)
            try:
                await http.acall(endpoint + ready_path, timeout=2)
                return self.status(name)
            except AIError:
                await asyncio.sleep(0.2)
        await self.stop(name, by_admin=True)
        raise RuntimeFailure(f"runtime '{name}' did not become ready within {wait_s:.0f} s", retryable=False)

    async def stop(self, name: str, *, by_admin: bool, grace_s: float = 10.0) -> None:
        if not by_admin:
            raise PermissionDenied("only the operator may start or stop runtimes")
        entry = self._procs.get(name)
        if entry is None:
            raise NotFound(f"no managed runtime '{name}'")
        process = entry["process"]
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM) if os.name == "posix" else process.terminate()
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + grace_s
            while process.poll() is None and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL) if os.name == "posix" else process.kill()
                except ProcessLookupError:
                    pass
                process.wait(5)
        self._obs.emit("ai.runtime.stopped", {"runtime": name, "code": process.returncode})

    async def restart(self, name: str, *, by_admin: bool, wait_s: float = 60.0) -> dict:
        """Stop a managed runtime (if it still runs) and start it again with the same command, port and devices."""
        entry = self._procs.get(name)
        if entry is None:
            raise NotFound(f"no managed runtime '{name}'")
        await self.stop(name, by_admin=by_admin)
        self._obs.emit("ai.runtime.restarting", {"runtime": name})
        return await self.start(name, list(entry["argv"]), port=entry["port"], by_admin=by_admin, devices=entry["devices"] or None,
                                wait_s=wait_s)

    def status(self, name: str) -> dict:
        entry = self._procs.get(name)
        if entry is None:
            raise NotFound(f"no managed runtime '{name}'")
        code = entry["process"].poll()
        return {"name": name, "running": code is None, "exit_code": code, "pid": entry["process"].pid, "endpoint": entry["endpoint"],
                "argv": entry["argv"], "started": entry["started"], "devices": entry["devices"]}

    def list(self) -> List[dict]:
        return [self.status(name) for name in self._procs]

    def log(self, name: str, limit: int = 8000) -> str:
        entry = self._procs.get(name)
        if entry is None:
            raise NotFound(f"no managed runtime '{name}'")
        try:
            with open(entry["log"], "rb") as handle:
                handle.seek(0, os.SEEK_END)
                handle.seek(max(0, handle.tell() - limit))
                return handle.read().decode("utf-8", "replace")
        except OSError:
            return ""

    async def close(self) -> None:
        for name in list(self._procs):
            try:
                await self.stop(name, by_admin=True, grace_s=3)
            except Exception:
                pass
