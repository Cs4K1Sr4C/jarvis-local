"""Run a JARVIS MCP server over stdio.

    python -m jarvis_mcp.serve --name toolbox --expose calculate --expose get_current_time

The process builds its own tool registry (built-in tools plus published
forged tools from the JARVIS database) and serves the exposed subset. It is
what an MCP client launches for a server definition with transport ``stdio``.
"""

import argparse
import asyncio
import logging
import sys

from jarvis_core.config import load_config
from jarvis_core.db import Database
from jarvis_core.tracing import build_observability
from jarvis_mcp.server import JarvisMCPServer
from jarvis_tools.builtin import register_builtin_tools
from jarvis_tools.engine import ToolExecutionEngine
from jarvis_tools.forge import DynamicToolFactory
from jarvis_tools.permissions import ApprovalBroker, ToolPermissionManager
from jarvis_tools.registry import ToolRegistry
from jarvis_tools.repository import ToolRepository
from jarvis_tools.scheduler import ParallelExecutionScheduler


def build_server(name: str, expose: list, capabilities: list, *, database: str = "") -> JarvisMCPServer:
    config = load_config()
    db = Database(database or config.database_path)
    obs = build_observability(config.observability, db)
    registry, permissions = ToolRegistry(), ToolPermissionManager()
    # No approver can be attached to a headless stdio server, so anything that
    # needs approval is refused rather than silently allowed.
    approvals = ApprovalBroker(obs, mode="auto_readonly")
    engine = ToolExecutionEngine(
        registry, permissions, approvals, obs, scheduler=ParallelExecutionScheduler(config.tools.max_concurrency),
        default_timeout_s=config.tools.default_timeout_s, services={"tools_config": config.tools},
    )
    register_builtin_tools(registry)
    DynamicToolFactory(engine, ToolRepository(db), approvals, obs, sandbox={
        "cpu_seconds": config.tools.sandbox_cpu_seconds, "memory_mb": config.tools.sandbox_memory_mb,
        "timeout_s": config.tools.sandbox_timeout_s, "interpreter": config.tools.sandbox_python,
    }).load_published()
    return JarvisMCPServer(name, engine, expose, capabilities=capabilities)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Serve JARVIS tools over MCP (stdio).")
    parser.add_argument("--name", required=True)
    parser.add_argument("--expose", action="append", required=True, help="tool name or glob; repeatable")
    parser.add_argument("--capability", action="append", default=[], help="capability to grant, e.g. network")
    parser.add_argument("--database", default="", help="JARVIS database path (default: from configuration)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr)  # stdout carries the protocol
    asyncio.run(build_server(args.name, args.expose, args.capability, database=args.database).serve_stdio())


if __name__ == "__main__":
    main()
