"""Tool subsystem: contracts, registry, authorisation, scheduling, execution, fusion."""

from jarvis_tools.contracts import ToolCall, ToolResult, ToolSpec
from jarvis_tools.engine import ToolContext, ToolExecutionEngine
from jarvis_tools.fusion import ResultFusionEngine
from jarvis_tools.permissions import ApprovalBroker, ToolPermissionManager
from jarvis_tools.registry import ToolRegistry, tool
from jarvis_tools.scheduler import ParallelExecutionScheduler

__all__ = [
    "ApprovalBroker", "ParallelExecutionScheduler", "ResultFusionEngine", "ToolCall", "ToolContext",
    "ToolExecutionEngine", "ToolPermissionManager", "ToolRegistry", "ToolResult", "ToolSpec", "tool",
]
