"""Model Context Protocol constants and JSON-RPC 2.0 helpers."""

from typing import Any, Optional

from jarvis_core.errors import JarvisError

PROTOCOL_VERSION = "2025-06-18"
SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
CLIENT_INFO = {"name": "jarvis-local", "version": "1.0.0"}

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


class MCPError(JarvisError):
    code = "mcp_error"

    def __init__(self, message: str, *, rpc_code: Optional[int] = None, retryable: bool = False):
        super().__init__(message)
        self.rpc_code = rpc_code
        self.retryable = retryable


def request(request_id: int, method: str, params: Optional[dict] = None) -> dict:
    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def notification(method: str, params: Optional[dict] = None) -> dict:
    message = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        message["params"] = params
    return message


def response(request_id: Any, result: Any) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def error_response(request_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}
