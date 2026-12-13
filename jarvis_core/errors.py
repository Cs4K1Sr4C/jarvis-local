"""Error hierarchy shared by all runtime modules.

Each error carries a stable ``code`` so that the control API and the UI can
react to the *kind* of failure without parsing messages.
"""


class JarvisError(Exception):
    code = "error"

    def to_dict(self) -> dict:
        return {"code": self.code, "message": str(self)}


class ConfigError(JarvisError):
    code = "config_invalid"


class SchemaValidationError(JarvisError):
    code = "schema_invalid"


class PermissionDenied(JarvisError):
    code = "permission_denied"


class NotFound(JarvisError):
    code = "not_found"


class BudgetExceeded(JarvisError):
    code = "budget_exceeded"


class Cancelled(JarvisError):
    code = "cancelled"


class ToolExecutionError(JarvisError):
    code = "tool_failed"

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable
