"""A small JSON-Schema validator.

Tool contracts, dynamic tool definitions and MCP schemas are all expressed as
JSON Schema. Pulling in ``jsonschema`` just for that would add a dependency to
the frozen Windows build, so this module implements the subset the runtime
actually relies on: ``type``, ``properties``, ``required``,
``additionalProperties``, ``items``, ``enum``, ``const``, numeric and length
bounds, ``pattern``, ``anyOf`` and ``default`` filling.

Unknown keywords are ignored (as the specification prescribes), so schemas
published by third-party MCP servers validate leniently rather than failing.
"""

import re
from typing import Any

from jarvis_core.errors import SchemaValidationError

_TYPES = {
    "object": dict,
    "dict": dict,  # legacy spelling used by the original Modelfile
    "array": (list, tuple),
    "string": str,
    "boolean": bool,
    "null": type(None),
}


def _type_ok(value: Any, type_name: str) -> bool:
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool) or (
            isinstance(value, float) and value.is_integer()
        )
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    expected = _TYPES.get(type_name)
    if expected is None:
        return True  # unknown type keyword: be lenient
    return isinstance(value, expected)


def _coerce(value: Any, type_name: str) -> Any:
    """Small models routinely send ``"3"`` for an integer. Coerce the unambiguous cases."""
    if isinstance(value, str):
        text = value.strip()
        try:
            if type_name == "integer":
                return int(text)
            if type_name == "number":
                return float(text)
        except ValueError:
            return value
        if type_name == "boolean" and text.lower() in ("true", "false"):
            return text.lower() == "true"
    if type_name == "integer" and isinstance(value, float) and value.is_integer():
        return int(value)
    if type_name == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    return value


def validate(value: Any, schema: dict, *, path: str = "$", coerce: bool = False) -> Any:
    """Validate ``value`` against ``schema`` and return it (with defaults filled).

    Raises :class:`SchemaValidationError` naming the offending path.
    """
    if not isinstance(schema, dict) or not schema:
        return value

    if "anyOf" in schema:
        errors = []
        for option in schema["anyOf"]:
            try:
                return validate(value, option, path=path, coerce=coerce)
            except SchemaValidationError as exc:
                errors.append(str(exc))
        raise SchemaValidationError(f"{path}: no anyOf branch matched ({'; '.join(errors)})")

    type_name = schema.get("type")
    if isinstance(type_name, list):
        if coerce:
            for candidate in type_name:
                coerced = _coerce(value, candidate)
                if _type_ok(coerced, candidate):
                    value = coerced
                    break
        if not any(_type_ok(value, t) for t in type_name):
            raise SchemaValidationError(f"{path}: expected one of {type_name}, got {type(value).__name__}")
    elif isinstance(type_name, str):
        if coerce:
            value = _coerce(value, type_name)
        if not _type_ok(value, type_name):
            raise SchemaValidationError(f"{path}: expected {type_name}, got {type(value).__name__}")

    if "enum" in schema and value not in schema["enum"]:
        raise SchemaValidationError(f"{path}: {value!r} is not one of {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        raise SchemaValidationError(f"{path}: must equal {schema['const']!r}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            raise SchemaValidationError(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaValidationError(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            raise SchemaValidationError(f"{path}: does not match pattern {schema['pattern']!r}")

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaValidationError(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaValidationError(f"{path}: above maximum {schema['maximum']}")

    if isinstance(value, dict):
        props = schema.get("properties") or {}
        result = dict(value)
        for name in schema.get("required") or []:
            if name not in result:
                raise SchemaValidationError(f"{path}: missing required property '{name}'")
        for name, sub in props.items():
            if name in result:
                result[name] = validate(result[name], sub, path=f"{path}.{name}", coerce=coerce)
            elif isinstance(sub, dict) and "default" in sub:
                result[name] = sub["default"]
        extra = schema.get("additionalProperties", True)
        if extra is False:
            unknown = sorted(set(result) - set(props))
            if unknown:
                raise SchemaValidationError(f"{path}: unexpected properties {unknown}")
        elif isinstance(extra, dict):
            for name in set(result) - set(props):
                result[name] = validate(result[name], extra, path=f"{path}.{name}", coerce=coerce)
        return result

    if isinstance(value, (list, tuple)):
        if "minItems" in schema and len(value) < schema["minItems"]:
            raise SchemaValidationError(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaValidationError(f"{path}: more than {schema['maxItems']} items")
        items = schema.get("items")
        if isinstance(items, dict):
            return [validate(v, items, path=f"{path}[{i}]", coerce=coerce) for i, v in enumerate(value)]
        return list(value)

    return value


def check_schema(schema: Any, *, path: str = "schema") -> None:
    """Reject schemas that are structurally unusable before they are registered."""
    if not isinstance(schema, dict):
        raise SchemaValidationError(f"{path}: schema must be an object")
    type_name = schema.get("type")
    if type_name is not None and not isinstance(type_name, (str, list)):
        raise SchemaValidationError(f"{path}.type: must be a string or list")
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, dict):
            raise SchemaValidationError(f"{path}.properties: must be an object")
        for name, sub in props.items():
            check_schema(sub, path=f"{path}.properties.{name}")
    required = schema.get("required")
    if required is not None:
        if not isinstance(required, list) or not all(isinstance(r, str) for r in required):
            raise SchemaValidationError(f"{path}.required: must be a list of strings")
    if isinstance(schema.get("items"), dict):
        check_schema(schema["items"], path=f"{path}.items")
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except re.error as exc:
            raise SchemaValidationError(f"{path}.pattern: {exc}") from exc
