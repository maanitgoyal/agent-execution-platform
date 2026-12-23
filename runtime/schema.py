"""A small JSON Schema validator for the subset of keywords tool schemas use."""

import math
from typing import Any, Dict

TYPE_NAMES = {
    "string": "a string",
    "boolean": "a boolean",
    "array": "an array",
    "object": "an object",
    "null": "null",
}


def validate_arguments(schema: Dict[str, Any], arguments: Any) -> None:
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    check_object("", arguments, schema)

def check_object(prefix: str, value: Dict[str, Any], schema: Dict[str, Any]) -> None:
    properties = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in value:
            raise ValueError(f"missing argument: {prefix}{name}")
    if schema.get("additionalProperties") is False:
        unexpected = sorted(set(value) - set(properties))
        if unexpected:
            raise ValueError("unexpected arguments: " + ", ".join(prefix + name for name in unexpected))
    for name, item in value.items():
        if name in properties:
            check_value(prefix + name, item, properties[name])

def check_value(name: str, value: Any, spec: Dict[str, Any]) -> None:
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError(f"{name} must be one of {spec['enum']}")
    expected = spec.get("type")
    if isinstance(expected, list):
        if not any(matches_type(value, option) for option in expected):
            raise ValueError(f"{name} must be one of the types {expected}")
        return
    if expected in ("integer", "number"):
        check_number(name, value, spec, expected)
    elif expected == "string":
        check_string(name, value, spec)
    elif expected == "array":
        check_array(name, value, spec)
    elif expected == "object":
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be an object")
        check_object(name + ".", value, spec)
    elif expected in TYPE_NAMES and not matches_type(value, expected):
        raise ValueError(f"{name} must be {TYPE_NAMES[expected]}")

def matches_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return type(value) is bool
    if expected == "integer":
        return type(value) in (int, float) and math.isfinite(value) and value == int(value)
    if expected == "number":
        return type(value) in (int, float) and math.isfinite(value)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True

def check_number(name: str, value: Any, spec: Dict[str, Any], expected: str) -> None:
    if type(value) not in (int, float) or (isinstance(value, float) and not math.isfinite(value)):
        raise ValueError(f"{name} must be a finite number")
    if expected == "integer" and value != int(value):
        raise ValueError(f"{name} must be an integer")
    if "minimum" in spec and value < spec["minimum"]:
        raise ValueError(f"{name} must be at least {spec['minimum']}")
    if "maximum" in spec and value > spec["maximum"]:
        raise ValueError(f"{name} must be at most {spec['maximum']}")

def check_string(name: str, value: Any, spec: Dict[str, Any]) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    if "minLength" in spec and len(value) < spec["minLength"]:
        raise ValueError(f"{name} must have at least {spec['minLength']} characters")
    if "maxLength" in spec and len(value) > spec["maxLength"]:
        raise ValueError(f"{name} must have at most {spec['maxLength']} characters")

def check_array(name: str, value: Any, spec: Dict[str, Any]) -> None:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    if "minItems" in spec and len(value) < spec["minItems"]:
        raise ValueError(f"{name} must have at least {spec['minItems']} items")
    if "maxItems" in spec and len(value) > spec["maxItems"]:
        raise ValueError(f"{name} must have at most {spec['maxItems']} items")
    items = spec.get("items")
    if isinstance(items, dict):
        for index, item in enumerate(value):
            check_value(f"{name}[{index}]", item, items)
