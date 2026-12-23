"""Example plugin. Load it with --plugin tools.example_plugin."""

from typing import Any, Dict

from runtime.registry import ToolContext, ToolDef, ToolRegistry


def echo(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    return {"echo": arguments["text"]}

def register(registry: ToolRegistry) -> None:
    registry.register(ToolDef(
        name="echo_text",
        description="Return the text it was given.",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        category="blocking_io",
        handler=echo,
        timeout=5.0,
        max_concurrent=16,
    ))
