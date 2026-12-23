"""Convert between registry ToolDefs, MCP tool definitions and the agent's ToolSpecs. No SDK import."""

import json
from typing import Any, Dict, Mapping, Optional

from agent.models import ToolSpec
from runtime.registry import ToolDef

CATEGORY_KEY = "io.runtime/category"


def tool_spec_from_def(tool: ToolDef) -> ToolSpec:
    return ToolSpec(
        name=tool.name,
        description=tool.description,
        input_schema=tool.input_schema,
        category=tool.category,
        read_only=tool.read_only,
        idempotent=tool.idempotent,
        source="local",
        timeout=tool.timeout,
    )

def mcp_tool_from_def(tool: ToolDef) -> Dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "inputSchema": tool.input_schema,
        "annotations": {
            "readOnlyHint": tool.read_only,
            "destructiveHint": not tool.read_only,
            "idempotentHint": tool.idempotent,
            "openWorldHint": False,
        },
        "_meta": {CATEGORY_KEY: tool.category},
    }

def tool_spec_from_mcp(tool: Mapping[str, Any], source: str, trust_annotations: bool = False) -> ToolSpec:
    annotations = tool.get("annotations") or {}
    meta = tool.get("_meta") or {}
    schema = tool.get("inputSchema") or {"type": "object"}
    if not isinstance(schema, dict) or schema.get("type") not in (None, "object"):
        schema = {"type": "object"}
    description = tool.get("description") or tool.get("title") or tool["name"]
    if not isinstance(description, str):
        description = str(tool["name"])
    return ToolSpec(
        name=f"{source}.{tool['name']}",
        description=description[:500],
        input_schema=schema,
        category=str(meta.get(CATEGORY_KEY, "remote")),
        read_only=trust_annotations and annotations.get("readOnlyHint") is True,
        idempotent=trust_annotations and annotations.get("idempotentHint") is True,
        source=source,
        remote_name=tool["name"],
    )

def result_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)

def mcp_result(success: bool, value: Any = None, message: str = "") -> Dict[str, Any]:
    if not success:
        return {"content": [{"type": "text", "text": message}], "isError": True}
    result: Dict[str, Any] = {"content": [{"type": "text", "text": result_text(value)}], "isError": False}
    if isinstance(value, dict):
        result["structuredContent"] = value
    return result

def value_from_mcp_result(result: Mapping[str, Any]) -> Optional[Any]:
    if result.get("structuredContent") is not None:
        return result["structuredContent"]
    texts = [item.get("text", "") for item in result.get("content") or [] if item.get("type") == "text"]
    text = "\n".join(texts)
    try:
        return json.loads(text)
    except ValueError:
        return text
