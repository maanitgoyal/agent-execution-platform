"""Assignment weather tools backed by the course student_tools module."""

from pathlib import Path
from typing import Any, Dict

from support.python.student_tools import TOOLS, analyse_readings, get_history, get_reading, load_dataset

from runtime.registry import ToolContext, ToolDef, ToolRegistry

DATA_PATH = Path(__file__).resolve().parents[1] / "support" / "data" / "readings.json"


def register(registry: ToolRegistry) -> None:
    dataset = load_dataset(str(DATA_PATH))

    def reading(arguments: Dict[str, Any], context: ToolContext) -> Any:
        return get_reading(dataset, arguments)

    def history(arguments: Dict[str, Any], context: ToolContext) -> Any:
        return get_history(dataset, arguments)

    def analysis(arguments: Dict[str, Any], context: ToolContext) -> Any:
        return analyse_readings(dataset, arguments, context.analysis_delay, context.report_progress, context.stop)

    handlers = {"get_reading": reading, "get_history": history, "analyse_readings": analysis}
    for entry in TOOLS:
        registry.register(ToolDef(
            name=entry["name"],
            description=entry["description"],
            input_schema=entry["inputSchema"],
            category="blocking_io",
            handler=handlers[entry["name"]],
            timeout=None,
            max_concurrent=16,
            supports_streaming=entry["name"] == "analyse_readings",
        ))
