"""Small data and document tools that give an agent realistic independent and dependent work."""

import re
import threading
import time
import uuid
from collections import Counter
from typing import Any, Dict

from runtime.registry import ToolContext, ToolDef, ToolRegistry
from tools.portfolio import pause, schema

DOCUMENTS = {
    "quarterly-report": (
        "Revenue grew in every region this quarter. The northern region grew fastest. "
        "Costs stayed flat, so margins improved. The team expects steady growth next quarter."
    ),
    "incident-notes": (
        "The database became unreachable for twelve minutes. Requests queued and then timed out. "
        "A configuration rollback restored service. Monitoring will alert sooner next time."
    ),
}
NUMBERS = {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 10000}


def dataset_average(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    values = arguments["values"]
    return {"average": sum(values) / len(values), "count": len(values)}

def dataset_maximum(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    return {"maximum": max(arguments["values"]), "count": len(arguments["values"])}

def check_database(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    started = time.monotonic()
    pause(context, arguments.get("latency_ms", 20) / 1000)
    return {"reachable": True, "latency_ms": round((time.monotonic() - started) * 1000, 1)}

def read_document(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
    name = arguments["name"]
    if name not in DOCUMENTS:
        raise ValueError(f"no document named {name}. Available: {', '.join(sorted(DOCUMENTS))}")
    return {"name": name, "text": DOCUMENTS[name]}

def analyse_text(arguments: Dict[str, Any], context: Any) -> Dict[str, Any]:
    text = arguments["text"]
    words = re.findall(r"[A-Za-z']+", text.lower())
    sentences = [part for part in re.split(r"[.!?]+", text) if part.strip()]
    common = [word for word, _count in Counter(word for word in words if len(word) > 4).most_common(3)]
    return {"words": len(words), "sentences": len(sentences), "common_words": common}

def make_note_store() -> Any:
    lock = threading.Lock()
    notes: Dict[str, Dict[str, str]] = {}

    def save_note(arguments: Dict[str, Any], context: ToolContext) -> Dict[str, Any]:
        note_id = "note-" + uuid.uuid4().hex[:8]
        with lock:
            notes[note_id] = {"title": arguments["title"], "content": arguments["content"]}
        return {"note_id": note_id, "saved": True}

    return save_note

def register(registry: ToolRegistry) -> None:
    text = {"type": "string", "minLength": 1, "maxLength": 20000}
    tools = [
        ToolDef("dataset_average", "Calculate the average of a list of numbers.",
                schema({"values": NUMBERS}, ["values"]), "blocking_io", dataset_average, timeout=5.0),
        ToolDef("dataset_maximum", "Find the largest value in a list of numbers.",
                schema({"values": NUMBERS}, ["values"]), "blocking_io", dataset_maximum, timeout=5.0),
        ToolDef("check_database", "Check whether the database is reachable and report its latency.",
                schema({"latency_ms": {"type": "integer", "minimum": 0, "maximum": 5000}}),
                "blocking_io", check_database, timeout=10.0),
        ToolDef("read_document", "Read a stored document by name. Known names: " + ", ".join(sorted(DOCUMENTS)) + ".",
                schema({"name": {"type": "string", "minLength": 1, "maxLength": 100}}, ["name"]),
                "blocking_io", read_document, timeout=5.0),
        ToolDef("analyse_text", "Count words and sentences in a text and list its most common long words.",
                schema({"text": text}, ["text"]), "cpu", analyse_text, timeout=10.0, max_concurrent=4),
        ToolDef("save_note", "Save a note with a title and content. This changes stored data.",
                schema({"title": {"type": "string", "minLength": 1, "maxLength": 200}, "content": text},
                       ["title", "content"]),
                "blocking_io", make_note_store(), timeout=5.0, read_only=False, idempotent=False),
    ]
    for tool in tools:
        registry.register(tool)
