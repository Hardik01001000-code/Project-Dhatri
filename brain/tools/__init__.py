"""Brain Tool Registry.

Manages the set of tools that the LLM can invoke during inference, with
signature-based argument validation and offline-mode filtering.
"""

from __future__ import annotations

import inspect
from typing import Any

from brain.tools.datetime_tool import DATETIME_TOOL_DEFINITION, get_datetime_info
from brain.tools.memory_tool import (
    RECORD_RULE_TOOL_DEFINITION,
    REMEMBER_FACT_TOOL_DEFINITION,
    record_behavioral_rule,
    remember_user_fact,
)
from brain.tools.system_tool import SYSTEM_STATUS_TOOL_DEFINITION, get_system_status
from brain.tools.wikipedia_tool import WIKIPEDIA_TOOL_DEFINITION, search_wikipedia

_TOOL_DEFINITIONS = [
    WIKIPEDIA_TOOL_DEFINITION,
    DATETIME_TOOL_DEFINITION,
    REMEMBER_FACT_TOOL_DEFINITION,
    RECORD_RULE_TOOL_DEFINITION,
    SYSTEM_STATUS_TOOL_DEFINITION,
]

_TOOL_EXECUTORS = {
    "search_wikipedia": search_wikipedia,
    "get_datetime_info": get_datetime_info,
    "remember_user_fact": remember_user_fact,
    "record_behavioral_rule": record_behavioral_rule,
    "get_system_status": get_system_status,
}


def get_tool_definitions(offline_mode: bool = False) -> list[dict[str, Any]]:
    """Return Ollama-compatible tool definitions, omitting web tools in offline mode."""
    if not offline_mode:
        return list(_TOOL_DEFINITIONS)
    return [
        t
        for t in _TOOL_DEFINITIONS
        if t.get("function", {}).get("name") != "search_wikipedia"
    ]


def execute_tool(name: str, arguments: dict[str, Any] | None = None) -> str:
    """Validate arguments against signature and execute the named tool safely."""
    executor = _TOOL_EXECUTORS.get(name)
    if not executor:
        return f"Error: Unknown tool '{name}'. Available tools: {list(_TOOL_EXECUTORS.keys())}"

    raw_args = arguments if isinstance(arguments, dict) else {}
    sig = inspect.signature(executor)
    accepted = {
        k: v
        for k, v in raw_args.items()
        if k in sig.parameters
    }
    missing = [
        pname
        for pname, param in sig.parameters.items()
        if param.default is inspect.Parameter.empty and pname not in accepted
    ]
    if missing:
        return (
            f"Error calling '{name}': missing required argument(s) {missing}. "
            f"Expected parameters: {list(sig.parameters.keys())}."
        )

    try:
        result = executor(**accepted)
        return str(result) if result else "No results found."
    except Exception as exc:
        return f"Error executing tool '{name}': {exc}"


def is_available() -> bool:
    """Check if any tools are registered."""
    return len(_TOOL_DEFINITIONS) > 0
