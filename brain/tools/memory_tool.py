"""Long-Term Profile & Behavioral Evolution Tools for Dhatri Brain."""

from __future__ import annotations

from brain.persona import (
    add_interest,
    record_learning,
    set_preference,
    set_relationship,
    set_user_name,
)

REMEMBER_FACT_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "remember_user_fact",
        "description": (
            "Save a lasting fact about the user (their name, interests, preferences, "
            "or relationships) to persistent memory so you remember it in future sessions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["name", "interest", "preference", "relationship"],
                    "description": "Type of user fact to store.",
                },
                "key": {
                    "type": "string",
                    "description": "Field name, person name, or topic key (e.g. 'language', 'Hardik', 'coffee').",
                },
                "value": {
                    "type": "string",
                    "description": "Value to store (e.g. 'Python', 'brother', 'black coffee').",
                },
            },
            "required": ["category", "value"],
        },
    },
}

RECORD_RULE_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "record_behavioral_rule",
        "description": (
            "Save a persistent behavioral correction or communication preference from the user "
            "(e.g., 'Keep answers under two sentences', 'Always give Python examples')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "rule": {
                    "type": "string",
                    "description": "Concise behavioral rule to follow in future turns.",
                }
            },
            "required": ["rule"],
        },
    },
}


def remember_user_fact(category: str, value: str, key: str = "") -> str:
    """Persist a structured user fact to `profile.json`."""
    cat = (category or "").strip().lower()
    val = " ".join(str(value or "").strip().split())
    k = " ".join(str(key or "").strip().split())
    if not val:
        return "Error: Cannot save an empty value."

    if cat == "name":
        set_user_name(val)
        return f"Saved user name: {val}."
    if cat == "interest":
        add_interest(val)
        return f"Added interest: {val}."
    if cat == "preference":
        pref_key = k or "general"
        set_preference(pref_key, val)
        return f"Saved preference ({pref_key}: {val})."
    if cat == "relationship":
        person = k or val
        set_relationship(person, val)
        return f"Saved relationship ({person}: {val})."

    return f"Unknown category '{category}'. Use name, interest, preference, or relationship."


def record_behavioral_rule(rule: str) -> str:
    """Persist a behavioral correction to `learnings.json`."""
    clean = " ".join(str(rule or "").strip().split())
    if len(clean) < 4:
        return "Rule too short to record."
    added = record_learning(clean)
    return f"Recorded behavioral rule: {clean}" if added else f"Rule already remembered: {clean}"
