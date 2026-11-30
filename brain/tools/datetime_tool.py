"""
DateTime Utility Tool for Dhatri Brain.

Provides time calculations, countdowns, and timezone-aware time queries.
The LLM can invoke this tool when users ask about time, dates, or durations.
"""

import datetime


DATETIME_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "get_datetime_info",
        "description": (
            "Get current date, time, day of week, or calculate time differences. "
            "Call this when the user asks 'what time is it', 'what day is it', "
            "'how many days until...', 'what date was X days ago', or any time-related question."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": "The action to perform. One of: 'now' (current date/time), 'days_until' (days until a future date), 'days_since' (days since a past date), 'add_days' (date after adding/subtracting days).",
                    "enum": ["now", "days_until", "days_since", "add_days"],
                },
                "date": {
                    "type": "string",
                    "description": "A date in YYYY-MM-DD format. Required for 'days_until', 'days_since', and 'add_days' actions.",
                },
                "days": {
                    "type": "integer",
                    "description": "Number of days to add (positive) or subtract (negative). Only used for 'add_days' action.",
                },
            },
            "required": ["action"],
        },
    },
}


def get_datetime_info(action: str, date: str = None, days: int = None) -> str:
    """
    Execute a datetime query.

    Args:
        action: One of 'now', 'days_until', 'days_since', 'add_days'
        date: Date string in YYYY-MM-DD format (for date calculations)
        days: Number of days to add/subtract (for add_days action)

    Returns:
        A human-readable string with the result.
    """
    now = datetime.datetime.now()

    if action == "now":
        return (
            f"Current date and time: {now.strftime('%A, %B %d, %Y at %I:%M %p')}. "
            f"Week {now.isocalendar()[1]} of {now.year}. "
            f"Day {now.timetuple().tm_yday} of 365."
        )

    if action in ("days_until", "days_since") and date:
        try:
            target = datetime.datetime.strptime(date, "%Y-%m-%d")
            delta = target.date() - now.date()
            abs_days = abs(delta.days)
            if action == "days_until":
                if delta.days > 0:
                    weeks = abs_days // 7
                    remaining_days = abs_days % 7
                    result = f"{abs_days} days until {target.strftime('%B %d, %Y')}"
                    if weeks > 0:
                        result += f" ({weeks} weeks and {remaining_days} days)"
                    return result
                elif delta.days == 0:
                    return f"That date is today! ({now.strftime('%B %d, %Y')})"
                else:
                    return f"That date was {abs_days} days ago ({target.strftime('%B %d, %Y')} has already passed)."
            else:  # days_since
                if delta.days < 0:
                    weeks = abs_days // 7
                    return f"{abs_days} days since {target.strftime('%B %d, %Y')} (about {weeks} weeks)."
                elif delta.days == 0:
                    return f"That date is today!"
                else:
                    return f"That date is {abs_days} days in the future, not in the past."
        except ValueError:
            return f"Invalid date format: '{date}'. Please use YYYY-MM-DD format."

    if action == "add_days" and days is not None:
        base = now
        if date:
            try:
                base = datetime.datetime.strptime(date, "%Y-%m-%d")
            except ValueError:
                return f"Invalid date format: '{date}'. Please use YYYY-MM-DD format."
        result_date = base + datetime.timedelta(days=days)
        direction = "from now" if not date else f"from {base.strftime('%B %d, %Y')}"
        return f"{abs(days)} days {'later' if days >= 0 else 'earlier'} {direction} is {result_date.strftime('%A, %B %d, %Y')}."

    return "Please specify a valid action: 'now', 'days_until', 'days_since', or 'add_days'."
