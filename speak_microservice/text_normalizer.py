"""Speech-friendly text normalizer for Project Dhatri TTS."""

from __future__ import annotations

import re

import inflect

_INFLECT = inflect.engine()

# Regex for matching unpronounceable emojis
EMOJI_PATTERN = re.compile(
    "["
    "\U00010000-\U0010ffff"
    "\u200d"
    "\u2600-\u27bf"
    "\ufe0f"
    "]+",
    flags=re.UNICODE,
)

# Common contractions / abbreviations expansion (also matches before , ; : ) !)
ABBREVIATIONS = [
    (re.compile(r"(?:\be\.g\.|\beg\b)(?=(?:[\s,;:\)\.\!\?]|$))", re.IGNORECASE), "for example"),
    (re.compile(r"(?:\bi\.e\.|\bie\b)(?=(?:[\s,;:\)\.\!\?]|$))", re.IGNORECASE), "that is"),
    (re.compile(r"(?:\betc\.|\betc\b)(?=(?:[\s,;:\)\.\!\?]|$))", re.IGNORECASE), "etcetera"),
    (re.compile(r"(?:\bvs\.|\bvs\b)(?=(?:[\s,;:\)\.\!\?]|$))", re.IGNORECASE), "versus"),
    (re.compile(r"(?:\bapprox\.|\bapprox\b)(?=(?:[\s,;:\)\.\!\?]|$))", re.IGNORECASE), "approximately"),
    (re.compile(r"\bw/o(?=(?:[\s,;:\)\.\!\?]|$))", re.IGNORECASE), "without"),
    (re.compile(r"\bw/(?=(?:[\s,;:\)\.\!\?]|$))", re.IGNORECASE), "with"),
    (re.compile(r"\bc/o(?=(?:[\s,;:\)\.\!\?]|$))", re.IGNORECASE), "care of"),
    (re.compile(r"\bn/a(?=(?:[\s,;:\)\.\!\?]|$))", re.IGNORECASE), "not applicable"),
    (re.compile(r"\bdept\.(?=(?:[\s,;:\)\!\?]|$))", re.IGNORECASE), "department"),
    (re.compile(r"\bmins?\.(?=(?:[\s,;:\)\!\?]|$))", re.IGNORECASE), "minutes"),
    (re.compile(r"\bsecs?\.(?=(?:[\s,;:\)\!\?]|$))", re.IGNORECASE), "seconds"),
    (re.compile(r"\bhrs?\.(?=(?:[\s,;:\)\!\?]|$))", re.IGNORECASE), "hours"),
]

_UNIT_MAP = {
    "tb": ("terabyte", "terabytes"),
    "gb": ("gigabyte", "gigabytes"),
    "mb": ("megabyte", "megabytes"),
    "kb": ("kilobyte", "kilobytes"),
    "ghz": ("gigahertz", "gigahertz"),
    "mhz": ("megahertz", "megahertz"),
    "khz": ("kilohertz", "kilohertz"),
    "hz": ("hertz", "hertz"),
    "ms": ("millisecond", "milliseconds"),
    "fps": ("frame per second", "frames per second"),
    "px": ("pixel", "pixels"),
    "km": ("kilometer", "kilometers"),
    "kg": ("kilogram", "kilograms"),
    "cm": ("centimeter", "centimeters"),
    "mm": ("millimeter", "millimeters"),
    "hrs": ("hour", "hours"),
    "hr": ("hour", "hours"),
    "mins": ("minute", "minutes"),
    "min": ("minute", "minutes"),
    "secs": ("second", "seconds"),
    "sec": ("second", "seconds"),
}

_UNIT_PATTERN = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*("
    + "|".join(sorted(_UNIT_MAP.keys(), key=len, reverse=True))
    + r")\b",
    re.IGNORECASE,
)

_EXT_MAP = {
    "py": "dot P Y",
    "js": "dot J S",
    "ts": "dot T S",
    "json": "dot JSON",
    "yaml": "dot yaml",
    "yml": "dot yaml",
    "md": "dot M D",
    "txt": "dot text",
    "wav": "dot wav",
    "mp3": "dot M P 3",
    "mp4": "dot M P 4",
    "png": "dot P N G",
    "jpg": "dot jpeg",
    "jpeg": "dot jpeg",
    "csv": "dot C S V",
    "pdf": "dot P D F",
    "onnx": "dot onnx",
    "pth": "dot P T H",
    "pt": "dot P T",
    "exe": "dot E X E",
    "db": "dot D B",
    "html": "dot H T M L",
    "css": "dot C S S",
    "sql": "dot S Q L",
}

_EXT_RE = re.compile(
    r"([A-Za-z0-9_-]+)\.(" + "|".join(sorted(_EXT_MAP.keys(), key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

_CURRENCY_SCALE = {"k": "thousand", "m": "million", "b": "billion", "t": "trillion"}
_CURRENCIES = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "₹": ("rupee", "rupees", "paisa", "paise"),
}
_CURRENCY_RE = re.compile(r"([$€£₹])\s*(\d[\d,]*(?:\.\d+)?)\s*([KMBT])?\b", re.IGNORECASE)

_FRACTIONS = {
    "1/2": "one half",
    "1/3": "one third",
    "2/3": "two thirds",
    "1/4": "one quarter",
    "3/4": "three quarters",
    "1/5": "one fifth",
}


def _replace_currency(match: re.Match) -> str:
    symbol, raw_num, scale = match.group(1), match.group(2).replace(",", ""), match.group(3)
    sing_maj, plur_maj, sing_min, plur_min = _CURRENCIES[symbol]

    if scale:
        num_val = raw_num
        scale_word = _CURRENCY_SCALE[scale.lower()]
        return f"{num_val} {scale_word} {plur_maj}"

    if "." in raw_num:
        whole_s, frac_s = raw_num.split(".", 1)
        whole = int(whole_s or "0")
        frac_padded = (frac_s + "00")[:2]
        frac = int(frac_padded)
        parts: list[str] = []
        if whole > 0:
            parts.append(f"{whole} {sing_maj if whole == 1 else plur_maj}")
        if frac > 0:
            parts.append(f"{frac} {sing_min if frac == 1 else plur_min}")
        return " and ".join(parts) if parts else f"zero {plur_maj}"

    whole = int(raw_num)
    return f"{whole} {sing_maj if whole == 1 else plur_maj}"


def _replace_unit(match: re.Match) -> str:
    num_str, unit = match.group(1), match.group(2).lower()
    sing, plur = _UNIT_MAP[unit]
    try:
        is_one = float(num_str) == 1.0
    except ValueError:
        is_one = False
    return f"{num_str} {sing if is_one else plur}"


def _replace_comma_number(match: re.Match) -> str:
    raw = match.group(0).replace(",", "")
    try:
        return _INFLECT.number_to_words(int(raw), andword="").replace(", ", " ")
    except Exception:
        return raw


def _replace_quantity_1000_2999(match: re.Match) -> str:
    """Prevent 4-digit quantities before nouns (e.g. '2048 tokens') from sounding like years."""
    num_str, tail = match.group(1), match.group(2)
    num = int(num_str)
    if 1000 < num < 3000:
        words = _INFLECT.number_to_words(num, andword="").replace(", ", " ")
        return f"{words} {tail}"
    return match.group(0)


def _replace_url(match: re.Match) -> str:
    token = match.group(0)
    trailing = ""
    while token and token[-1] in ".,!?;:)":
        trailing = token[-1] + trailing
        token = token[:-1]
    return f" link{trailing}"


def _replace_win_path(match: re.Match) -> str:
    path = match.group(0)
    drive = path[0].upper()
    rest = path[2:].replace("\\", " ").replace("/", " ")
    rest = _EXT_RE.sub(lambda m: f"{m.group(1)} {_EXT_MAP[m.group(2).lower()]}", rest)
    return f"{drive} drive {rest}".strip()


def _replace_unix_path(match: re.Match) -> str:
    path = match.group(0).lstrip("/").replace("/", " ")
    return _EXT_RE.sub(lambda m: f"{m.group(1)} {_EXT_MAP[m.group(2).lower()]}", path)


def normalize_for_speech(text: str) -> str:
    """
    Sanitize and normalize text for natural English TTS synthesis.

    Removes markdown syntax, replaces code blocks/URLs with spoken phrasing,
    expands currencies, units, versions, math/comparison operators, file paths,
    and abbreviations, while preserving prosodic pauses and case cues for acronyms.
    """
    if not text or not text.strip():
        return ""

    s = text.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")

    # 1. Replace fenced code blocks before inline code
    s = re.sub(r"```[^\n`]*\r?\n[\s\S]*?```", " I have displayed the code on screen. ", s)
    s = re.sub(r"```[\s\S]*?```", " I have displayed the code on screen. ", s)

    # 2. Inline code `code` -> code
    s = re.sub(r"`([^`]+)`", r"\1", s)

    # 3. Markdown images ![alt](url) -> empty, links [text](url) -> text, URLs -> link
    s = re.sub(r"!\[([^\]]*)\]\([^\)]+\)", "", s)
    s = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", s)
    s = re.sub(r"https?://\S+", _replace_url, s)

    # 4. File paths and file extensions before stripping slashes
    s = re.sub(r"\b[A-Za-z]:\\[^\s,;!?\"']+", _replace_win_path, s)
    s = re.sub(r"(?<![A-Za-z0-9])(?:/[\w.-]+){2,}", _replace_unix_path, s)
    s = _EXT_RE.sub(lambda m: f"{m.group(1)} {_EXT_MAP[m.group(2).lower()]}", s)

    # 5. Headings, blockquotes, horizontal rules, list markers
    s = re.sub(r"^\s*#{1,6}\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*>\s*", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*[-*_]{3,}\s*$", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*(?:[-*+•‣◦▪▫])\s+", "", s, flags=re.MULTILINE)
    s = re.sub(r"^\s*\d+[.)]\s+", "", s, flags=re.MULTILINE)

    # 6. Bold / italic / strikethrough markdown (protect snake_case identifiers!)
    s = re.sub(r"\*{1,3}([^*\n]+)\*{1,3}", r"\1", s)
    s = re.sub(r"(?<!\w)_{1,3}([^_\n]+?)_{1,3}(?!\w)", r"\1", s)
    s = re.sub(r"~~([^~\n]+)~~", r"\1", s)
    s = re.sub(r"(?<=\w)_(?=\w)", " ", s)

    # 7. Temperatures, versions, units, currencies
    s = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 degrees Celsius", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*°\s*F\b", r"\1 degrees Fahrenheit", s, flags=re.IGNORECASE)
    s = re.sub(r"(\d+(?:\.\d+)?)\s*°", r"\1 degrees", s)
    s = re.sub(r"\bv(\d+(?:\.\d+)+)\b", r"version \1", s, flags=re.IGNORECASE)
    s = _CURRENCY_RE.sub(_replace_currency, s)
    s = _UNIT_PATTERN.sub(_replace_unit, s)

    # 8. Comma-formatted numbers and 4-digit quantities before nouns (avoid year misreads)
    s = re.sub(r"\b\d{1,3}(?:,\d{3})+\b", _replace_comma_number, s)
    s = re.sub(
        r"\b(1\d{3}|2\d{3})\s+("
        r"users?|tokens?|items?|people|files?|times?|samples?|frames?|epochs?|steps?|words?|"
        r"(?:kilo|mega|giga|tera)?bytes?|(?:kilo|mega|giga)?hertz|(?:milli)?seconds?|minutes?|hours?|"
        r"pixels?|(?:kilo|centi|milli)?meters?|kilograms?|degrees?|percent|"
        r"dollars?|euros?|pounds?|rupees?|cents?|paise|pence"
        r")\b",
        _replace_quantity_1000_2999,
        s,
        flags=re.IGNORECASE,
    )

    # 9. Ratios like 16:9 (keep HH:MM intact for time expansion)
    s = re.sub(r"\b(\d+):([6-9]\d|\d(?:\b|[^\d])|\d{3,})\b", r"\1 to \2", s)

    # 10. Abbreviations (including w/, w/o before slash replacement)
    for pattern, replacement in ABBREVIATIONS:
        s = pattern.sub(replacement, s)

    # 10. Fractions, ratios, and slashed pairs
    s = re.sub(r"\b24/7\b", "twenty four seven", s)
    for frac, spoken in _FRACTIONS.items():
        s = re.sub(rf"\b{re.escape(frac)}\b", spoken, s)
    s = re.sub(r"\b([A-Za-z]+)/([A-Za-z]+)\b", r"\1 \2", s)

    # 11. Math, comparison, and technical symbols
    s = re.sub(r"!=", " is not equal to ", s)
    s = re.sub(r">=", " is greater than or equal to ", s)
    s = re.sub(r"<=", " is less than or equal to ", s)
    s = re.sub(r"->|=>", " leads to ", s)
    s = re.sub(r"%", " percent ", s)
    s = re.sub(r"&", " and ", s)
    s = re.sub(r"@", " at ", s)
    s = re.sub(r"#(\d+)", r"number \1", s)
    s = re.sub(r"(\d+)\s*\+\s*(\d+)", r"\1 plus \2", s)
    s = re.sub(r"(\d+)\s*=\s*(\d+)", r"\1 equals \2", s)
    s = re.sub(r"\s*=\s*", " equals ", s)

    # 12. Strip unpronounceable emojis
    s = EMOJI_PATTERN.sub("", s)

    # 13. Preserve natural prosody for dashes, ellipses, semicolons, non-time colons
    s = re.sub(r"\u2026|\.{3,}", ", ", s)
    s = re.sub(r"\.{2}", ".", s)
    s = re.sub(r"\?{2,}", "?", s)
    s = re.sub(r"!{2,}", "!", s)
    s = re.sub(r"\s*(?:\u2014|\u2013|--+)\s*", ", ", s)
    s = re.sub(r";", ", ", s)
    s = re.sub(r"(?<!\d):|:(?!\d)", ", ", s)

    # 14. Parentheses become mild pauses; remove remaining unpronounceable brackets/symbols
    s = re.sub(r"\(\s*([^\(\)\n]{1,120})\s*\)", r", \1, ", s)
    s = re.sub(r"[\(\)\[\]\{\}\<\>\|\\\/~^]", " ", s)

    # 15. Clean stray punctuation artifacts & normalize whitespace
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"^\s*,\s*", "", s)
    s = re.sub(r"\s+([,.!?])", r"\1", s)
    s = re.sub(r"\s+", " ", s)

    return s.strip()
