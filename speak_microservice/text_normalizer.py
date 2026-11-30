import re

# Regex for matching unpronounceable emojis
EMOJI_PATTERN = re.compile(
    "["
    "\U00010000-\U0010ffff"
    "\u200d"
    "\u2600-\u27bf"
    "\ufe0f"
    "]+",
    flags=re.UNICODE
)

# Common contractions / abbreviations expansion
ABBREVIATIONS = [
    (re.compile(r'(?:\be\.g\.|\beg\b)', re.IGNORECASE), "for example"),
    (re.compile(r'(?:\bi\.e\.|\bie\b)', re.IGNORECASE), "that is"),
    (re.compile(r'(?:\betc\.|\betc\b)', re.IGNORECASE), "etcetera"),
    (re.compile(r'(?:\bvs\.|\bvs\b)', re.IGNORECASE), "versus"),
    (re.compile(r'(?:\bapprox\.|\bapprox\b)', re.IGNORECASE), "approximately"),
    (re.compile(r'\bw/o(?=[\s\.,;]|$)', re.IGNORECASE), "without"),
    (re.compile(r'\bw/(?=[\s\.,;]|$)', re.IGNORECASE), "with"),
    (re.compile(r'\bdept\.(?=\s|$)', re.IGNORECASE), "department"),
    (re.compile(r'\bmin\.(?=\s|$)', re.IGNORECASE), "minutes"),
    (re.compile(r'\bsec\.(?=\s|$)', re.IGNORECASE), "seconds"),
    (re.compile(r'\bhrs?\.(?=\s|$)', re.IGNORECASE), "hours"),
]

def normalize_for_speech(text: str) -> str:
    """
    Sanitizes and normalizes text for speech synthesis (TTS).
    Removes markdown syntax, URLs, unpronounceable emojis, and replaces code blocks
    with natural spoken phrasing, expanding symbols and abbreviations.
    """
    if not text or not text.strip():
        return ""

    s = text

    # 1. Replace multi-line code blocks (handle both \n and \r\n)
    s = re.sub(r'```[^\n`]*\r?\n[\s\S]*?```', ' I have displayed the code on screen. ', s)
    s = re.sub(r'```[\s\S]*?```', ' I have displayed the code on screen. ', s)

    # 2. Replace inline code `code` with just the code content
    s = re.sub(r'`([^`]+)`', r'\1', s)

    # 3. Remove Markdown images ![alt](url) BEFORE link transformation
    s = re.sub(r'!\[([^\]]*)\]\([^\)]+\)', '', s)

    # 4. Replace Markdown links [text](url) -> text, and standalone URLs -> "link"
    s = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', s)
    s = re.sub(r'https?://\S+', ' link ', s)

    # 5. Remove headers: # Header -> Header
    s = re.sub(r'^\s*#{1,6}\s+', '', s, flags=re.MULTILINE)

    # 6. Remove bold / italic / strikethrough markdown
    s = re.sub(r'\*{1,3}([^*]+)\*{1,3}', r'\1', s)
    s = re.sub(r'_{1,3}([^_]+)_{1,3}', r'\1', s)
    s = re.sub(r'~~([^~]+)~~', r'\1', s)

    # 7. Remove blockquotes and horizontal rules
    s = re.sub(r'^\s*>\s*', '', s, flags=re.MULTILINE)
    s = re.sub(r'^\s*[-*_]{3,}\s*$', '', s, flags=re.MULTILINE)

    # 8. Clean bullet points and list numbers at line start
    s = re.sub(r'^\s*[-*+]\s+', '', s, flags=re.MULTILINE)
    s = re.sub(r'^\s*\d+\.\s+', '', s, flags=re.MULTILINE)

    # 9. Currency symbols to words
    s = re.sub(r'\$(\d+(?:\.\d+)?)', r'\1 dollars', s)
    s = re.sub(r'€(\d+(?:\.\d+)?)', r'\1 euros', s)
    s = re.sub(r'£(\d+(?:\.\d+)?)', r'\1 pounds', s)
    s = re.sub(r'₹(\d+(?:\.\d+)?)', r'\1 rupees', s)

    # 10. Common mathematical and technical symbols
    s = re.sub(r'%', ' percent ', s)
    s = re.sub(r'&', ' and ', s)
    s = re.sub(r'@', ' at ', s)
    s = re.sub(r'#(\d+)', r'number \1', s)
    s = re.sub(r'(\d+)\s*\+\s*(\d+)', r'\1 plus \2', s)
    s = re.sub(r'->|=>', ' leads to ', s)

    # 11. Expand abbreviations
    for pattern, replacement in ABBREVIATIONS:
        s = pattern.sub(replacement, s)

    # 12. Strip unpronounceable emojis
    s = EMOJI_PATTERN.sub('', s)

    # 13. Clean repeated punctuation (e.g., "...." -> ".", "???" -> "?")
    s = re.sub(r'\.{2,}', '.', s)
    s = re.sub(r'\?{2,}', '?', s)
    s = re.sub(r'!{2,}', '!', s)
    s = re.sub(r'-{2,}', ' - ', s)

    # 14. Clean unnecessary quotes, brackets, braces
    s = re.sub(r'[\(\)\[\]\{\}\<\>\|\\\/~^]', ' ', s)

    # 15. Normalize whitespace: collapse consecutive spaces and linebreaks
    s = re.sub(r'\s+', ' ', s)

    return s.strip()

