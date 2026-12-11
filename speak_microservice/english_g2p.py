"""Enhanced English G2P, pronunciation lexicon, and FP16-capable BERT aligner.

Fixes MeloTTS English pronunciation gaps without modifying site-packages:
- Preserves uppercase acronyms (API, GPU, IT, US) and custom terms (Dhatri, Hardik)
- Merges BERT WordPiece fragments for contractions (I'm, don't, it's, Dhatri's)
- Resolves English homographs using sentence-level POS tagging
- Supports FP16 pre-warmed BertForMaskedLM and EN-only MeloTTS module stubbing
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import types
from collections import defaultdict, deque
from typing import Any

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_LEXICON_PATH = os.path.join(_BASE_DIR, "pronunciations.json")

_CONTRACTIONS_ARPABET: dict[str, list[str]] = {
    "i'm": ["AY1", "M"],
    "i've": ["AY1", "V"],
    "i'll": ["AY1", "L"],
    "i'd": ["AY1", "D"],
    "you're": ["Y", "UH1", "R"],
    "you've": ["Y", "UW1", "V"],
    "you'll": ["Y", "UW1", "L"],
    "you'd": ["Y", "UW1", "D"],
    "he's": ["HH", "IY1", "Z"],
    "he'll": ["HH", "IY1", "L"],
    "he'd": ["HH", "IY1", "D"],
    "she's": ["SH", "IY1", "Z"],
    "she'll": ["SH", "IY1", "L"],
    "she'd": ["SH", "IY1", "D"],
    "it's": ["IH1", "T", "S"],
    "it'll": ["IH1", "T", "AH0", "L"],
    "it'd": ["IH1", "T", "AH0", "D"],
    "we're": ["W", "IY1", "R"],
    "we've": ["W", "IY1", "V"],
    "we'll": ["W", "IY1", "L"],
    "we'd": ["W", "IY1", "D"],
    "they're": ["DH", "EH1", "R"],
    "they've": ["DH", "EY1", "V"],
    "they'll": ["DH", "EY1", "L"],
    "they'd": ["DH", "EY1", "D"],
    "that's": ["DH", "AE1", "T", "S"],
    "that'll": ["DH", "AE1", "T", "AH0", "L"],
    "that'd": ["DH", "AE1", "T", "AH0", "D"],
    "there's": ["DH", "EH1", "R", "Z"],
    "there'll": ["DH", "EH1", "R", "AH0", "L"],
    "there'd": ["DH", "EH1", "R", "D"],
    "here's": ["HH", "IH1", "R", "Z"],
    "who's": ["HH", "UW1", "Z"],
    "who'll": ["HH", "UW1", "L"],
    "who'd": ["HH", "UW1", "D"],
    "what's": ["W", "AH1", "T", "S"],
    "what're": ["W", "AH1", "T", "ER0"],
    "what'll": ["W", "AH1", "T", "AH0", "L"],
    "where's": ["W", "EH1", "R", "Z"],
    "when's": ["W", "EH1", "N", "Z"],
    "why's": ["W", "AY1", "Z"],
    "how's": ["HH", "AW1", "Z"],
    "don't": ["D", "OW1", "N", "T"],
    "doesn't": ["D", "AH1", "Z", "AH0", "N", "T"],
    "didn't": ["D", "IH1", "D", "AH0", "N", "T"],
    "can't": ["K", "AE1", "N", "T"],
    "couldn't": ["K", "UH1", "D", "AH0", "N", "T"],
    "won't": ["W", "OW1", "N", "T"],
    "wouldn't": ["W", "UH1", "D", "AH0", "N", "T"],
    "shouldn't": ["SH", "UH1", "D", "AH0", "N", "T"],
    "shan't": ["SH", "AE1", "N", "T"],
    "isn't": ["IH1", "Z", "AH0", "N", "T"],
    "aren't": ["AA1", "R", "AH0", "N", "T"],
    "wasn't": ["W", "AA1", "Z", "AH0", "N", "T"],
    "weren't": ["W", "ER1", "AH0", "N", "T"],
    "hasn't": ["HH", "AE1", "Z", "AH0", "N", "T"],
    "haven't": ["HH", "AE1", "V", "AH0", "N", "T"],
    "hadn't": ["HH", "AE1", "D", "AH0", "N", "T"],
    "mustn't": ["M", "AH1", "S", "AH0", "N", "T"],
    "needn't": ["N", "IY1", "D", "AH0", "N", "T"],
    "mightn't": ["M", "AY1", "T", "AH0", "N", "T"],
    "let's": ["L", "EH1", "T", "S"],
    "y'all": ["Y", "AO1", "L"],
    "o'clock": ["AH0", "K", "L", "AA1", "K"],
    "ma'am": ["M", "AE1", "M"],
}

_LETTER_ARPABET: dict[str, list[str]] = {
    "a": ["EY1"], "b": ["B", "IY1"], "c": ["S", "IY1"], "d": ["D", "IY1"],
    "e": ["IY1"], "f": ["EH1", "F"], "g": ["JH", "IY1"], "h": ["EY1", "CH"],
    "i": ["AY1"], "j": ["JH", "EY1"], "k": ["K", "EY1"], "l": ["EH1", "L"],
    "m": ["EH1", "M"], "n": ["EH1", "N"], "o": ["OW1"], "p": ["P", "IY1"],
    "q": ["K", "Y", "UW1"], "r": ["AA1", "R"], "s": ["EH1", "S"], "t": ["T", "IY1"],
    "u": ["Y", "UW1"], "v": ["V", "IY1"], "w": ["D", "AH1", "B", "AH0", "L", "Y", "UW0"],
    "x": ["EH1", "K", "S"], "y": ["W", "AY1"], "z": ["Z", "IY1"],
}

_PRONOUNCABLE_ALLCAPS = frozenset({
    "NASA", "NATO", "RAM", "ROM", "BIOS", "WIFI", "CUDA", "YOLO", "YOLOE",
    "JSON", "ASAP", "PIN", "SIM", "GIF", "JPEG", "PING", "GREP", "BASH",
    "CURL", "SUDO", "ECHO", "CRON", "VENV", "VRAM", "WAV", "ONNX", "QWEN",
})

_CONTRACTION_SUFFIXES = frozenset({"s", "t", "m", "d", "re", "ve", "ll"})
_VOICELESS_END_PHONES = frozenset({"p", "t", "k", "f", "th"})
_SIBILANT_END_PHONES = frozenset({"s", "z", "sh", "zh", "ch", "jh"})

_CASED_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")
_TIME_NORM_RE = re.compile(
    r"\b((0?[0-9])|(1[0-1])|(1[2-9])|(2[0-3])):([0-5][0-9])\s*(a\.?m\.?|p\.?m\.?)?\b",
    re.IGNORECASE,
)

_BERT_LOCK = threading.Lock()
_BERT_MODEL: Any = None
_BERT_DEVICE: str | None = None
_BERT_FP16: bool = False
_CUSTOM_LEXICON_CACHE: tuple[dict[str, list[str]], dict[str, list[str]]] | None = None


def distribute_phone(n_phone: int, n_word: int) -> list[int]:
    """Distribute `n_phone` phones evenly across `n_word` WordPiece tokens."""
    if n_word <= 0:
        return []
    phones_per_word = [0] * n_word
    for _ in range(n_phone):
        idx = phones_per_word.index(min(phones_per_word))
        phones_per_word[idx] += 1
    return phones_per_word


def install_english_only_melo_stubs() -> None:
    """Prevent MeloTTS from importing 6 unused languages and 3 extra BERT tokenizers."""
    unused = (
        "melo.text.chinese",
        "melo.text.japanese",
        "melo.text.chinese_mix",
        "melo.text.korean",
        "melo.text.french",
        "melo.text.spanish",
    )
    for mod_name in unused:
        if mod_name in sys.modules:
            continue
        mod = types.ModuleType(mod_name)
        mod.text_normalize = lambda x: x
        mod.g2p = lambda x: ([], [], [])
        mod.get_bert_feature = lambda *a, **kw: None
        if mod_name == "melo.text.japanese":
            mod.distribute_phone = distribute_phone
        sys.modules[mod_name] = mod


def load_custom_lexicon(path: str = _LEXICON_PATH) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Load lowercase word overrides and case-sensitive uppercase acronym overrides."""
    global _CUSTOM_LEXICON_CACHE
    if path == _LEXICON_PATH and _CUSTOM_LEXICON_CACHE is not None:
        return _CUSTOM_LEXICON_CACHE

    words: dict[str, list[str]] = {}
    upper: dict[str, list[str]] = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            for k, v in (data.get("words") or {}).items():
                if isinstance(v, list) and v:
                    words[str(k).strip().lower()] = [str(x) for x in v]
            for k, v in (data.get("upper_case_sensitive") or {}).items():
                if isinstance(v, list) and v:
                    upper[str(k).strip().upper()] = [str(x) for x in v]

    if path == _LEXICON_PATH:
        _CUSTOM_LEXICON_CACHE = (words, upper)
    return words, upper


def reload_custom_lexicon() -> None:
    """Clear the cached lexicon so disk edits take effect immediately."""
    global _CUSTOM_LEXICON_CACHE
    _CUSTOM_LEXICON_CACHE = None


def _expand_time_preserve_ampm(text: str) -> str:
    """Expand HH:MM times while keeping AM/PM uppercase so G2P spells them cleanly."""
    from melo.text.english_utils.time_norm import _expand_num

    def _sub(match: re.Match) -> str:
        hour = int(match.group(1))
        past_noon = hour >= 12
        parts: list[str] = []
        if hour > 12:
            hour -= 12
        elif hour == 0:
            hour = 12
            past_noon = True
        parts.append(_expand_num(hour))
        minute = int(match.group(6))
        if minute > 0:
            if minute < 10:
                parts.append("oh")
            parts.append(_expand_num(minute))
        am_pm = match.group(7)
        if am_pm is None:
            parts.append("PM" if past_noon else "AM")
        else:
            parts.append(am_pm.replace(".", "").upper())
        return " ".join(parts)

    return _TIME_NORM_RE.sub(_sub, text)


def text_normalize(text: str) -> str:
    """Normalize times, numbers, and titles while preserving letter casing for acronyms."""
    from melo.text.english_utils.abbreviations import expand_abbreviations
    from melo.text.english_utils.number_norm import normalize_numbers

    out = _expand_time_preserve_ampm(text)
    out = normalize_numbers(out)
    out = expand_abbreviations(out)
    return out


def _arpa_to_phones_tones(arpa_seq: list[str]) -> tuple[list[str], list[int]]:
    from melo.text.english import arpa, post_replace_ph, refine_ph

    phones: list[str] = []
    tones: list[int] = []
    for ph in arpa_seq:
        if ph in arpa or re.search(r"\d$", ph):
            p, tn = refine_ph(ph)
        else:
            p, tn = ph.lower(), 0
        phones.append(post_replace_ph(p))
        tones.append(tn)
    return phones, tones


def _append_possessive(phones: list[str], tones: list[int]) -> tuple[list[str], list[int]]:
    if not phones:
        return ["z"], [0]
    last = phones[-1].lower()
    if last in _SIBILANT_END_PHONES:
        return phones + ["ih", "z"], tones + [1, 0]
    if last in _VOICELESS_END_PHONES:
        return phones + ["s"], tones + [0]
    return phones + ["z"], tones + [0]


def _build_cased_and_pos_queues(norm_text: str, pos_tagger: Any, word_tokenize: Any):
    letters = [c for c in norm_text if c.isalpha()]
    is_shouting = bool(letters) and (sum(1 for c in letters if c.isupper()) > 0.7 * len(letters))

    cased_queues: dict[str, deque[str]] = defaultdict(deque)
    for m in _CASED_TOKEN_RE.finditer(norm_text):
        tok = m.group(0)
        cased_queues[tok.lower()].append(tok)

    pos_queues: dict[str, deque[str]] = defaultdict(deque)
    try:
        tokens = word_tokenize(norm_text.lower())
        for w, tag in pos_tagger(tokens):
            pos_queues[w].append(tag)
    except Exception:
        pass
    return is_shouting, cased_queues, pos_queues


def _merge_wordpiece_groups(
    tokenized: list[str],
    custom_words: dict[str, list[str]],
) -> list[tuple[int, str]]:
    """Group WordPiece tokens into whole words, contractions, possessives, and known hyphenations."""
    raw_groups: list[list[str]] = []
    for tok in tokenized:
        if tok.startswith("##") and raw_groups:
            raw_groups[-1].append(tok[2:])
        else:
            raw_groups.append([tok])

    merged: list[tuple[int, str]] = []
    i = 0
    n = len(raw_groups)
    while i < n:
        g0 = raw_groups[i]
        w0 = "".join(g0)
        if i + 2 < n and raw_groups[i + 1] == ["'"]:
            w2 = "".join(raw_groups[i + 2])
            joined = f"{w0}'{w2}"
            if w0.isalpha() and (
                w2 in _CONTRACTIONS_ARPABET
                or w2 in _CONTRACTION_SUFFIXES
                or joined in _CONTRACTIONS_ARPABET
                or joined == "o'clock"
            ):
                merged.append((len(g0) + 1 + len(raw_groups[i + 2]), joined))
                i += 3
                continue
        if i + 2 < n and raw_groups[i + 1] == ["-"]:
            w2 = "".join(raw_groups[i + 2])
            hyph = f"{w0}-{w2}"
            if hyph in custom_words:
                merged.append((len(g0) + 1 + len(raw_groups[i + 2]), hyph))
                i += 3
                continue
        merged.append((len(g0), w0))
        i += 1
    return merged


def _spell_acronym(letters: str) -> tuple[list[str], list[int]]:
    arpa_seq: list[str] = []
    for ch in letters.lower():
        if ch in _LETTER_ARPABET:
            arpa_seq.extend(_LETTER_ARPABET[ch])
    return _arpa_to_phones_tones(arpa_seq)


def _resolve_word_phonemes(
    w: str,
    orig_word: str,
    is_shouting: bool,
    pos_tag: str | None,
    custom_words: dict[str, list[str]],
    upper_words: dict[str, list[str]],
    eng_dict: dict[str, Any],
    g2p_en_inst: Any,
) -> tuple[list[str], list[int]]:
    from melo.text.english import refine_syllables

    if not is_shouting and orig_word.isupper() and orig_word in upper_words:
        return _arpa_to_phones_tones(upper_words[orig_word])

    if w in custom_words:
        return _arpa_to_phones_tones(custom_words[w])

    if w in _CONTRACTIONS_ARPABET:
        return _arpa_to_phones_tones(_CONTRACTIONS_ARPABET[w])

    if (
        not is_shouting
        and orig_word.isalpha()
        and orig_word.isupper()
        and 2 <= len(orig_word) <= 5
        and orig_word not in _PRONOUNCABLE_ALLCAPS
    ):
        return _spell_acronym(orig_word)

    if w.endswith("'s") and len(w) > 2:
        base = w[:-2]
        bp, bt = _resolve_word_phonemes(
            base,
            orig_word[:-2] if orig_word.lower().endswith("'s") else base,
            is_shouting,
            pos_tag,
            custom_words,
            upper_words,
            eng_dict,
            g2p_en_inst,
        )
        return _append_possessive(bp, bt)

    homographs = getattr(g2p_en_inst, "homograph2features", {})
    if w in homographs and pos_tag:
        pron1, pron2, pos1 = homographs[w]
        chosen = pron1 if pos_tag.startswith(pos1) else pron2
        return _arpa_to_phones_tones(chosen)

    if w.upper() in eng_dict:
        return refine_syllables(eng_dict[w.upper()])

    raw_phs = [p for p in g2p_en_inst(w) if p != " "]
    return _arpa_to_phones_tones(raw_phs)


def g2p(text: str, pad_start_end: bool = True, tokenized: list[str] | None = None):
    """Convert normalized English text into `(phones, tones, word2ph)` with lexicon & homograph support."""
    from g2p_en.g2p import pos_tag as nltk_pos_tag, word_tokenize as nltk_word_tokenize
    from melo.text.english import _g2p as g2p_en_inst, eng_dict, post_replace_ph, tokenizer

    if tokenized is None:
        tokenized = tokenizer.tokenize(text)

    custom_words, upper_words = load_custom_lexicon()
    is_shouting, cased_queues, pos_queues = _build_cased_and_pos_queues(
        text,
        nltk_pos_tag,
        nltk_word_tokenize,
    )
    groups = _merge_wordpiece_groups(tokenized, custom_words)

    phones: list[str] = []
    tones: list[int] = []
    word2ph: list[int] = []

    for word_len, w in groups:
        orig_word = cased_queues[w].popleft() if cased_queues.get(w) else w
        pos_tag = pos_queues[w].popleft() if pos_queues.get(w) else None
        p_list, t_list = _resolve_word_phonemes(
            w, orig_word, is_shouting, pos_tag, custom_words, upper_words, eng_dict, g2p_en_inst
        )
        p_list = [post_replace_ph(p) for p in p_list]
        phones.extend(p_list)
        tones.extend(t_list)
        word2ph.extend(distribute_phone(len(p_list), word_len))

    if pad_start_end:
        phones = ["_"] + phones + ["_"]
        tones = [0] + tones + [0]
        word2ph = [1] + word2ph + [1]

    return phones, tones, word2ph


def warmup_bert(device: str = "cuda:0", use_fp16: bool | None = None) -> None:
    """Pre-load `bert-base-uncased` onto `device` (FP16 on CUDA) to avoid first-call stutter."""
    import torch
    from transformers import AutoModelForMaskedLM

    global _BERT_MODEL, _BERT_DEVICE, _BERT_FP16
    target_fp16 = bool(device.startswith("cuda") and torch.cuda.is_available()) if use_fp16 is None else use_fp16

    with _BERT_LOCK:
        if _BERT_MODEL is not None and _BERT_DEVICE == device:
            return
        model = AutoModelForMaskedLM.from_pretrained("bert-base-uncased")
        if target_fp16:
            model = model.half()
        model = model.to(device).eval()
        _BERT_MODEL = model
        _BERT_DEVICE = device
        _BERT_FP16 = target_fp16


def get_bert_feature(text: str, word2ph: list[int], device: str | None = None):
    """Extract phone-aligned BERT hidden states using the pre-warmed model."""
    import torch
    from melo.text.english import tokenizer

    target_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if _BERT_MODEL is None or _BERT_DEVICE != target_device:
        warmup_bert(device=target_device)

    with torch.no_grad():
        inputs = tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        with torch.amp.autocast(device_type="cuda", enabled=_BERT_FP16 and target_device.startswith("cuda")):
            res = _BERT_MODEL(**inputs, output_hidden_states=True)
        hidden = res["hidden_states"][-3][0].float().cpu()

    assert inputs["input_ids"].shape[-1] == len(word2ph), (
        f"Token/word2ph mismatch: {inputs['input_ids'].shape[-1]} vs {len(word2ph)}"
    )
    repeated = [hidden[i].repeat(word2ph[i], 1) for i in range(len(word2ph))]
    return torch.cat(repeated, dim=0).T


def patch_melo_english() -> None:
    """Register enhanced English G2P & BERT handlers onto MeloTTS language maps."""
    import melo.text as melo_text
    from melo.text import english as melo_en, english_bert as melo_en_bert

    melo_en.text_normalize = text_normalize
    melo_en.g2p = g2p
    melo_en.get_bert_feature = get_bert_feature
    melo_en_bert.get_bert_feature = get_bert_feature
    if hasattr(melo_text, "cleaner") and hasattr(melo_text.cleaner, "language_module_map"):
        melo_text.cleaner.language_module_map["EN"] = melo_en
