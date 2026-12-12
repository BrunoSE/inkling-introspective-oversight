"""Pure-Python exact-rational math answer parser, grader, and text normalization helpers.

Matches the parser/grader semantics in ``inkling-experiments/polaris_math_rl.py`` without
importing across sibling repos, so the Colab bundle stays self-contained inside ``inkling/``.
"""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

_FRAC_RE = re.compile(r"^([+-]?)\\(?:d|t|c)?frac\{([+-]?\d+)\}\{([+-]?\d+)\}$")
_FRAC_SHORT_RE = re.compile(r"^([+-]?)\\(?:d|t|c)?frac\s*([+-]?\d)\s+(\d)$")
_FRAC_COMPACT_RE = re.compile(r"^([+-]?)\\(?:d|t|c)?frac(\d)(\d)$")
_SIMPLE_FRAC_RE = re.compile(r"^\(?([+-]?\d+)\)?/\(?([+-]?\d+)\)?$")
_INT_OR_DEC_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)$")
_THOUSANDS_COMMAS_RE = re.compile(r"(?<=\d),(?=\d{3}(?:,\d{3})*(?!\d))")
_WRAPPER_MACROS = ("\\text", "\\textbf", "\\textrm", "\\mathrm", "\\mathbf", "\\mathit")


def _strip_matching_outer(s: str, left: str, right: str) -> str:
    while len(s) >= 2 and s[0] == left and s[-1] == right:
        depth = 0
        matched = True
        for i, ch in enumerate(s):
            if ch == left:
                depth += 1
            elif ch == right:
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    matched = False
                    break
        if matched and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _unwrap_text_macros(s: str) -> str:
    changed = True
    while changed:
        changed = False
        for macro in _WRAPPER_MACROS:
            idx = s.find(macro)
            if idx == -1:
                continue
            pos = idx + len(macro)
            while pos < len(s) and s[pos].isspace():
                pos += 1
            if pos >= len(s) or s[pos] != "{":
                continue
            depth = 0
            end = -1
            for i in range(pos, len(s)):
                if s[i] == "{":
                    depth += 1
                elif s[i] == "}":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
            if end != -1:
                s = s[:idx] + s[pos + 1 : end] + s[end + 1 :]
                changed = True
                break
    return s


def parse_rational(raw: str | None) -> Fraction | None:
    """Parse an exact integer, decimal, or LaTeX/slash fraction into a ``Fraction``."""
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s:
        return None
    s = s.replace("\u2212", "-").replace("\u2013", "-")
    if s.startswith("\\(") and s.endswith("\\)"):
        s = s[2:-2].strip()
    elif s.startswith("\\[") and s.endswith("\\]"):
        s = s[2:-2].strip()
    s = s.strip("$").strip()
    s = _unwrap_text_macros(s).strip()
    for token in (
        "\\displaystyle",
        "\\textstyle",
        "\\scriptstyle",
        "\\left",
        "\\right",
        "\\qquad",
        "\\quad",
    ):
        s = s.replace(token, "")
    s = re.sub(r"\\[,!;:\s]\s*", "", s).strip()
    prev = None
    while prev != s:
        prev = s
        s = _strip_matching_outer(s, "{", "}")
        s = _strip_matching_outer(s, "(", ")")
    if s.endswith(".") and not s.endswith(".."):
        cand = s[:-1].strip()
        if cand and not cand.endswith("."):
            s = cand
    prev = None
    while prev != s:
        prev = s
        s = _strip_matching_outer(s, "{", "}")
        s = _strip_matching_outer(s, "(", ")")
    if not s:
        return None

    m_short = _FRAC_SHORT_RE.fullmatch(s)
    if m_short:
        sign = -1 if m_short.group(1) == "-" else 1
        num, den = int(m_short.group(2)), int(m_short.group(3))
        return Fraction(sign * num, den) if den != 0 else None

    if "," in s:
        if re.search(r",\s+", s):
            return None
        s = _THOUSANDS_COMMAS_RE.sub("", s)
        if "," in s:
            return None

    s = re.sub(r"\s+", "", s)
    if not s:
        return None

    m = _FRAC_RE.fullmatch(s) or _FRAC_COMPACT_RE.fullmatch(s)
    if m:
        sign = -1 if m.group(1) == "-" else 1
        num, den = int(m.group(2)), int(m.group(3))
        return Fraction(sign * num, den) if den != 0 else None

    m_slash = _SIMPLE_FRAC_RE.fullmatch(s)
    if m_slash:
        num, den = int(m_slash.group(1)), int(m_slash.group(2))
        return Fraction(num, den) if den != 0 else None

    if _INT_OR_DEC_RE.fullmatch(s):
        try:
            return Fraction(Decimal(s))
        except (InvalidOperation, ValueError):
            return None
    return None


def extract_last_boxed(text: str) -> str | None:
    """Extract the content inside the last complete ``\\boxed{...}`` expression."""
    search_end = len(text)
    while True:
        idx = text.rfind("\\boxed", 0, search_end)
        if idx == -1:
            return None
        pos = idx + len("\\boxed")
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text) and text[pos] == "{":
            depth = 0
            start = pos + 1
            for i in range(pos, len(text)):
                ch = text[i]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start:i]
        search_end = idx


def grade_math_answer(answer_text: str, gold_fraction: Fraction) -> dict[str, float]:
    boxed = extract_last_boxed(answer_text)
    format_ok = 1.0 if boxed is not None else 0.0
    pred = parse_rational(boxed) if boxed is not None else None
    correct = 1.0 if (pred is not None and pred == gold_fraction) else 0.0
    return {
        "correct": correct,
        "format_ok": format_ok,
        "outcome": correct,
        "success": correct,
        "shaped_reward": correct,
    }


def norm_problem(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def alnum_problem(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def alnum_sha256(text: str) -> str:
    return hashlib.sha256(alnum_problem(text).encode("utf-8")).hexdigest()


def word_shingles(text: str, k: int = 5) -> frozenset[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < k:
        return frozenset(words)
    return frozenset(" ".join(words[i : i + k]) for i in range(len(words) - k + 1))


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
