"""Định dạng và kiểm chứng citation: [P001, trang 3]. Citation phải trỏ tới chunk có thật trong context."""
from __future__ import annotations

import re
import unicodedata

GROUP_RE = re.compile(r"\[([^\[\]]*?trang[^\[\]]*?)\]", re.IGNORECASE)
PAIR_RE = re.compile(r"(P\d{3,})\s*,?\s*trang\s*(\d+)", re.IGNORECASE)
INVALID_MARK = "[nguồn không hợp lệ]"


def format_citation(document_id: str, page: int) -> str:
    return f"[{document_id}, trang {page}]"


def extract_citations(text: str) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for g in GROUP_RE.findall(text or ""):
        out.extend((d.upper(), int(p)) for d, p in PAIR_RE.findall(g))
    return out


def validate_citations(text: str, allowed: set[tuple[str, int]]) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    valid, invalid = [], []
    for c in extract_citations(text):
        (valid if c in allowed else invalid).append(c)
    return valid, invalid


def sanitize_answer(text: str, allowed: set[tuple[str, int]]) -> tuple[str, list[tuple[str, int]]]:
    """Thay mọi nhóm citation chứa nguồn không có trong context bằng nhãn cảnh báo."""
    invalid_all: list[tuple[str, int]] = []

    def repl(m: re.Match) -> str:
        pairs = [(d.upper(), int(p)) for d, p in PAIR_RE.findall(m.group(1))]
        bad = [p for p in pairs if p not in allowed]
        if not pairs:
            return m.group(0)
        if bad:
            invalid_all.extend(bad)
            return INVALID_MARK
        return "; ".join(format_citation(d, p) for d, p in pairs) if len(pairs) > 1 else format_citation(*pairs[0])

    return GROUP_RE.sub(repl, text or ""), invalid_all


def normalize_for_match(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").casefold()
    return re.sub(r"\s+", " ", t).strip()


def quote_in_text(quote: str, text: str) -> bool:
    """Đối chiếu trích dẫn, kể cả khoảng trắng bị chèn khi trích xuất PDF."""
    q, t = normalize_for_match(quote), normalize_for_match(text)
    if len(q) < 8:
        return False
    if q in t:
        return True
    strip = lambda s: re.sub(r"[^\w\s]", "", s)
    q2, t2 = re.sub(r"\s+", " ", strip(q)).strip(), re.sub(r"\s+", " ", strip(t))
    if len(q2) >= 8 and q2 in t2:
        return True

    # A PDF can split a word or insert a space after a decimal comma.
    # Require the same characters in order and preserve boundaries between digits.
    parts = [re.escape(q[0])]
    for left, right in zip(q, q[1:]):
        if left != " " and right != " " and not (left.isdecimal() and right.isdecimal()):
            parts.append(" ?")
        parts.append(re.escape(right))
    start = r"(?<!\w)" if q[0].isalnum() else ""
    end = r"(?!\w)" if q[-1].isalnum() else ""
    return re.search(start + "".join(parts) + end, t) is not None
