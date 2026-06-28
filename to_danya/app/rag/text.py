from __future__ import annotations

import re
from collections import Counter


TOKEN_RE = re.compile(r"[a-zа-яё0-9]{2,}", re.IGNORECASE)

STOP_WORDS = {
    "для",
    "или",
    "как",
    "при",
    "что",
    "это",
    "его",
    "она",
    "они",
    "уже",
    "над",
    "под",
    "без",
    "между",
    "компания",
    "ооо",
    "ао",
    "инн",
    "the",
    "and",
    "for",
    "with",
}


def tokenize(text: str) -> list[str]:
    tokens = [token.lower().replace("ё", "е") for token in TOKEN_RE.findall(text)]
    return [token for token in tokens if token not in STOP_WORDS]


def term_counts(text: str) -> Counter[str]:
    return Counter(tokenize(text))

