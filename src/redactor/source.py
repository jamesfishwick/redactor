"""The word a reader produces, and the one reader that needs no browser.

`from_html` answers which words a page holds and nothing else, which is all
`--no-image` asks for. Every reader that feeds a render fills in the box a
word occupies too, because redaction has to know where a word physically
sits. Those readers live in `dom.py`, which has a browser to ask.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import requests

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
)
_TAGS = re.compile(r"(?is)<(script|style|svg|nav|footer|head)[^>]*>.*?</\1>")
_ANY = re.compile(r"(?s)<[^>]+>")


@dataclass(frozen=True)
class Word:
    text: str
    left: int = 0
    top: int = 0
    width: int = 0
    height: int = 0
    line: str = ""
    # The line box this word sits on, from the layout engine. Zero when the
    # producer had no browser to ask, which `_bands` falls back for.
    line_top: int = 0
    line_height: int = 0

    @property
    def placed(self) -> bool:
        return self.width > 0


def from_html(url: str, timeout: int = 30) -> list[Word]:
    import html as htmllib

    body = requests.get(url, headers={"User-Agent": UA}, timeout=timeout).text
    body = _TAGS.sub(" ", body)
    text = htmllib.unescape(_ANY.sub(" ", body))
    return [Word(w) for w in text.split() if normalize_ok(w)]


def normalize_ok(token: str) -> bool:
    return bool(re.search(r"[A-Za-z]", token))


