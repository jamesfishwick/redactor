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
    """May this token be part of a poem?

    A letter is required because the form is counted from letters, and a
    digit disqualifies for the same reason. `prosody` strips everything but
    letters before the CMU lookup, so a digit is silently worth nothing:
    "2026" counted zero syllables and "52-year-old" counted two, and a
    published tanka's second line read "grandmother's 52-year-old Christmas"
    at a counted seven against a spoken ten. Counted from CMU, reading the
    numeral as "fifty-two": grandmother's 3, fifty 2, two 1, year 1, old 1,
    Christmas 2. A token worth zero can also be inserted anywhere in a line
    at no cost to the count, so the draw has an active reason to prefer one.

    Spelling the digits out would need a pronunciation convention the page
    cannot supply, since "2026" is read both "twenty twenty-six" and "two
    thousand twenty-six". Refusing the token keeps the count honest. It is
    cheap: across four pages and 5,481 words, 10 tokens carry both a letter
    and a digit, all of them statute citations and image codes.
    """
    return bool(re.search(r"[A-Za-z]", token)) and not re.search(r"[0-9]", token)


