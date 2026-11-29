"""How much the sampler should want each word.

`Space` counts its space exactly and `sample` draws in proportion to that
count, so every valid poem is equally likely. That is the wrong target once a
page admits billions: a 300-word page gives 2,551,555,502 pentameters at three
runs, and sixty uniform draws out of those is sixty poems nobody chose. A
ranker then picks the best of sixty accidents.

A weight per word is the most the table can carry. The sampler's branch is
keep-or-skip at one word, so a score that decomposes over single words folds
into the transition for free, while anything about the poem as a whole does
not. That is a real ceiling: it can say a word is dull, never that a line is.
The model still judges what comes out.
"""

from __future__ import annotations

from collections import Counter

from .prosody import FUNCTION_WORDS, normalize

FUNCTION_WEIGHT = 0.25
"""What a word on the function list is worth against one that is not.

Lexical density is the one signal available without a corpus, and it is the
difference between a poem and a page's connective tissue: sampling a 300-word
page uniformly for a pentameter gave `a truth almost ever comes the music`,
which carries two words off `FUNCTION_WORDS` out of seven and scans perfectly.
A reader counts four, since `almost` and `ever` do no more work here. Either
count is the complaint."""

RARITY_FLOOR = 0.5
"""Multiplier for the content word repeated most on the page, against 1.0 for a
word used once.

It scales whatever the density step left, so a function word repeated most
lands at `FUNCTION_WEIGHT * RARITY_FLOOR`, which is 0.125 and not 0.5.

There is no frequency corpus in this package and nothing here adds one. A
word's count within the page is the better signal anyway: it measures what is
distinctive on *this* page, so a technology blog is not punished for saying
`agent` the way a general word list would punish it."""


def weights(words, function_weight: float = FUNCTION_WEIGHT,
            rarity_floor: float = RARITY_FLOOR) -> list[float]:
    """A weight per word, for `Space(weights=...)`.

    Multiplicative down a path, so a poem's weight is the product over the words
    it keeps. Each weight sits in (0, 1], which bounds a path at 1 and keeps the
    table's arithmetic from growing with the form. It also means the draw leans
    toward poems that keep fewer, heavier words, since the bound binds harder
    the more factors a path carries. Weights above 1 would invert that into a
    runaway preference for length, which nothing here wants.

    Rarity is normalised against the most repeated *content* word, not the most
    repeated word. On any English page the commonest token is a function word,
    and using it set the denominator so high that rarity stopped separating the
    words the sampler actually chooses between. On a page of 900 `the`, 50
    `agent` and 2000 distinct tokens, `agent` weighed 0.9727 against 1.0000 for
    a word used once, a gap of 2.7% against the eightfold step density applies.
    Against the content scale it weighs 0.5000, so the content words on that
    page span the twofold range the floor is set to give them.
    """
    texts = [normalize(getattr(w, "text", w)) for w in words]
    seen = Counter(t for t in texts if t)
    content = [n for t, n in seen.items() if t not in FUNCTION_WORDS]
    most = max(content, default=1)

    out = []
    for t in texts:
        if not t:
            # Punctuation and the like. Neutral: the form decides these.
            out.append(1.0)
            continue
        w = function_weight if t in FUNCTION_WORDS else 1.0
        if most > 1:
            # Linear in how often the page repeats it, down to the floor. A
            # function word can outrun the content scale, so the share is
            # clamped and it simply bottoms out.
            share = min(1.0, (seen[t] - 1) / (most - 1))
            w *= 1.0 - share * (1.0 - rarity_floor)
        out.append(w)
    return out
