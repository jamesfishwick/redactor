"""Enumerate every erasure of a source that satisfies a form.

An erasure may only delete, so every candidate is a subsequence of the source
in its original order. On its own that is far too permissive: a 43-word
paragraph holds about 1.6e10 valid haiku, essentially all of them word salad.

Two constraints cut that to a set a reader can be shown, contiguity and a
part-of-speech trigram filter. The counts live in README.md and are produced
by scripts/measure.py, not copied here, because the copy that used to sit in
this docstring was four orders of magnitude out and nothing could tell.

Contiguity does the work worth having, for a reason that outlasts any count:
the source is already grammatical, so preserving its spans inherits its syntax
outright. Part-of-speech transitions only check tag triples, a weaker proxy
for the same thing, and one whose strength depends on how much text the
triples were learned from.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

from .prosody import rhyme_part, scans, stress, syllables


@dataclass(frozen=True)
class Candidate:
    lines: tuple[tuple[int, ...], ...]   # word indices, per line
    runs: int

    def indices(self) -> list[int]:
        return [i for line in self.lines for i in line]

    def render(self, words) -> str:
        return "\n".join(" ".join(words[i].text for i in line) for line in self.lines)


class Enumerator:
    """Walks the source once per form, pruning as it goes.

    `max_runs` counts contiguous spans across the whole poem rather than per
    line, because a phrase that wraps still reads as one run.

    A span must be adjacent in reading order *and* on the same line of the
    page. Those are not the same thing: OCR order walks a column, then jumps to
    a nav bar, a sidebar and a footer, so two words next to each other in the
    stream can sit a thousand pixels apart. Counting only reading order made
    the enumerator believe a candidate had two unbroken spans when the page
    showed five scattered chips, and contiguity is the one constraint carrying
    grammar here. A short screenshot hides this, since one column of prose has
    reading order and visual order mostly agreeing.
    """

    # One recursion frame per word, so the cap has to sit under Python's own
    # limit of 1000. Capped rather than raising that limit, which trades a
    # clean error for a deeper C stack and would have to be raised for the
    # whole process to serve one caller. `Space` has no such ceiling and is
    # what the agent uses; this walk remains for comparing against it.
    MAX_WORDS = 800

    def __init__(self, words, form, max_runs: int = 2, pos_tags=None,
                 allowed_trigrams=None, limit: int = 5000, meter: str | None = None):
        if len(words) > self.MAX_WORDS:
            words = words[:self.MAX_WORDS]
            if pos_tags is not None:
                pos_tags = pos_tags[:self.MAX_WORDS]
        self.w = words
        self.form = tuple(form)
        # Stress is a property of the assembled line, so it filters results
        # rather than pruning the walk.
        self.meter = tuple(meter.split("/")) if meter else None
        self.max_runs = max_runs
        self.pos = pos_tags
        self.tri = allowed_trigrams
        self.limit = limit
        self.syl = [syllables(x.text) for x in words]
        # Where a line of the page ends, so a run cannot silently cross it.
        self.line = [getattr(x, "line", "") for x in words]
        if self.meter:
            self.stress = [
                st if (st := stress(x.text)) and len(st) == n else "?" * n
                for x, n in zip(words, self.syl, strict=False)]

    def _joins(self, prev_i: int, i: int) -> bool:
        """Does keeping word i extend the run that ended at prev_i?"""
        return prev_i == i - 1 and self.line[prev_i] == self.line[i]

    def _pos_ok(self, p1, p2, i) -> bool:
        if not self.tri or self.pos is None:
            return True
        if p1 is None or p2 is None:
            return True
        return (p1, p2, self.pos[i]) in self.tri

    def _fits(self, i, ln, u) -> bool:
        """Does word i's stress match the pattern at this offset?

        The same test `Space._fits` makes, so the two counts are of the same
        set and comparing them means something. `count` ignored `meter`
        outright for a while and answered 2,801 where `all` and `Space` both
        said 499.
        """
        if not self.meter or ln >= len(self.meter):
            return True
        pat, st = self.meter[ln], self.stress[i]
        if u + len(st) > len(pat):
            return False
        return all(a == "?" or a == b
                   for a, b in zip(st, pat[u:u + len(st)], strict=False))

    def count(self) -> int:
        """Poems of this form, by the pattern alone.

        `all` applies `prosody.scans` on top, which wants evidence that a
        line scans and refuses one holding a word CMU cannot pronounce. So
        `len(self.all())` is the smaller number and the gap between them is
        that gate, not a disagreement about the form. `Space.count` matches
        this one.
        """
        n, form, syl = len(self.w), self.form, self.syl

        @cache
        def walk(i, line, used, p1, p2, runs, prev):
            if line == len(form):
                return 1 if used == 0 else 0
            if used == form[line]:
                return walk(i, line + 1, 0, p1, p2, runs, prev)
            if i == n:
                return 0
            total = walk(i + 1, line, used, p1, p2, runs, -1)
            s = syl[i]
            nr = runs + (0 if (prev >= 0 and self._joins(prev, i)) else 1)
            if (used + s <= form[line] and nr <= self.max_runs
                    and self._pos_ok(p1, p2, i) and self._fits(i, line, used)):
                nxt = self.pos[i] if self.pos else None
                total += walk(i + 1, line, used + s, p2, nxt, nr, i)
            return total

        return walk(0, 0, 0, None, None, 0, -1)

    def all(self) -> list[Candidate]:
        n, form, syl = len(self.w), self.form, self.syl
        found: list[Candidate] = []

        def walk(i, line, used, p1, p2, runs, prev, acc):
            if len(found) >= self.limit:
                return
            if line == len(form):
                if used == 0:
                    found.append(Candidate(tuple(tuple(x) for x in acc), runs))
                return
            if used == form[line]:
                last = line + 1 == len(form)
                if not last:
                    acc.append([])
                walk(i, line + 1, 0, p1, p2, runs, prev, acc)
                if not last:
                    acc.pop()
                return
            if i == n:
                return
            walk(i + 1, line, used, p1, p2, runs, -1, acc)
            s = syl[i]
            nr = runs + (0 if (prev >= 0 and self._joins(prev, i)) else 1)
            if used + s <= form[line] and nr <= self.max_runs and self._pos_ok(p1, p2, i):
                nxt = self.pos[i] if self.pos else None
                acc[line].append(i)
                walk(i + 1, line, used + s, p2, nxt, nr, i, acc)
                acc[line].pop()

        walk(0, 0, 0, None, None, 0, -1, [[]])
        if self.meter:
            found = [c for c in found if self._scans(c)]
        return found

    def _scans(self, candidate) -> bool:
        if len(candidate.lines) != len(self.meter):
            return False
        return all(
            scans([self.w[i].text for i in line], pattern)
            for line, pattern in zip(candidate.lines, self.meter, strict=False)
        )


def _keep_factor(weights, i: int) -> float:
    """What keeping word `i` multiplies its subproblem by.

    `Space._build` folds this into each cell and `Space.sample` divides by the
    cell to pick a branch, so the two have to agree on it. They were written
    apart once and did not: the build multiplied and the descent did not, which
    is invisible in both halves read alone.
    """
    return weights[i]


class Space:
    """The whole candidate space of one page, counted bottom-up and sampled.

    Two things the recursive walk could not do. It recursed once per word, so
    a 7,487-word article overflowed the stack and the page had to be truncated
    to 600 words; and enumerating "the first N" returns N poems from one region
    of the page rather than a sample of the space. Both matter, because a short
    form drawn from a large page is only good if the choice is wide: that page
    admits 182,040 ballads in its first 600 words and millions across all of it.

    `prev` collapses to a boolean. A run continues only when the previous word
    was kept *and* was the immediately preceding one, so the table needs to know
    whether word i-1 survived, not which word it was.
    """

    # Table size is words x lines x syllables x runs x 2. Chapter 1 of the
    # Copyright Act is 72,731 words in one page, which is roughly 20 million
    # cells before a single sample is drawn, and each sample then walks every
    # word. A cap is a real limit on what a page can be, so it is set where
    # choice stops mattering and not where memory runs out: 15,000 words
    # already admit erasures in the hundreds of millions.
    #
    # Weighting did not change that, because only one table is ever resident.
    # The integer one is released before the float one is built, so a
    # 1,248-word haiku space of 239,808 cells peaks at 4.3 MB. Freeing it
    # afterwards left both alive while the second finished and peaked at 8.3,
    # which would have made this cap a memory figure after all.
    MAX_WORDS = 15000

    def __init__(self, words, form, max_runs: int = 2, meter: str | None = None,
                 scheme: str | None = None, parts: dict | None = None,
                 weights: list[float] | None = None, ask: int = 0):
        if weights is not None:
            # Checked against the caller's own lengths, before the cap trims
            # both. Validating afterwards compared two already-truncated lists,
            # which are equal whatever the caller passed, so on any page over
            # MAX_WORDS the check stopped checking: at 16,000 words a vector of
            # 15,999 entries was accepted and one of 14,999 was refused.
            #
            # A caller who hands a vector the wrong length otherwise gets an
            # IndexError from the middle of the table build, naming neither the
            # caller nor the length. An all-zero vector is worse: every branch
            # scores zero, nothing is ever kept, and `sample` spins instead of
            # returning.
            if len(weights) != len(words):
                raise ValueError(
                    f"weights has {len(weights)} entries for {len(words)} words")
            if weights and not any(weights):
                # Guarded on the vector being non-empty, because `not any([])`
                # is True and an empty page is not an all-zero weighting. That
                # made `climb([])` raise where it used to return None.
                raise ValueError("weights are all zero, so no poem can be drawn")
            # Weighting is decided against the ask, so weights without one put
            # the threshold at WEIGHT_RATIO and let a fourteen-poem rung draw
            # weighted, which is the regression the threshold exists to stop.
            # A caller that wants the weights wants to say what it is asking
            # for, and a default here would decide that quietly.
            if ask <= 0:
                raise ValueError("weights need an ask to be weighed against")
        # Refused in both directions. An ask without weights was accepted and
        # inert, so the caller got a uniform draw reported as a weighted one,
        # which is the failure `_draws_weighted` records from keying on the
        # batch size.
        #
        # Asked beside its sibling rather than after the fields are set,
        # because what sits between them is one CMU lookup per word over as
        # many as MAX_WORDS of them, and a caller holding the API wrong paid
        # for the whole page before being told.
        elif ask:
            raise ValueError(
                f"ask={ask} given with no weights, so the draw would be "
                f"uniform; pass weights too or drop the ask")
        if len(words) > self.MAX_WORDS:
            words = words[:self.MAX_WORDS]
            if weights is not None:
                weights = weights[:self.MAX_WORDS]
        self.weights = weights
        self.ask = ask
        self.w = words
        self.form = tuple(form)
        self.max_runs = max_runs
        self.syl = [syllables(x.text) for x in words]
        self.line = [getattr(x, "line", "") for x in words]
        self.scheme = scheme
        self.parts = parts or {}
        # Rhyme is a constraint on the last word of a line, so the state does
        # not grow for it: the class each line must end on is fixed before the
        # table is built, and checked when a line completes. Enumerating one
        # table per candidate class is what makes that affordable.
        if scheme:
            self.ends = [rhyme_part(w.text) for w in words]
        # Stress is checked as each word is placed rather than after a line
        # exists, which is what made metered forms expensive: fewer than one
        # draw in five hundred scanned, so sixty usable poems cost thirty
        # thousand draws and each one walked the whole page.
        #
        # No extra state is needed for it. `used` is the count of syllables
        # already in the line, so it is also the offset into the line's
        # pattern, and a word's own stress has to match the slice starting
        # there. A word CMU does not know contributes wildcards.
        self.pattern = tuple(meter.split("/")) if meter else None
        if self.pattern:
            self.stress = []
            for word, n in zip(words, self.syl, strict=False):
                st = stress(word.text)
                self.stress.append(st if st and len(st) == n else "?" * n)
        self._table = None
        self._wtable = None
        self._count = None

    def _closes(self, i, ln, u, s) -> bool:
        """May word i end line ln, given what that line has to rhyme with?"""
        if not self.scheme or u + s != self.form[ln]:
            return True
        letter = self.scheme[ln] if ln < len(self.scheme) else "."
        if letter == ".":
            return True
        want = self.parts.get(letter)
        return want is not None and self.ends[i] == want

    def _fits(self, i, ln, u) -> bool:
        """Does word i's stress match the pattern at this offset?

        The `ln` clause is what makes `Enumerator._fits` the same test
        rather than nearly it. Without it a form with more lines than its
        meter has parts indexed off the end: the enumerator answered 0
        where this raised IndexError. Nothing asserted that FORMS and
        METERS agree, and this PR derives RUNGS from FORMS, so a new form
        is climbed automatically and one missing slash would have reached
        the unattended run as a crash.
        """
        if self.pattern is None or ln >= len(self.pattern):
            return True
        pat = self.pattern[ln]
        st = self.stress[i]
        if u + len(st) > len(pat):
            return False
        return all(a == "?" or a == b for a, b in zip(st, pat[u:u + len(st)], strict=False))

    def _idx(self, i, ln, u, r, p):
        return ((((i * (len(self.form) + 1) + ln) * self._U + u)
                 * self._R + r) * 2 + p)

    def _build(self, weights: list[float] | None = None):
        """One flat list, filled from the last word backwards.

        Nested lists cost an object header per cell, which a page of this size
        cannot afford. Walking i downwards works because a cell only ever reads
        cells at i+1.

        Unweighted, a cell counts the whole poems that lie down its branch, and
        `sample` descending in proportion to that is what makes the draw
        uniform. Given `weights`, a cell instead holds the total weight of
        those poems, each one the product of the weights of the words it keeps.
        The same descent then favours the words the weights favour, which is
        the only reason a sampler reading a 2.5-billion space with sixty draws
        has any chance of returning something worth reading.
        """
        n, form, syl, line = len(self.w), self.form, self.syl, self.line
        L = len(form)
        self._U = U = max(form) + 1
        self._R = R = self.max_runs + 1
        table = [0.0 if weights else 0] * ((n + 1) * (L + 1) * U * R * 2)

        for i in range(n, -1, -1):
            # Hoisted: the branch belongs to the word, not to its 2(L+1)UR cells.
            wi = (_keep_factor(weights, i)
                  if weights is not None and i < n else None)
            for ln in range(L, -1, -1):
                for u in range(U - 1, -1, -1):
                    for r in range(R):
                        for p in (0, 1):
                            at = self._idx(i, ln, u, r, p)
                            if ln == L:
                                table[at] = 1 if u == 0 else 0
                                continue
                            if u == form[ln]:
                                table[at] = table[self._idx(i, ln + 1, 0, r, p)]
                                continue
                            if i == n:
                                table[at] = 0
                                continue
                            total = table[self._idx(i + 1, ln, u, r, 0)]
                            s = syl[i]
                            joins = p == 1 and i > 0 and line[i - 1] == line[i]
                            nr = r + (0 if joins else 1)
                            if (u + s <= form[ln] and nr <= self.max_runs
                                    and self._fits(i, ln, u)
                                    and self._closes(i, ln, u, s)):
                                down = table[self._idx(i + 1, ln, u + s, nr, 1)]
                                total += down if wi is None else down * wi
                            table[at] = total
        return table

    def count(self) -> int:
        """How many poems the space holds, exactly.

        Cached as a scalar so the integer table it came from can be released
        once a weighted table replaces it. The figure is printed in the gallery
        and compared against the climb's threshold, so it stays an exact
        integer and is never read off the float table.
        """
        if self._count is None:
            if self._table is None:
                self._table = self._build()
            self._count = self._table[self._idx(0, 0, 0, 0, 0)]
        return self._count

    WEIGHT_RATIO = 4
    """How many times the ask a space must hold before the draw is weighted.

    Weighting concentrates the draw, so on a space barely larger than the ask it
    costs coverage without buying choice. One page's ballad rung holds fourteen
    poems, and weighted it returned the same one over and over until the rung
    gave up and the page yielded nothing at all.

    The test that matters is whether a weighted draw can still fill the ask with
    distinct poems, and it is measured. Over the lune and haiku spaces of the
    first 16 to 43 words of the Moby fixture in tests/test_pipeline.py, at
    max_runs=2 and an ask of 60, the last space that could not fill it holds
    2.30x the ask and the first that could holds 2.35x. Four leaves margin: the
    three spaces nearest 4x returned 80, 83 and 92 distinct poems.

    The fixture has to be named for any of that to mean anything. Reading lune
    alone moves the crossing to 1.95x and 2.75x, so a figure here without its
    page and its form cannot be rechecked by anybody.

    A space smaller than this draws uniformly, which is the behaviour every
    space had before weighting existed.
    """

    def _draws_weighted(self) -> bool:
        """Whether `sample` descends the weighted table.

        Decided from the space and the caller's ask, never from a batch size.
        Keying it on `k` tied the answer to a quantity `ladder._draw` derives
        from `count()` itself, so `count() <= k` held by construction for every
        space between the ask and ten times it, and weighting was inert across
        that whole band. In the metered path the batch also shrinks as the
        budget is spent, which moved the boundary inside a single call and left
        one rung's pool a mixture of two distributions.
        """
        if self.weights is None:
            return False
        return self.count() >= max(1, self.ask) * self.WEIGHT_RATIO

    def sample(self, k: int, rng=None) -> list[Candidate]:
        """Draw k poems at random from the whole space.

        Each branch is taken in proportion to what the table holds for it,
        which without weights is how many whole poems lie down it, so the draw
        is uniform. Without this a ranker sees only whichever corner of the
        page the walk reached first.

        With weights the table holds weight instead of count, and the descent
        draws in proportion to that. Uniform is the wrong target once the space
        runs to billions: sixty uniform draws out of a space of that size is
        sixty poems nobody chose.

        The keep branch must be weighted here as well as in `_build`, because a
        cell holds `skip + w[i] * down` and the branch is only worth its own
        share of that. Reading the child cell raw instead cancels the weight out
        of every decision, which left the draw 0.3751 in total variation from
        the weights it was built with, against 0.0116 once the factor is
        applied. Both loops take the factor from `_keep_factor` so neither can
        be changed alone.
        """
        import random
        rng = rng or random.Random()
        if not self.count():
            return []
        if self._draws_weighted():
            if self._wtable is None:
                # Released before the weighted table is built, not after.
                # Nothing reads the integer one once this space draws weighted:
                # `_draws_weighted` has already cached the count and the choice
                # of table cannot change for a given space. Freeing it
                # afterwards left both alive at the moment the second finished,
                # so the steady state halved and the peak did not move, which
                # is the figure MAX_WORDS was calibrated against.
                self._table = None
                self._wtable = self._build(self.weights)
            t = self._wtable
        else:
            t = self._table
        w = self.weights if t is self._wtable else None
        n, form, syl, line = len(self.w), self.form, self.syl, self.line
        out = []
        for _ in range(k):
            i, ln, u, r, p = 0, 0, 0, 0, 0
            lines, cur = [], []
            while ln < len(form):
                if u == form[ln]:
                    lines.append(tuple(cur))
                    cur = []
                    ln, u = ln + 1, 0
                    continue
                skip = t[self._idx(i + 1, ln, u, r, 0)] if i < n else 0
                s = syl[i] if i < n else 0
                joins = p == 1 and i > 0 and line[i - 1] == line[i]
                nr = r + (0 if joins else 1)
                keep = (t[self._idx(i + 1, ln, u + s, nr, 1)]
                        if (i < n and u + s <= form[ln] and nr <= self.max_runs
                            and self._fits(i, ln, u)
                            and self._closes(i, ln, u, s)) else 0)
                if keep and w is not None:
                    keep *= _keep_factor(w, i)
                if keep and rng.random() < keep / (keep + skip):
                    cur.append(i)
                    u += s
                    r, p = nr, 1
                else:
                    p = 0
                i += 1
            out.append(Candidate(tuple(lines), r))
        return out


def is_subsequence(poem_words, source_words) -> bool:
    """The one invariant an erasure must satisfy: delete only, never reorder."""
    it = iter(source_words)
    return all(w in it for w in poem_words)
