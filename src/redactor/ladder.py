"""Try the hardest form a page can satisfy, and say which rung it reached.

Difficulty is measured, not asserted: it is how rarely a page admits the form
at all, out of the erasures that fit it by syllable count. The figures are in
README.md and come from scripts/measure.py, because they are a property of
whichever page is being erased and go stale the moment that page changes.
Rhymed forms sit at the top, and they need a large page before they admit
anything: on one article of 1,975 words the first 260 admitted no rhymed poem
of either shape.

The ordering is worth more than a difficulty badge. A tight metrical form can
only be satisfied by long contiguous spans, so its output inherits the source's
grammar wholesale and reads better than a loose form's. Harder is not a
trade against sense here; it buys sense.

Word-level shapes sit at the bottom. A snowball is legible as a rule and
almost never as a sentence, which makes it a last resort rather than a goal.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from . import weigh
from .candidates import Space
from .prosody import FORMS, METERS, SCHEMES, normalize, rhyme_classes, scans, violations

# hardest first
RUNGS: tuple[str, ...] = (
    "quatrain", "couplet", "ballad", "pentameter", "tetrameter",
    "fib", "cinquain", "tanka", "lune", "haiku",
)

FALLBACK_SHAPES: tuple[str, ...] = ("snowball", "abecedarian", "univocalic:a")


def order(published, rungs: tuple[str, ...] = RUNGS) -> tuple[str, ...]:
    """Rungs to try, the ones the gallery has never shown first.

    `climb` returns the first form in its order that the page admits, and
    hardest-first means a page admitting a pentameter never reaches the six
    rungs below it. That is not difficulty, it is reachability: across the
    first seven erasures published the gallery held two forms out of ten, and
    the six easier ones could only have appeared on a page that admitted
    nothing above them.

    Unseen forms go first, in ladder order, so a hard form is still preferred
    among them and the gallery fills out instead of repeating itself.
    """
    seen = set(published)
    return (tuple(r for r in rungs if r not in seen)
            + tuple(r for r in rungs if r in seen))


def _distinct(candidate, words, scheme: str) -> bool:
    """Do the lines sharing a scheme letter end on different words?

    A word rhymes with itself, so the table cannot tell `know` from `know`,
    and a couplet closing twice on the same word turns out to be the most
    common poem in the space. Identity is a property of the finished poem
    rather than of any one line, so it filters the sample the way the stress
    evidence check does. The pool reported alongside the survivors is the
    table's own count and so includes the poems this rejects.
    """
    seen: dict[str, set[str]] = {}
    for letter, line in zip(scheme, candidate.lines, strict=False):
        if letter == "." or not line:
            continue
        word = normalize(words[line[-1]].text)
        if word in seen.setdefault(letter, set()):
            return False
        seen[letter].add(word)
    return True


@dataclass
class Rung:
    form: str
    metered: bool
    pool: int
    candidates: list


OVERSAMPLE = 10
"""Candidates drawn for each one the ranker is handed.

The ranker used to see `candidates[:shortlist]`, a prefix of a list that was
itself a uniform draw, so it chose the best of sixty accidents. Drawing ten
times as many and keeping the best of them costs only the cheap gates, because
the expensive one runs on the shortlist rather than the pool."""


def _mean_weight(space, c) -> float:
    """What the sampler thought of this poem, per word it keeps.

    Per word rather than total, so a form of fourteen lines is not ranked above
    one of three for being longer."""
    w = getattr(space, "weights", None)
    if not w:
        return 0.0
    idx = [i for line in c.lines for i in line]
    return sum(w[i] for i in idx) / len(idx) if idx else 0.0


def _draw(space, words, *, patterns, scheme, sample, max_draws, deadline,
          rng, cap=None, max_viols=1, oversample: int = OVERSAMPLE):
    """Sample a space and keep the poems the table cannot vet.

    Stress is enforced while the table is built, so every draw already scans
    and none are thrown away. What the table cannot see is whether a line
    offers any evidence that it scans: a line of ten monosyllables matches any
    pattern. Nor can it see that two rhymed lines closed on the same word.
    Both are properties of the finished poem, so they filter the sample, which
    is small and costs nothing to walk again.

    Takes its constraints as arguments rather than reading them from the rung
    loop it is called in. A closure over the loop would read whatever the
    variable held when it ran, which is correct only for as long as nobody
    keeps one past the iteration that made it.
    """
    def cheap(c):
        """The gates a whole pool can afford."""
        if patterns:
            lines = [[words[i].text for i in line] for line in c.lines]
            if not all(scans(ln, pat)
                       for ln, pat in zip(lines, patterns, strict=False)):
                return False
        return not scheme or _distinct(c, words, scheme)

    def parses(c):
        """The real parser, over the lines the cheap check let past.

        It is the only thing here that can see a line of content monosyllables
        for what it is, and it is the dear one: milliseconds a line against
        microseconds for everything else, and the figure moves with the
        machine. So it runs on the shortlist and not on the pool, where ten
        times the draws through it would cost more than the rung is given.

        Keeping it off the pool is worth most where a rung yields nothing. One
        page's ballad rung took 21.9 seconds of a 90 second budget to come
        back empty, and comes back empty in 0.1 with the parser behind the
        gate that stops a spent space instead of in front of it.

        One violation is the measured line between a metre a reader would allow
        and one it would not. On 165 accepted pentameters from a single page, a
        quarter parse perfectly and two thirds come in at or under one, while
        the ten-content-monosyllable line scores five. Demanding nought rejects
        three draws in four and quadrupled the time to fill a sample.
        """
        if not patterns:
            return True
        for line in c.lines:
            v = violations([words[i].text for i in line])
            if v is None:
                break           # not installed, so the cheap check stands
            if v > max_viols:
                return False
        return True

    # Never ask for more than the space holds. One page's ballad rung is
    # fourteen poems wide, and drawing six hundred from it returns the same
    # fourteen over and over.
    want = min(sample * oversample, max(sample, space.count()))

    def unseen(batch, seen):
        """The poems of `batch` nobody has drawn yet.

        A thin rung hands the ranker the same poem many times over: on one
        page sixty-two candidates reached it that were one distinct poem, and
        it was asked which of them was best.

        Tracked over everything drawn rather than everything kept, because the
        two answer different questions. A batch that is all repeats means the
        sampler has run out of space to show. A batch that is all rejects
        means the gate is strict, which is what the draw budget is for.
        """
        # Added one at a time: a batch repeats itself as readily as two
        # batches do, and collecting first would let every copy through.
        new = []
        for c in batch:
            if c.lines not in seen:
                seen.add(c.lines)
                new.append(c)
        return new

    if not patterns and not scheme:
        # Every draw passes the gates, so there is nothing for a budget to
        # bound. Gating this too meant a spent budget skipped the easy rungs as
        # well, and the climb returned nothing from a page that would have
        # given a haiku at once.
        pool = unseen(space.sample(want, rng), set())
        pool.sort(key=lambda c: -_mean_weight(space, c))
        return pool[:sample]

    pool, seen, tries = [], set(), 0
    limit = min(cap, max_draws) if cap else max_draws
    while (len(pool) < want and tries < limit
           and time.monotonic() < deadline):
        batch = space.sample(min(sample * 2, limit - tries), rng)
        if not batch:
            break
        tries += len(batch)
        new = unseen(batch, seen)
        if not new:
            break               # the sampler is repeating itself
        pool += [c for c in new if cheap(c)]

    pool.sort(key=lambda c: -_mean_weight(space, c))
    kept = []
    for c in pool:
        if len(kept) >= sample or time.monotonic() >= deadline:
            break
        if parses(c):
            kept.append(c)
    return kept


def climb(words, *, max_runs=2, want=1, sample=60, max_draws=40000,
          rhyme_tries: int = 25, budget_s: float = 90.0,
          rng=None, rungs: tuple[str, ...] = RUNGS) -> Rung | None:
    """Return the first form in `rungs` this page admits, with candidates.

    `rungs` defaults to hardest first, which answers "what is the most this
    page can do". A caller wanting the gallery to hold more than its two
    commonest forms passes `order(published)` instead.

    The candidates are drawn uniformly from the whole space rather than taken
    from the front of an enumeration. A short form is only good when the choice
    behind it is wide, and one page measured here admits 182,040 ballads in its
    first 600 words alone; handing a ranker the first sixty of those gives it
    sixty poems from one corner of the page.

    `budget_s` bounds each rung in wall-clock, because this runs on a Sprite
    billed by the second. It is per rung rather than for the whole climb: one
    deadline for all of them meant a hard form could spend the entire budget
    and every easier one after it then entered already expired, drew nothing
    and was skipped. The climb returned nothing at all on a page where a haiku
    would have succeeded instantly, which is the opposite of dropping to an
    easier form.
    """
    # One weighting for the page, shared by every rung. The table multiplies
    # these down a path, so the sampler reaches for the page's own vocabulary
    # instead of its connective tissue.
    w = weigh.weights(words)
    classes = None
    for name in rungs:
        deadline = time.monotonic() + budget_s
        meter = METERS.get(name)
        scheme = SCHEMES.get(name)
        patterns = meter.split("/") if meter else None

        if scheme:
            # One table per candidate rhyme class, biggest first. A class with
            # more distinct words offers more ways to close a line, so it is
            # likelier to admit anything at all, and most classes admit none.
            # A class is only spent once its poems have been drawn and vetted,
            # because a table that counts in the thousands can still hold
            # nothing but a word rhymed against itself.
            if classes is None:
                classes = sorted(rhyme_classes(words).items(),
                                 key=lambda kv: -len(kv[1]))[:rhyme_tries]
            # Score every class before drawing from any of them. How many
            # distinct words a class holds says little about how many poems it
            # admits: on one 1,975-word page the class with the most words
            # admitted 34 couplets and the richest admitted 9,213. Taking the
            # first class that worked therefore settled for an arbitrary
            # corner of the form. Each table is dropped once counted, because
            # twenty-five of them resident at once is the memory this avoids,
            # and rebuilding the winner costs one build.
            # Scoring has to leave time to draw. One table costs about a
            # second per two thousand words, so on a page at the 15,000 cap
            # the twenty-five classes come to 235 seconds against a 90 second
            # rung. Stopping at the rung's own deadline spent all of it
            # here and left none for the draw, which made the rhymed forms
            # unreachable on a long page without anything saying so. Half is
            # the split: fewer classes looked at, every one of them usable.
            score_until = min(deadline, time.monotonic() + budget_s / 2)
            scored = []
            for part, _members in classes:
                trial = Space(words, FORMS[name], max_runs=max_runs,
                              meter=meter, scheme=scheme, parts={"A": part})
                count = trial.count()
                del trial
                if count >= want:
                    scored.append((count, part))
                if time.monotonic() >= score_until:
                    break
            scored.sort(reverse=True)

            space = drawn = None
            for _count, part in scored:
                trial = Space(words, FORMS[name], max_runs=max_runs,
                              meter=meter, scheme=scheme, parts={"A": part},
                              weights=w)
                # A class giving nothing usable in twenty batches is not worth
                # the time the next class needs.
                got = _draw(trial, words, patterns=patterns, scheme=scheme,
                           sample=sample, max_draws=max_draws,
                           deadline=deadline, rng=rng, cap=sample * 20)
                if len(got) >= want:
                    space, drawn = trial, got
                    break
                if time.monotonic() >= deadline:
                    break
            if space is None:
                continue
            pool = space.count()
        else:
            space = Space(words, FORMS[name], max_runs=max_runs,
                          meter=meter, weights=w)
            pool = space.count()
            if pool < want:
                continue
            drawn = _draw(space, words, patterns=patterns, scheme=scheme,
                    sample=sample, max_draws=max_draws,
                    deadline=deadline, rng=rng)

        drawn = drawn[:sample]
        if len(drawn) >= want:
            return Rung(name, meter is not None, pool, drawn)
    return None


def describe(rung: Rung) -> str:
    kind = "rhymed" if SCHEMES.get(rung.form) else (
        "metrical" if rung.metered else "syllabic")
    return (f"{rung.form} ({kind}), {rung.pool:,} erasures of this page "
            f"satisfy it")
