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

import math
import time
from dataclasses import dataclass

from . import weigh
from .candidates import Space
from .prosody import FORMS, METERS, SCHEMES, normalize, rhyme_classes, scans, violations


def _formality(name: str) -> int:
    """How much the form constrains, as `describe` already names it.

    A rhymed form fixes syllables, stress and the last word of a line. A
    metrical one fixes syllables and stress. A syllabic one fixes the count
    alone. Each step is a harder thing for a page to satisfy and inherits more
    of the source's grammar when it does.
    """
    if name in SCHEMES:
        return 3
    if name in METERS:
        return 2
    return 1


def _preference(name: str) -> tuple[int, int, int]:
    """What to try first: more than one line, then formality times length.

    Ordering by difficulty alone put the two shortest forms in the set at
    rungs four and five, because a form can be hard to satisfy per syllable
    and still be one line. `tetrameter` is eight syllables over one line and
    sat above `tanka` at thirty-one over five, so a page that could not manage
    a rhymed quatrain fell straight into a one-line poem and the longer forms
    below were never tried. One BBC article of 193 words admitted 22 tankas,
    991 cinquains and 1,884 fibs, and returned an eight-syllable tetrameter.

    A single line comes last whatever it scores. Formality times length alone
    still ranked `pentameter`, ten syllables over one line, above `haiku` at
    seventeen over three, because the metre multiplier outweighed the extra
    syllables. An erasure is a page made to say something across a span of
    itself, and one line is the shortest span there is, so it is the last
    resort rather than a middle option.

    Among the rest the product keeps the rhymed forms first, where difficulty
    alone had them, and lifts `tanka` from rung eight to rung four.
    """
    syllables = sum(FORMS[name])
    return (1 if len(FORMS[name]) > 1 else 0,
            _formality(name) * syllables, syllables)


# Most formal and longest first, with the one-line forms last, derived rather
# than hand-sorted so the reason stays beside the order. Currently: quatrain,
# couplet, ballad, tanka, cinquain, fib, haiku, lune, pentameter, tetrameter.
RUNGS: tuple[str, ...] = tuple(
    sorted(FORMS, key=lambda n: (tuple(-x for x in _preference(n)), n)))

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
"""Candidates drawn for each one kept in the shortlist `_draw` returns.

The shortlist was a prefix of a single uniform draw, so the ranker chose the
best of sixty accidents. Drawing ten times as many and keeping the best
weighted of them costs only the cheap gates. The expensive one walks the sorted
pool and stops once the shortlist is full, so it sees roughly a shortlist's
worth wherever most draws survive."""

DRY_BATCHES = 3
"""Batches of nothing but repeats that end a draw.

One is not enough once the draw is weighted, because a weighted sampler shows
its favourites first and repeats them while plenty is still unseen.
"""

DEADLINE_GRACE = 10
"""Further candidates vetted after a rung's clock runs out, while none has been
kept.

The parser rejects a real share of what reaches it, so stopping dead on the
deadline returns nothing whenever the best-weighted candidate is one of the
rejects. Ten candidates, not ten parses: each one costs a parse per line of its
form, so a ballad spends forty. A parse is milliseconds against microseconds
for everything else around it, and forty of them land in the low seconds
against a rung budget measured in tens. The ratio is the claim, since the
milliseconds are the measuring machine's.
"""


def _mean_weight(space, c) -> float:
    """What the sampler thought of this poem, per word it keeps.

    The geometric mean, which is the table's own product normalised by the
    number of words a poem keeps. Among poems keeping the same number of words
    it reproduces the table's order exactly, and an arithmetic mean does not.
    Over the 1,521 lune erasures of the 43-word Moby fixture at max_runs=2,
    comparing only within one kept-word count, the geometric mean disagrees
    with the product on 0 of 230,700 pairs and the arithmetic mean on 3,022.
    An arithmetic mean is also blind to a single very bad word, which is the
    case the weighting exists to catch.

    Those counts need their convention stated or they cannot be rechecked. A
    pair is compared only where the products differ and neither candidate score
    ties, both judged at a relative tolerance of 1e-9. Counting a tie as a
    disagreement instead left the figure riding on which side of equality a
    float landed, and the across-count percentage below then measured 7.09 on
    CPython 3.13 and 6.98 on 3.11.
    `test_the_pair_counts_in_this_docstring_reproduce` computes all of it.

    Across different kept-word counts the geometric mean departs from the table
    deliberately, on 6.43% of 1,062,499 compared pairs. A product over weights
    in (0, 1] shrinks with every word kept, so the table prefers shorter poems
    and the division takes that back out. Forms never meet here, since `climb`
    returns at the first rung that yields and every candidate in a pool shares
    one form.
    """
    w = space.weights
    if not w:
        # A space reaching the shortlist without weights is a wiring failure,
        # and returning zero for every candidate made both sorts no-ops on an
        # arbitrary order while the rung still paid the full tenfold draw.
        # Dropping `weights=` from either construction in `climb` passed the
        # whole suite while this answered 0.0.
        raise ValueError("this space carries no weights, so nothing can rank it")
    idx = [i for line in c.lines for i in line]
    if not idx:
        return 0.0
    return math.exp(sum(math.log(w[i]) for i in idx) / len(idx))


def _draw(space, words, *, patterns, scheme, sample, max_draws, deadline,
          rng, cap=None, max_viols=1, oversample: int = OVERSAMPLE):
    """Sample a space and keep the poems the table cannot vet.

    The table enforces the stress pattern as it builds, so no draw is
    wrong about stress. `scans` asks more than the pattern and does throw
    draws away, which is the opposite of what this said for a while. It
    wants evidence that the line scans at all, since ten monosyllables
    match anything, and it refuses a line holding a word CMU cannot
    pronounce. The second is most of the loss. A rhymed form feels it
    worst, because it has the fewest candidates to lose.

    What the table also cannot see is that two rhymed lines closed on the
    same word. Like the evidence gate, that is a property of the finished
    poem, so it filters the sample, which is small and costs nothing to
    walk again.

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
        machine. So it walks the sorted pool and stops once the shortlist is
        full, which at the acceptance rate below is roughly a shortlist's worth
        and on a rung the parser rejects outright is the whole pool.

        Running it behind the draw rather than inside it is worth most where a
        rung yields nothing. One page's ballad rung took 21.9s of its 90s
        budget to come back empty, and comes back empty in 0.1s with the parser
        behind the gate that stops a spent space instead of in front of it.
        Same machine for both, so the ratio is the claim and not the seconds.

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

    # Cap the oversample at the size of the space, since drawing six hundred
    # from a rung that holds fourteen poems returns the same fourteen over and
    # over. Never below `sample`, though: the shortlist is handed on whole, and
    # a thin rung should still offer everything it has.
    want = min(sample * oversample, max(sample, space.count()))

    def unseen(batch, seen):
        """The poems of `batch` nobody has drawn yet.

        A thin rung hands the ranker the same poem many times over: on one
        page sixty-two candidates reached it that were one distinct poem, and
        it was asked which of them was best.

        Tracked over everything drawn rather than everything kept, because the
        two answer different questions. A batch of nothing but repeats means
        the sampler is covering ground it has already shown. A batch that is
        all rejects means the gate is strict, which is what the draw budget is
        for.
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
        # Every draw passes the gates, so nothing here can reject and the only
        # work is the draw itself. Gating this on the budget too meant a spent
        # budget skipped the easy rungs as well, and the climb returned nothing
        # from a page that would have given a haiku at once. It is one call, so
        # it is bounded by `want` even though it no longer reads the deadline.
        pool = unseen(space.sample(want, rng), set())
        pool.sort(key=lambda c: -_mean_weight(space, c))
        return pool[:sample]

    pool, seen, tries, dry = [], set(), 0, 0
    limit = min(cap, max_draws) if cap else max_draws
    while (len(pool) < want and tries < limit
           and time.monotonic() < deadline):
        batch = space.sample(min(sample * 2, limit - tries), rng)
        if not batch:
            break
        tries += len(batch)
        new = unseen(batch, seen)
        # One empty batch is not an empty space. Under a uniform draw it was
        # close enough, but a weighted draw returns its favourites first, so
        # early batches repeat while plenty is still unseen. On the 1,521-poem
        # lune space of the Moby fixture, batches of 120 at seeds 1 to 3, one
        # empty batch ends the draw at 385 to 469 distinct poems and three ends
        # it at 606 to 675, against 1,485 to 1,505 for a uniform draw that
        # stops the same way. Several in a row is the signal, and the count
        # resets on any progress.
        dry = dry + 1 if not new else 0
        if dry >= DRY_BATCHES:
            break
        pool += [c for c in new if cheap(c)]

    pool.sort(key=lambda c: -_mean_weight(space, c))
    kept, grace = [], DEADLINE_GRACE
    for c in pool:
        if len(kept) >= sample:
            break
        if parses(c):
            kept.append(c)
        # Checked after the append, not before it. Checking first discarded a
        # pool that had cleared every cheap gate the moment the draw loop ran
        # the clock out, because that loop exits *when* the deadline passes.
        # `test_a_spent_deadline_returns_what_was_vetted` is the case: it comes
        # back empty with the check in front and non-empty with it behind.
        #
        # Checking after is not enough on its own. The parser rejects a real
        # share of what reaches it, so if the best-weighted candidate is one of
        # those the break still fires on an empty `kept`. The grace buys a
        # bounded number of further attempts, and only while nothing has been
        # kept, so a spent rung gives up a few parses later instead of
        # immediately.
        if time.monotonic() >= deadline:
            if kept or grace <= 0:
                break
            grace -= 1
    # Whatever was vetted, and nothing that was not. Handing back the unvetted
    # pool would fill the gap with poems the parser never saw, which trades an
    # empty rung for a quiet drop in what gets published.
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
                              weights=w, ask=sample)
                # A class giving nothing usable in twenty batches is not worth
                # the time the next class needs.
                got = _draw(trial, words, patterns=patterns, scheme=scheme,
                           sample=sample, max_draws=max_draws,
                           deadline=deadline, rng=rng,
                           cap=sample * 20 * OVERSAMPLE)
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
                          meter=meter, weights=w, ask=sample)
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
    """One line naming the form and how much of the page it admits.

    A rhymed rung's pool is the count for the one rhyme the climb settled
    on, because that is the space it drew from. Summing the classes it
    tried would be a larger and different number, so the sentence says
    which rhyme rather than implying the figure covers the form.
    """
    rhymed = SCHEMES.get(rung.form)
    kind = "rhymed" if rhymed else ("metrical" if rung.metered else "syllabic")
    scope = "satisfy it on that rhyme" if rhymed else "satisfy it"
    return (f"{rung.form} ({kind}), {rung.pool:,} erasures of this page "
            f"{scope}")
