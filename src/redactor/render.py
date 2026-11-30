"""Erase everything that isn't the poem.

Two looks, one invariant: the whole text column is covered first and the
surviving words are composited back from the original. Covering only the words
OCR reported would leave everything it missed -- UI glyphs, emoji, illustration
text -- sitting on the finished page.

`black` lays an opaque bar, which destroys the erased pixels outright.
`whiteout` imitates correction fluid on paper, after Mary Ruefle's *A Little
White Shadow*: strokes dragged along the line of type in a tone mixed from the
page's own background, ragged at their edges, thin enough in places that the
covered type ghosts through. That ghosting is the look rather than a flaw in
it, so the fluid is deliberately not fully opaque. GHOST_FLOOR bounds how far
it thins.

Kept words are restored in contiguous runs rather than one at a time, because
word-sized windows leave slivers inside a phrase and break the reading order a
reader relies on.
"""

from __future__ import annotations

import colorsys
import itertools
import re
import subprocess
from pathlib import Path

STYLES = ("black", "whiteout")

GHOST_FLOOR = 0.90
"""Thinnest the fluid is allowed to get, as alpha.

Set by what stays unreadable rather than by taste. Fluid at 0.82 over white
leaves roughly a fifth of the original ink, which is light grey text and reads
fine; by 0.90, against the blurred ground below, what shows is a smudge with a
word's shape and none of its letters."""

MARGIN = 14
"""Paper included when sampling the background, so the sample is not starved
on a page whose text runs to the edge of its column."""

FLUID_PAD = 20
"""How far past the text the fluid is laid before its edge is torn.

The tear pulls the edge back by at most its own amplitude, so this bounds how
far it can retreat: as long as the pad exceeds the amplitude, no word the poem
does not keep can be uncovered by a stroke that happened to end short."""

TEAR = 16
"""Amplitude of the torn edge, in pixels. Must stay under FLUID_PAD."""

SAFETY = 4
"""Pixels held back from the gap between a kept run and its neighbour, to
absorb the difference between an OCR box and the ink it reports."""

GLYPH_FLOOR = 3
"""Pixels a kept run gets either side whatever its neighbours leave.

The same slack SAFETY allows for runs the other way: a box sitting inside its
own glyph clips that glyph when the chip stops at the box. Measured on a page
captured at twice scale, a run whose neighbour sat 12 pixels off got a single
pixel of pad and lost the stem of its first letter.

Bounded by half the gap, because a floor that only stopped at the neighbour's
box would override SAFETY wherever the gap is under `SAFETY + 2 * GLYPH_FLOOR`,
which is most of them: 524 of 536 word gaps on one page, and every gap at all
wherever the caller's pad is no larger than the floor."""

FRAME_PAD = 8
"""Paper kept above and below the lines the window shows.

Without it the crop lands on the glyphs of the first and last line, which
reads as a cut rather than as the edge of a page."""

PAGE_LINES = 20
"""Lines of type the finished image holds, when the page has that many.

A floor, not a target. Without one, a poem that survives in two lines renders
as two lines, and an erasure with no page around it is a strip rather than a
page somebody went at with a brush."""

CONTEXT_LINES = 3
"""Lines kept either side of each surviving line before the window grows."""

EMPTY_RUN = 6
"""Most consecutive shown lines allowed to hold nothing of the poem.

`PAGE_LINES` stops a render being a strip and says nothing about what fills
it, so a poem of one line grew ten empty lines either side and a page of
display type turned that into 2,736 pixels holding sixty of poem. Six is what
a ballad on a page of body type came to on its own, which read as a page
somebody had been at rather than a poem adrift in covering.

Interior gaps need no bound: `_merge` only joins runs within `CONTEXT_LINES`
of each other, so a gap inside a run cannot exceed twice that."""

BASELINE_TEXT = 12.0
"""Median word height, in pixels, of body type in a screenshot taken at one
device pixel per CSS pixel.

Every constant above is a pixel count tuned against that. Screenshot the same
page at twice the scale and they would all describe half as much of it, so the
brushwork would thin and the paper around a kept word would close up while the
type stayed the same size on screen. `text_unit` measures what the page
actually came out at, and the geometry scales by it."""


def text_unit(words, baseline: float = BASELINE_TEXT) -> float:
    """How big this page's type is against the size the constants assume."""
    placed = [w for w in words if w.placed]
    if not placed:
        return 1.0
    median = sorted(w.height for w in placed)[len(placed) // 2]
    return max(0.25, median / baseline)


def _row(line: str) -> str:
    """The line of type a word sits on, without the break the readers add.

    Both readers suffix the id with a count of the ink dropped before the
    word, so that a run cannot span a box the pool refused. One line of type
    therefore carries one id per hole in it, which is the right answer for
    `_runs` and the wrong one for anything counting lines: ten rows with a
    refusal inside each came to twenty ids, so the brush was asked for twice
    the passes the page has lines.
    """
    return line.rsplit(".", 1)[0]


def _runs(indices: list[int], words) -> list[list[int]]:
    """Group kept indices into spans that are adjacent in the source and share
    a line on the page."""
    out: list[list[int]] = []
    for i in indices:
        if out and i == out[-1][-1] + 1 and words[i].line == words[out[-1][-1]].line:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def column(words, margin: int = MARGIN, page_height: int = 0,
           page_width: int = 0) -> tuple[int, int, int, int]:
    """The region to cover: every line of type the page put down.

    Coverage is all or nothing. Narrowing it to the lines the poem survives on
    leaves the rest of the page readable, which is not an erasure. A one-line
    poem covered that way handed 255 of the page's 292 words back to OCR.
    What the finished image shows is a separate question, answered by `window`.

    `page_height` clamps the bottom to the capture and `page_width` the
    right. A box reaching past either crops to a 1x1 image, which
    ImageMagick reports as success, so a line of the poem could vanish from
    the render with nothing raised anywhere. Only the bottom was clamped
    once, which left a horizontally overflowing page, a wide table or a
    `pre` that does not wrap, with the same silent failure on the other
    axis.
    """
    placed = [w for w in words if w.placed]
    if not placed:
        raise ValueError("render needs positioned words; read the page first")
    bottom = max(w.top + w.height for w in placed) + margin
    if page_height:
        bottom = min(bottom, page_height)
    right = max(w.left + w.width for w in placed) + margin
    if page_width:
        right = min(right, page_width)
    return (max(0, min(w.left for w in placed) - margin),
            max(0, min(w.top for w in placed) - margin),
            right,
            bottom)


def _bands(words, indices: list[int] | None = None) -> list[list[int]]:
    """The lines of type, as [top, bottom] pairs in page order.

    Words on one line rarely agree on a top to the pixel, so rows within
    `slack` of each other are the same line.
    """
    chosen = [words[i] for i in indices] if indices is not None else list(words)
    rows = sorted({(w.top, w.top + w.height) for w in chosen if w.placed})
    if not rows:
        return []
    bands, slack = [list(rows[0])], 2
    for top, bottom in rows[1:]:
        if top <= bands[-1][1] + slack:
            bands[-1][1] = max(bands[-1][1], bottom)
        else:
            bands.append([top, bottom])
    return bands


def _merge(ranges: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for lo, hi in sorted(ranges):
        if out and lo <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def _far_gap(lines, empty_run: int, at: list[int] | None = None) -> int:
    """How much blank page counts as too far to reach across.

    `window` and its growth both step a band at a time, and a band step is not
    a distance: an article photo put 525 pixels between two consecutive bands,
    which cost one step, so three lines of context reached from the poem back
    over the image to the headline and the render came out half empty.

    Measured from the page's own body text rather than assumed, because a line
    step is a property of the type. The median gap between consecutive bands
    is roughly one line of leading, and `empty_run` of those is already what
    stops the growth in band terms.

    Taken over the neighbourhood the poem sits in when `at` names it, and
    over the page only as a fallback. A page-wide median assumes one leading
    throughout, and a dense block supplies the majority of bands as soon as
    there is one: 15 rows at a 3px gap against 12 at 20px put the median at
    3 and `far` at 18, below the body's own 20, so no step was allowed
    anywhere and `window` returned a single band where PAGE_LINES asked for
    twenty. A reference list, a code block or a nav column is enough, and
    reading the whole article rather than one section made that the normal
    case.
    """
    span = None
    if at:
        lo, hi = max(0, min(at) - empty_run), min(len(lines) - 1, max(at) + empty_run)
        span = lines[lo:hi + 1]
    gaps = sorted(b[0] - a[1] for a, b in itertools.pairwise(span or lines))
    if not gaps:
        gaps = sorted(b[0] - a[1] for a, b in itertools.pairwise(lines))
    if not gaps:
        return 0
    return max(1, gaps[len(gaps) // 2]) * empty_run


def _reach(lines, start: int, step: int, far: int) -> int:
    """`start + step`, stopping before any gap wider than `far`."""
    at = start
    for _ in range(abs(step)):
        nxt = at + (1 if step > 0 else -1)
        if not 0 <= nxt <= len(lines) - 1:
            break
        hi, lo = (at, nxt) if step < 0 else (nxt, at)
        if lines[hi][0] - lines[lo][1] > far:
            break
        at = nxt
    return at


def window(words, keep: list[int], page_lines: int = PAGE_LINES,
           context: int = CONTEXT_LINES,
           empty_run: int = EMPTY_RUN) -> list[list[int]]:
    """Which lines of the covered page the finished image shows.

    Returned as inclusive index ranges into `_bands(words)`.

    A poem sits in a few lines of a long document, which leaves two bad
    framings either side of this one. Show exactly the surviving lines and the
    image is a strip two glyphs tall with no page around it. Show everything
    between the first and the last and a ballad whose halves were 2,000 pixels
    apart gives mostly covering with nothing under it. So each surviving line
    gets `context` lines either side, the runs grow together until the image
    holds `page_lines` of type, and whatever gaps survive that are closed by
    stacking the runs.

    `page_lines` is what the growth reaches for and `empty_run` is what stops
    it, so a poem too thin to fill a page gets a smaller one rather than a
    page of covering. A run reaching the cap at both ends stops short of the
    floor, which is the case the loop has to be able to leave.
    """
    lines = _bands(words)
    if not lines:
        return []
    at = sorted({n for i in keep if words[i].placed
                 for n, (top, bottom) in enumerate(lines)
                 if top <= words[i].top <= bottom})
    if not at:
        return []

    last = len(lines) - 1
    far = _far_gap(lines, empty_run, at)
    ranges = _merge([[_reach(lines, n, -context, far),
                      _reach(lines, n, context, far)] for n in at])
    budget = min(page_lines, len(lines))
    while sum(hi - lo + 1 for lo, hi in ranges) < budget:
        widened = False
        for i, r in enumerate(ranges):
            held = [n for n in at if r[0] <= n <= r[1]]
            if not held:
                continue
            # An end facing another run gets half the allowance, because the
            # two meet in the stacked image and the reader sees one stretch.
            # An end facing the edge of the image is margin, and keeps it all.
            low = empty_run // 2 if i else empty_run
            high = empty_run // 2 if i < len(ranges) - 1 else empty_run
            if (r[0] > 0 and held[0] - r[0] < low
                    and lines[r[0]][0] - lines[r[0] - 1][1] <= far):
                r[0] -= 1
                widened = True
            if (r[1] < last and r[1] - held[-1] < high
                    and lines[r[1] + 1][0] - lines[r[1]][1] <= far):
                r[1] += 1
                widened = True
        # Either the page ran out or every end sits `empty_run` past the last
        # line holding anything. Both mean the budget is out of reach, and
        # without this the loop would spin on ranges it may no longer widen.
        if not widened:
            break
        ranges = _merge(ranges)
    return ranges


def _spans(lines, ranges, pad: int, limit: int) -> list[tuple[int, int]]:
    """Top and height of each run of lines the finished image shows.

    One routine, because `covered` has to cover exactly what `_frame` goes on
    to crop. Computing it twice is how a band that gets covered and a band
    that gets shown drift apart, and the gap between them is page nobody
    erased.
    """
    out = []
    for lo, hi in ranges:
        top = max(0, lines[lo][0] - pad)
        bottom = min(limit, lines[hi][1] + pad)
        if bottom > top:
            out.append((top, bottom - top))
    return out


def covered(lines, ranges, limit: int, unit: float) -> tuple[int, int]:
    """Top and bottom of the only strip of page worth covering.

    `_frame` throws away everything outside the window, so brushing the rest
    is work that never reaches the image. Measured on the Hacker News
    guidelines, covering this band rather than the whole column took the
    whiteout from 51.4 seconds to 21.7.

    The band runs past the window's own crop by the fluid's pad and its tear,
    so the torn edge of the stroke falls outside the visible image instead of
    across the top of it.

    Whenever `_frame` finds nothing to crop it hands back the whole page, so
    the whole page is what this covers in that case. Both read the same
    `_spans`, which is what keeps them in step.
    """
    spans = _spans(lines, ranges, round(FRAME_PAD * unit), limit)
    if not spans:
        return 0, limit
    reach = round((FLUID_PAD + TEAR) * unit)
    return (max(0, spans[0][0] - reach),
            min(limit, spans[-1][0] + spans[-1][1] + reach))


def _page_size(png: Path, magick: str, fmt: str) -> int:
    # Judged by what it printed. A size that will not parse is reported as
    # zero either way, so the exit code adds nothing.
    out = subprocess.run([magick, "identify", "-format", fmt, str(png)],
                         capture_output=True, text=True, errors="replace",
                         check=False)
    try:
        return int((out.stdout or "").strip().splitlines()[0])
    except (AttributeError, ValueError, IndexError):
        return 0


def page_height(png: Path, magick: str = "magick") -> int:
    return _page_size(png, magick, "%h")


def page_width(png: Path, magick: str = "magick") -> int:
    """The capture's own width, for the same reason `page_height` exists.

    A box reaching past the right edge crops to 1x1 and ImageMagick calls
    that a success, so the word vanishes from the render with nothing
    raised. Only the bottom was clamped until a horizontally overflowing
    page showed the other half of it.
    """
    return _page_size(png, magick, "%w")


_HIST = re.compile(r"^\s*(\d+):\s*\((\d+),(\d+),(\d+)")


def page_background(png: Path, box, magick: str = "magick") -> tuple[int, int, int]:
    """The paper color, taken as the most common pixel in the text column.

    Type covers a small share of a column's area even on a dense page, so the
    mode is the background. A mean would be dragged toward grey by the very
    text about to be erased.
    """
    x0, y0, x1, y1 = box
    out = subprocess.run(
        [magick, str(png), "-crop", f"{x1 - x0}x{y1 - y0}+{x0}+{y0}", "+repage",
         "-depth", "8", "-format", "%c", "histogram:info:-"],
        capture_output=True, text=True, check=True).stdout
    best, top = (255, 255, 255), -1
    for line in out.splitlines():
        m = _HIST.match(line)
        if m and int(m.group(1)) > top:
            top = int(m.group(1))
            best = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
    return best


def fluid_color(bg, desaturate: float = 0.25, lighten: float = 0.12) -> str:
    """Mix correction fluid for a given paper.

    Measured off Ruefle's page: paper is a saturated warm tan (237,212,188),
    the fluid over it near-neutral and lighter (244,240,242). So the fluid is
    the background with most of its color removed and its lightness raised,
    which keeps the two in one family on any page rather than dropping a
    foreign white onto it.

    The fluid is never darker than the paper, which is why the lightness
    clamps instead of falling back. Correction fluid sits on top of a page and
    catches more light than the page does, so a darker cover reverses what the
    eye reads: the covered column turns into a wash, the untouched paper
    around each kept word turns into the brightest thing on the page, and the
    erasure looks applied to the words that survived rather than to the ones
    that went.

    Paper already at white therefore gets fluid at white, and the stroke reads
    by its edges and its texture rather than by its color. A page can look
    blank where its words were taken out. It cannot look painted over the
    words that stayed.
    """
    h, lum, s = colorsys.rgb_to_hls(*(c / 255 for c in bg))
    s *= desaturate
    lum = min(1.0, lum + lighten)
    r, g, b = colorsys.hls_to_rgb(h, lum, s)
    return "#{:02x}{:02x}{:02x}".format(*tuple(round(c * 255) for c in (r, g, b)))


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True)


def _seed(seed: int | None, bump: int = 0) -> list[str]:
    return [] if seed is None else ["-seed", str(seed + bump)]


def _ragged(size: tuple[int, int], jitter: int, dest: Path, magick: str,
            seed: int | None, bump: int = 0, sigma: float | None = None) -> Path:
    """A white field with a brushed edge, for use as an alpha mask.

    The boundary is pushed around by a displacement map of blurred noise,
    which wanders at the scale of the blur. Scattering the edge pixels instead
    -- `-spread` -- only frays it by a pixel or two, which disappears at any
    size worth looking at.

    The blur has to be scaled to the shape. Noise blurred wider than the shape
    is short is near enough constant across it, and a constant displacement
    map slides the whole rectangle sideways instead of disturbing its edge.

    The masks must carry no alpha of their own. A grayscale image with an
    alpha channel composites as transparency rather than as a mask, and
    CopyOpacity then silently reproduces the untouched rectangle.
    """
    w, h = size
    pad = jitter + 2
    sigma = max(1.5, sigma if sigma is not None else min(w, h) / 7)
    _run([magick, "-size", f"{w + 2 * pad}x{h + 2 * pad}", "xc:black",
          "-fill", "white",
          "-draw", f"rectangle {pad},{pad} {pad + w - 1},{pad + h - 1}",
          "(", "-size", f"{w + 2 * pad}x{h + 2 * pad}", *_seed(seed, bump),
          "xc:gray(50%)", "+noise", "Random",
          "-channel", "R", "-separate", "+channel", "-blur", f"0x{sigma:.1f}",
          "-auto-level", ")",
          "-compose", "Displace", "-define", f"compose:args={jitter}x{jitter}",
          "-composite", "-alpha", "off", "-colorspace", "Gray",
          "-blur", "0x0.6", "-threshold", "50%",
          "-crop", f"{w}x{h}+{pad}+{pad}", "+repage", str(dest)])
    return dest


def _brush(size: tuple[int, int], passes: int, dest: Path, magick: str,
           seed: int | None, unit: float = 1.0) -> Path:
    """Streaks along the line of type, full contrast, for the caller to level.

    Three scales of noise, because a brush leaves all three: whole passes that
    differ in how much fluid they carried, long thin places within a pass
    where it ran out, and a fine grain across everything. Motion blur orients
    the latter two. The gamma weights the field toward white, so thin places
    stay occasional instead of becoming the texture of the page.

    Returned at full contrast because the same field drives two things at very
    different amplitudes -- the fluid's opacity and its tone -- and levelling
    it here would flatten one of them.
    """
    w, h = size
    long_, fine = dest.with_name("_long.png"), dest.with_name("_fine.png")
    band = dest.with_name("_band.png")
    # One random value per pass, stretched to full width with no interpolation
    # so the passes stay flat and their boundaries stay hard, then displaced so
    # those boundaries wander the way the edge of a stroke does.
    _run([magick, "-size", f"1x{max(passes, 2)}", *_seed(seed, 331),
          "xc:gray(50%)", "+noise", "Random",
          "-channel", "R", "-separate", "+channel", "-auto-level",
          "-filter", "point", "-resize", f"{w}x{h}!",
          "(", "-size", f"{w}x{h}", *_seed(seed, 449), "xc:gray(50%)",
          "+noise", "Random", "-channel", "R", "-separate", "+channel",
          "-blur", f"0x{max(2.0, h / max(passes, 2) / 3):.1f}", "-auto-level", ")",
          "-compose", "Displace",
          "-define", f"compose:args=0x{max(2, h // max(passes, 2) // 2)}",
          "-composite", "-alpha", "off", "-colorspace", "Gray",
          "+level", "62%,100%", str(band)])
    _run([magick, "-size", f"{w}x{h}", *_seed(seed, 977), "xc:gray(50%)",
          "+noise", "Random", "-channel", "R", "-separate", "+channel",
          "-motion-blur", f"0x{60 * unit:.0f}+0", "-auto-level",
          "-gamma", "2.2", str(long_)])
    _run([magick, "-size", f"{w}x{h}", *_seed(seed, 613), "xc:gray(50%)",
          "+noise", "Random", "-channel", "R", "-separate", "+channel",
          "-motion-blur", f"0x{max(3.0, 9 * unit):.0f}+0", "-auto-level",
          "-gamma", "3.0", str(fine)])
    _run([magick, str(long_), str(fine), "-compose", "Multiply", "-composite",
          str(band), "-compose", "Multiply", "-composite",
          "-alpha", "off", "-colorspace", "Gray", "-auto-level", str(dest)])
    for tmp in (long_, fine, band):
        tmp.unlink(missing_ok=True)
    return dest


def _halo(span: list[int], words, pad: int, safety: int = SAFETY,
          floor: int = GLYPH_FLOOR) -> tuple[int, int, int, int]:
    """The box restored for one kept run: the run, plus paper around it.

    The halo is what makes a run look brushed around rather than cut out, but
    it is bounded by the gap it has to stop in. Pad a run too far toward its
    neighbour and the neighbour shows -- a letter or two of a word the poem
    never kept, which reads as a mistake in the erasure rather than as a mark
    on it. So each side is clamped independently against the nearest word in
    `words` that could be exposed on that side.

    In `words`, and that is a precondition rather than a detail. The clamp
    measures boxes, so ink with no box here is ink it cannot see: a word the
    pool refused used to reach the render only as a gap, and the pad took the
    gap's full width and uncovered it. The caller passes the refused boxes
    along with the kept ones (`dom.Read.obstacles`) for exactly this reason,
    and their line ids carry a prefix no page line produces so that no run
    can start on one.

    One case is left. Two boxes that overlap before any padding have no gap
    to share, so the clamp cannot separate them and `_spare_the_type` is what
    keeps the type itself intact.

    `safety` comes off the gap before it is halved, because the boxes being
    measured are OCR's and OCR's boxes are not the ink. A box that sits a few
    pixels inside its own glyphs makes an apparently safe half-gap reach them
    anyway, which is how a stray first letter gets left standing beside a kept
    run.
    """
    left = min(words[j].left for j in span)
    right = max(words[j].left + words[j].width for j in span)
    top = min(words[j].top for j in span)
    bottom = max(words[j].top + words[j].height for j in span)

    # Excluded by position, not by value: Word is a frozen dataclass, so a
    # word repeated on the page equals the one in the run and `index` would
    # find the wrong occurrence.
    held = set(span)
    placed = [w for i, w in enumerate(words) if w.placed and i not in held]
    # Each side is clamped against whatever overlaps the run on the other
    # axis. Matching `line` instead was the same question asked of the DOM
    # rather than of the page: an inline element inside a paragraph takes its
    # own line id at the same baseline, so a word sitting immediately beside a
    # run shared neither its id nor its horizontal span, fell out of both
    # clamps, and kept its full pad. On a link-heavy page that exposed a
    # neighbour beside 237 of 800 measured runs.
    beside = [w for w in placed if w.top < bottom and w.top + w.height > top]
    before = [w.left + w.width for w in beside if w.left + w.width <= left]
    after = [w.left for w in beside if w.left >= right]
    over = [w for w in placed if w.left < right and w.left + w.width > left]
    above = [w.top + w.height for w in over if w.top + w.height <= top]
    below = [w.top for w in over if w.top >= bottom]

    def share(gap):
        return max(0, min(pad, max(min(floor, gap // 2), (gap - safety) // 2)))

    lp = pad if not before else share(left - max(before))
    rp = pad if not after else share(min(after) - right)
    tp = pad if not above else share(top - max(above))
    bp = pad if not below else share(min(below) - bottom)
    return left - lp, top - tp, right + rp, bottom + bp


def _spare_the_type(mask: Path, span: list[int], words, left: int, top: int,
                    magick: str) -> Path:
    """Force the mask opaque over the words themselves.

    The torn edge is what makes a restored run read as brushwork rather than
    as a rectangle, and it erodes inward from the edges of the chip. `_halo`
    gives that tear somewhere to happen by padding the run, but it clamps the
    pad against the neighbour it must not expose, and on a justified line
    there is nothing to give: one statute put a kept word flush against the
    next with a pad of zero while the tear reached seven pixels in, which ate
    the final `l` of `shall` and published a poem ending in `shal`.

    So the tear is allowed the margin and nothing else. Where a run has room
    its edge still wanders; where it has none the type survives whole.
    """
    l0 = min(words[j].left for j in span) - left
    t0 = min(words[j].top for j in span) - top
    l1 = max(words[j].left + words[j].width for j in span) - left
    t1 = max(words[j].top + words[j].height for j in span) - top
    _run([magick, str(mask), "-fill", "white", "-stroke", "white",
          "-draw", f"rectangle {l0},{t0} {l1},{t1}", str(mask)])
    return mask


def _black(png: Path, words, keep, dest: Path, box, pad: int, magick: str,
           band: tuple[int, int] | None = None) -> Path:
    unit = text_unit(words)
    safety, floor = round(SAFETY * unit), round(GLYPH_FLOOR * unit)
    x0, y0, x1, y1 = box
    if band:
        y0, y1 = max(y0, band[0]), min(y1, band[1])
    work = dest.parent
    base = work / "_base.png"
    _run([magick, str(png), "-fill", "black",
          "-draw", f"rectangle {x0},{y0} {x1},{y1}", str(base)])

    cmd = [magick, str(base)]
    for n, span in enumerate(_runs(sorted(keep), words)):
        left, top, right, bottom = _halo(span, words, pad, safety, floor)
        chip = work / f"_chip{n}.png"
        _run([magick, str(png), "-crop",
              f"{right - left}x{bottom - top}+{left}+{top}", "+repage", str(chip)])
        cmd += [str(chip), "-geometry", f"+{left}+{top}", "-composite"]
    cmd.append(str(dest))
    _run(cmd)
    _cleanup(work)
    base.unlink(missing_ok=True)
    return dest


def _whiteout(png: Path, words, keep, dest: Path, box, pad: int, magick: str,
              seed: int | None, color: str | None,
              limit: int = 0, band: tuple[int, int] | None = None,
              across: int = 0) -> Path:
    # Two boxes, because they answer different questions. The paper is sampled
    # from the wider one, so a page whose text runs to the edge of its column
    # still offers enough background to find a mode in. The fluid is laid over
    # the tighter one, so that what is left unpainted around it reads as the
    # edge of the brushwork rather than as a crop.
    work = dest.parent
    fluid = color or fluid_color(page_background(png, box, magick))
    unit = text_unit(words)
    x0, y0, x1, y1 = column(words, round(FLUID_PAD * unit), page_height=limit,
                            page_width=across)
    if band:
        y0, y1 = max(y0, band[0]), min(y1, band[1])
    w, h = x1 - x0, y1 - y0

    # One pass per line of type: the fluid was dragged along the lines, so
    # that is the scale its passes vary at, and the scale its edges wander at.
    # Counted over the lines being covered, so a band holding a tenth of the
    # page gets a tenth of the passes rather than the whole page's worth.
    placed = [w_ for w_ in words if w_.placed]
    under = [w_ for w_ in placed if y0 <= w_.top <= y1] or placed
    passes = max(2, len({_row(w_.line) for w_ in under}))
    line_h = max(6.0, sorted(w_.height for w_ in placed)[len(placed) // 2] * 1.4)
    streaks = _brush((w, h), passes, work / "_brush.png", magick, seed, unit)

    alpha = work / "_alpha.png"
    _run([magick, str(streaks), "+level", f"{GHOST_FLOOR * 100:.0f}%,100%",
          str(_ragged((w, h), round(TEAR * unit), work / "_edge.png", magick,
                      seed, sigma=line_h)),
          "-compose", "Multiply", "-composite",
          "-alpha", "off", "-colorspace", "Gray", str(alpha)])

    # Vary the fluid's own tone as well as its opacity. Opacity alone cannot
    # show a brush mark on a page whose background is already near the fluid's
    # color: there is nothing underneath for a thin place to reveal. The
    # overlay is centred on mid grey, so it lightens and darkens the fluid by
    # a few values either way and leaves its color alone.
    layer = work / "_fluid.png"
    _run([magick, "-size", f"{w}x{h}", f"xc:{fluid}",
          "(", str(streaks), "+level", "32%,68%", ")",
          "-compose", "Overlay", "-composite",
          str(alpha), "-alpha", "off", "-compose", "CopyOpacity", "-composite",
          str(layer)])

    # Blur the column before covering it. Fluid scatters what is under it, so
    # where the stroke runs thin the ghost should have a word's shape and not
    # its letters. Without this the thin places read as legible grey text.
    ghost = work / "_ghost.png"
    _run([magick, str(png), "-crop", f"{w}x{h}+{x0}+{y0}", "+repage",
          "-blur", f"0x{3 * unit:.1f}", str(ghost)])

    base = work / "_base.png"
    _run([magick, str(png),
          str(ghost), "-geometry", f"+{x0}+{y0}", "-composite",
          str(layer), "-geometry", f"+{x0}+{y0}", "-composite", str(base)])

    cmd = [magick, str(base)]
    for n, span in enumerate(_runs(sorted(keep), words)):
        left, top, right, bottom = _halo(span, words, pad,
                                         round(SAFETY * unit),
                                         round(GLYPH_FLOOR * unit))
        cw, ch = right - left, bottom - top
        chip = work / f"_chip{n}.png"
        mask = _ragged((cw, ch), round(5 * unit),
                       work / f"_cmask{n}.png", magick, seed, n + 1)
        _run([magick, str(png), "-crop", f"{cw}x{ch}+{left}+{top}", "+repage",
              str(_spare_the_type(mask, span, words, left, top, magick)),
              "-alpha", "off", "-compose", "CopyOpacity", "-composite", str(chip)])
        cmd += [str(chip), "-geometry", f"+{left}+{top}", "-composite"]
    cmd.append(str(dest))
    _run(cmd)
    _cleanup(work)
    return dest


def _cleanup(work: Path) -> None:
    for pattern in ("_chip*.png", "_cmask*.png"):
        for f in work.glob(pattern):
            f.unlink()
    for name in ("_alpha.png", "_brush.png", "_band.png", "_edge.png",
                 "_fluid.png", "_ghost.png", "_base.png"):
        (work / name).unlink(missing_ok=True)


def erase(png: Path, words, keep: list[int], dest: Path,
          pad: int = 3, magick: str = "magick", style: str = "whiteout",
          seed: int | None = None, color: str | None = None) -> Path:
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; expected one of {STYLES}")
    unit = text_unit(words)
    limit = page_height(png, magick)
    across = page_width(png, magick)
    box = column(words, round(MARGIN * unit), page_height=limit,
                 page_width=across)
    ranges = window(words, keep)
    band = covered(_bands(words), ranges, limit, unit)
    if style == "whiteout":
        out = _whiteout(png, words, keep, dest, box,
                        round(max(pad, 7) * unit), magick, seed, color, limit,
                        band, across)
    else:
        out = _black(png, words, keep, dest, box, round(pad * unit), magick,
                     band)
    return _frame(out, words, keep, box, magick, ranges)


def _frame(rendered: Path, words, keep, box, magick: str,
           ranges: list[list[int]] | None = None) -> Path:
    """Crop the covered page down to the window, stacking it where it breaks.

    Done after the fact rather than inside each style, because both render one
    box and neither would otherwise need to know about the other's geometry.
    """
    lines = _bands(words)
    if ranges is None:
        ranges = window(words, keep)

    x0, _, x1, _ = box
    width, total = x1 - x0, page_height(rendered, magick)
    spans = _spans(lines, ranges, round(FRAME_PAD * text_unit(words)), total)
    if not spans:
        return rendered

    # Both styles composite onto the page rather than onto a crop of it, so
    # the render is already in page coordinates and a band needs no shift.
    work, strips = rendered.parent, []
    for n, (top, high) in enumerate(spans):
        strip = work / f"_band{n}.png"
        _run([magick, str(rendered), "-crop",
              f"{width}x{high}+{max(0, x0)}+{top}", "+repage", str(strip)])
        strips.append(str(strip))
    _run([magick, *strips, *(["-append"] if len(strips) > 1 else []),
          str(rendered)])
    for f in work.glob("_band*.png"):
        f.unlink(missing_ok=True)
    return rendered
