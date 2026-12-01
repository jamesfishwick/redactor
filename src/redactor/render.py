"""Erase everything that isn't the poem.

`black` lays an opaque bar over the erased words, which destroys those pixels
outright.

`whiteout` imitates correction fluid on paper, after Mary Ruefle's *A Little
White Shadow*: a stroke along the line over the words the poem does not keep,
in a tone mixed from the page's own background, ragged at its edges, thin
enough in places that the covered type ghosts through. That ghosting is the look rather than a flaw in it, so the
fluid is deliberately not fully opaque. GHOST_FLOOR bounds how far it thins.

Marking the words rather than the column is the whole look, and it was not
always done that way. The column used to be covered in one pass with the
survivors composited back, which is cheaper and wrong: a single rectangle of
fluid has no word shapes in it, so the page reads as a blank panel rather
than as a page somebody went over. It also painted whatever shared the
column, so figures and rules and interface came out white. Ruefle's page is
dry paper carrying discrete marks, and what makes them read as marks is the
paper between two covered lines and around every word the poem keeps.

What that costs is anything the reader did not report a box for. Covering the
column caught those by accident. The DOM reader gives a box for every word it
can see, so on that path the loss is small, and OCR's misses now stay on the
page instead of disappearing under a wash.
"""

from __future__ import annotations

import colorsys
import itertools
import os
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from redactor import overlay

STYLES = ("black", "whiteout")

ENGINES = ("magick", "browser")

GHOST_FLOOR = 0.96
"""Thinnest the fluid is allowed to get, as alpha.

Set by what stays unreadable rather than by taste. Once the fluid stopped
covering the column and started covering words this had to rise, because a
wash over a whole block hid its text by sheer area and a stroke the width of
one word hides nothing it does not cover. The value itself was chosen by
looking at a rendered page.

What is measured is its effect. On a fixture of 12px type, the darkest pixel
inside an erased word's box runs 254 at this floor, 252 at 0.90, 249 at 0.80,
243 at 0.60 and 225 at fully transparent. `TestTheFluidStaysNearlyOpaque`
holds the bar at 250, which admits 0.90 and refuses 0.80.

The blurred ground under the fluid does most of the hiding, which is why
every value down to zero passed the erased-word checks before that test
existed. Those checks constrain the pair, not this number."""

MARGIN = 14
"""Paper included when sampling the background, so the sample is not starved
on a page whose text runs to the edge of its column."""

FLUID_PAD = 20
"""Part of how far the covered band reaches past the window, in pixels.

Summed with TEAR and scaled by the text size in `covered`, which is the only
thing either constant now drives. The displacement that frays a stroke runs
after the mask is drawn and can pull an end inwards, so the band has to
start before the window does or a frayed end lands on the visible edge."""

TEAR = 16
"""The rest of that reach. Together the two must exceed the amplitude.

The amplitude is `drift` in `_strokes`, taken from the text size rather than
from either of these. Nothing tears an edge by this number."""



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


def _runs(indices: list[int], words) -> list[list[int]]:
    """Group indices into spans adjacent in the source and on one line, with
    no gap between them wide enough to be something other than a space.

    The gap test is what keeps a stroke off a plate set into the column.
    Adjacency in the source says nothing about adjacency on the page: the
    words either side of a picture are consecutive and share a line, so
    without it they are one run and the single box drawn for that run
    spans the picture. Measured, a dark red plate came out of the render
    at 0.87 grey against 0.55 on the page.

    A space at this type size runs a few pixels and a stroke's own
    overshoot is about seven, so the bar sits well above both. A justified
    line stretches its spaces and still falls under it.
    """
    out: list[list[int]] = []
    for i in indices:
        joins = False
        if out:
            prev = words[out[-1][-1]]
            joins = (i == out[-1][-1] + 1
                     and words[i].line == prev.line
                     and words[i].left - (prev.left + prev.width)
                     <= max(6, round(prev.height * 1.5)))
        if joins:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def column(words, margin: int = MARGIN,
           page_height: int = 0) -> tuple[int, int, int, int]:
    """The region to cover: every line of type the page put down.

    Coverage is all or nothing. Narrowing it to the lines the poem survives on
    leaves the rest of the page readable, which is not an erasure. A one-line
    poem covered that way handed 255 of the page's 292 words back to OCR.
    What the finished image shows is a separate question, answered by `window`.

    `page_height` clamps the bottom to the capture. A box reaching past it
    crops to a 1x1 image, which ImageMagick reports as success, so a line of
    the poem could vanish from the render with nothing raised anywhere.
    """
    placed = [w for w in words if w.placed]
    if not placed:
        raise ValueError("render needs positioned words; read the page first")
    bottom = max(w.top + w.height for w in placed) + margin
    if page_height:
        bottom = min(bottom, page_height)
    return (min(w.left for w in placed) - margin,
            max(0, min(w.top for w in placed) - margin),
            max(w.left + w.width for w in placed) + margin,
            bottom)


def _bands(words, indices: list[int] | None = None) -> list[list[int]]:
    """The lines of type, as [top, bottom] pairs in page order.

    Taken from the line box the layout engine reported, where the reader
    could supply one. Two lines then stay two lines however tight the
    leading, because the boxes abut instead of overlapping.

    Rows that do overlap are one visual line: an inline span set at a
    different size reports its own fragment, and merging on overlap keeps
    those together without tolerating a gap.

    Clustering word tops is the fallback, and it is what this replaced.
    Rows within `slack` merged, and a DOM word's height is its line box,
    so an ordinary 19px box on a 20px pitch left a 1px gap and every line
    on the page became one band. `window` and `_frame` read this directly,
    so the window then showed the whole document and the brushwork ran
    over all of it.
    """
    chosen = [words[i] for i in indices] if indices is not None else list(words)
    placed = [w for w in chosen if w.placed]
    if not placed:
        return []
    if all(w.line_height > 0 for w in placed):
        rows = sorted({(w.line_top, w.line_top + w.line_height)
                       for w in placed})
        bands = [list(rows[0])]
        for top, bottom in rows[1:]:
            if top < bands[-1][1]:
                bands[-1][1] = max(bands[-1][1], bottom)
            else:
                bands.append([top, bottom])
        return bands
    rows = sorted({(w.top, w.top + w.height) for w in placed})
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
    ranges = _merge([[max(0, n - context), min(last, n + context)] for n in at])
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
            if r[0] > 0 and held[0] - r[0] < low:
                r[0] -= 1
                widened = True
            if r[1] < last and r[1] - held[-1] < high:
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
    is work that never reaches the image. The saving is real and it is
    large: measured on one band of 24 lines, with only the blank page below
    it growing, a whiteout costs 3.8 seconds on a 600px page and 4.1 on a
    6000px one. Sized to the capture instead of to the band those were 4.9
    and 49.7, and `dom.py` caps a capture at 30,000px.

    The band alone does not buy that. It says which words get a stroke, and
    `_strokes` then sizes every raster to the strokes it drew.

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


def page_height(png: Path, magick: str = "magick") -> int:
    """The capture's height. Raises when the file will not identify.

    Zero was the old answer and it is not inert: `covered` reads it as a
    page with no rows, drops every band, and the caller then writes the
    original page out as the finished erasure.
    """
    return page_size(png, magick)[1]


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


def shadow_color(bg, keep: float = 0.54, hue: float = 0.3) -> str:
    """The paper in its own shadow, under the lip of a dried stroke.

    Correction fluid sits on top of a page and its edge throws a shadow.
    On a white page that shadow is the only thing separating a mark from
    the paper, because `fluid_color` has nowhere lighter to go: measured on
    a 17px fixture, paper runs 242 to 250 and the fluid over it runs 242 to
    255, so the stroke's whole range sits inside the paper's.

    Taken from the paper and not from the fluid. The shadow falls on paper,
    and fluid clamps to white on any light page, which is the case this
    exists for.

    Lightness is scaled rather than subtracted, so a dark page keeps a
    shadow instead of clamping to black. Saturation is mostly dropped,
    because a near-white paper carries high saturation in HLS and only
    reads neutral by being light. Darkened at its own saturation,
    (250, 248, 242) comes out #b99d49, which is gold.
    """
    h, lum, s = colorsys.rgb_to_hls(*(c / 255 for c in bg))
    r, g, b = colorsys.hls_to_rgb(h, lum * keep, s * hue)
    return "#{:02x}{:02x}{:02x}".format(*tuple(round(c * 255) for c in (r, g, b)))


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


def _black(png: Path, words, keep, dest: Path, magick: str,
           band: tuple[int, int] | None = None) -> Path:
    """An opaque bar over each run of erased words.

    Same geometry as the fluid and for the same reasons. Filling the column
    and restoring the survivors painted over every figure and rule that
    shared it, and left a lighter patch around each kept phrase where the
    chip came back. A bar is ruled rather than brushed, so it takes the mask
    without the fraying.
    """
    work = dest.parent
    w, h = page_size(png, magick)
    drawn = _strokes(words, keep, (w, h), text_unit(words),
                     work / "_strokes.png", magick, None, band, ragged=False)
    if drawn is None:
        shutil.copyfile(png, dest)
        return dest
    mask, (bx, by, bw, bh) = drawn

    bar = work / "_bar.png"
    _run([magick, "-size", f"{bw}x{bh}", "xc:black", str(mask),
          "-alpha", "off", "-compose", "CopyOpacity", "-composite", str(bar)])
    _run([magick, str(png), str(bar), "-geometry", f"+{bx}+{by}",
          "-compose", "Over", "-composite", str(dest)])
    _cleanup(work)
    bar.unlink(missing_ok=True)
    return dest


def page_size(png: Path, magick: str = "magick") -> tuple[int, int]:
    """Width and height. Raises when the file will not identify.

    It used to answer (0, 0), which reads downstream as a page with
    nothing on it: `_strokes` found no words inside a zero-high band,
    returned no mask, and the caller copied the original page out as the
    finished erasure. Measured byte-identical to the input, in both
    styles, exit status zero, nothing logged. A tool that could not read
    the page has to say so.
    """
    out = subprocess.run([magick, "identify", "-format", "%w %h", str(png)],
                         capture_output=True, text=True, errors="replace",
                         check=False)
    try:
        w, h = (out.stdout or "").strip().splitlines()[0].split()
        size = int(w), int(h)
    except (AttributeError, ValueError, IndexError) as broken:
        raise RuntimeError(
            f"could not measure {png}: {(out.stderr or '').strip()!r}"
        ) from broken
    if size[0] <= 0 or size[1] <= 0:
        raise RuntimeError(f"{png} identifies as {size[0]}x{size[1]}")
    return size


def _pitch(words) -> int:
    """How far apart the lines sit, in pixels.

    Taken from `_bands`-style grouping and not from the raw tops: words on
    one line rarely agree on a top to the pixel, so a page where one word
    per line sits a pixel low gives a median raw gap of 1, and every stroke
    is then sized for a page with no leading at all.

    Gaps shorter than half a word are two words of one line disagreeing
    about their top, not two lines.

    A function rather than a local, because both engines size their brush
    from it and a copy in each is a copy that drifts.
    """
    placed_now = [x for x in words if x.placed]
    tops = sorted({x.top for x in placed_now})
    tall = (sorted(x.height for x in placed_now)[len(placed_now) // 2]
            if placed_now else 0)
    # Gaps shorter than half a word are two words of one line disagreeing
    # about their top, not two lines. Counting them collapses the median to
    # 1 on any page where one word per line sits a pixel low, and every
    # stroke is then sized for a page with no leading at all. `_bands` is
    # no help here: its own slack merges the whole page into one band once
    # a jittered bottom reaches the next line's top.
    gaps = [b - a for a, b in itertools.pairwise(tops) if b - a > tall // 2]
    return sorted(gaps)[len(gaps) // 2] if gaps else 0


CHROME = (
    "chromium", "chromium-browser", "google-chrome", "google-chrome-stable",
    "chrome",
)
"""Basenames to try on PATH, before the places an installer puts it."""

CHROME_APPS = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
    "/opt/google/chrome/chrome",
)

CHROME_FLAGS = (
    "--headless",
    "--disable-gpu",
    "--hide-scrollbars",
    # Reproducibility is pinned to a build and a raster path, so the things
    # that would change the raster under us are nailed down here. A render
    # at another device scale is a different image at the same seed.
    "--force-color-profile=srgb",
    "--force-device-scale-factor=1",
    # The suite's socket guard cannot see a child process's sockets, so the
    # isolation here is this flag and a file:// url rather than the guard.
    "--disable-background-networking",
    "--no-first-run",
    "--no-default-browser-check",
)


def find_chrome(env=None) -> str:
    """A Chrome or Chromium binary, or raise saying where it looked.

    Preferred over Playwright for this one job. Rendering a local file wants
    no automation API, and a raw binary keeps the renderer working on a
    machine that has a browser but not the Python extra, which is every
    machine that installed this without the browser reader.

    `REDACTOR_CHROME` wins, so a caller can pin a build. Reproducibility is
    per-build here, and a machine with two of them should be able to say
    which one the seed refers to.
    """
    env = os.environ if env is None else env
    pinned = env.get("REDACTOR_CHROME")
    if pinned:
        spot = Path(pinned)
        if not spot.exists():
            raise RuntimeError(
                f"REDACTOR_CHROME points at {pinned!r}, which is not there")
        if not spot.is_file():
            # A drag-and-drop or a shell completion gives you the bundle
            # directory, which exists and is not runnable. `subprocess`
            # then raises PermissionError, which reads as a permissions
            # problem rather than as the wrong path.
            raise RuntimeError(
                f"REDACTOR_CHROME points at {pinned!r}, which is a "
                f"directory. On macOS the binary is inside the bundle, "
                f"under Contents/MacOS.")
        if not os.access(spot, os.X_OK):
            raise RuntimeError(
                f"REDACTOR_CHROME points at {pinned!r}, which is not "
                f"executable")
        return pinned
    for name in CHROME:
        found = shutil.which(name)
        if found:
            return found
    for path in CHROME_APPS:
        if Path(path).exists():
            return path
    raise RuntimeError(
        "no Chrome or Chromium found. Looked on PATH for "
        f"{', '.join(CHROME)} and at {len(CHROME_APPS)} install paths. "
        "Set REDACTOR_CHROME to the binary, or render with "
        "engine='magick'.")


def _drift(unit: float) -> int:
    """How far the displacement can pull a stroke's end, in pixels.

    Shared because two things are sized from it and they have to agree: the
    pad inside each stroke box, so a frayed end still covers its own last
    letter, and the margin around the raster, so the displacement has room
    to pull into. Measured once as a duplicated expression, which is how
    they would drift apart.
    """
    return overlay.drift(unit)


def _stroke_boxes(words, keep: list[int], size: tuple[int, int],
                  unit: float, seed: int | None,
                  band: tuple[int, int] | None = None,
                  ragged: bool = True) -> list[tuple[int, int, int, int]]:
    """Where each stroke goes, in page coordinates, drawing nothing.

    Split out of `_strokes` so a renderer that rasterises elsewhere can ask
    for the same geometry. The two engines have to agree about where a mark
    sits or the seed stops naming one page, and the only way to hold them to
    that is to compute it once.
    """
    w, h = size
    kept = set(keep)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"cannot draw strokes on a {w}x{h} page")
    erased = [i for i, word in enumerate(words)
              if i not in kept and word.placed
              and (band is None or band[0] <= word.top <= band[1])]
    runs = _runs(erased, words)
    if not runs:
        return []

    # How far apart the lines sit, so a stroke can be told how much room it
    # has above and below. Taken from `_bands`, which groups rows within its
    # own slack, and not from the raw tops: words on one line rarely agree
    # on a top to the pixel, so a page where one word per line sits a pixel
    # low gives a median raw gap of 1 and every stroke is then sized for a
    # page with no leading at all.
    pitch = _pitch(words)

    # Needed inside the loop, because the pad has to clear it.
    drift = _drift(unit)
    rng = random.Random(seed)
    boxes: list[tuple[int, int, int, int]] = []
    for span in runs:
        on = [words[i] for i in span]
        high = max(x.height for x in on)
        # Wider than the type and overshooting its ends, the way a brush
        # stroke does. Never into the next line, though: the paper between
        # two lines is the whole reason they read as two strokes.
        # Sized from the pitch, not from the box. A box means different
        # things to the two readers: the DOM reports the inline line box
        # from `getBoundingClientRect`, about 1.15em, so it already holds
        # most of the leading, while OCR reports the glyphs. Overshooting a
        # line box by a share of its own height leaves nothing between two
        # lines. Measured with that rule: at a leading of three pixels or
        # less, ten covered lines drew as one stroke, which is the slab
        # this file exists to stop. Anything set tighter than a line height
        # of about 1.45 is in that range, so most headings, navs, lists and
        # table rows were welding.
        #
        # Taking the gap first and fitting the stroke into what is left
        # holds while a run's own type is no taller than the page's median
        # line. Floored at `high` because it is not always: one heading
        # among body text is a run of 40px boxes on a pitch of 20, and
        # fitting that stroke to the pitch left 17 of the heading's 40 rows
        # at full ink, in a band above the mark and another below it. The
        # same arithmetic fires whenever the median is wrong about a run,
        # which two offset columns are enough to cause.
        #
        # The floor cannot weld two lines, because a stroke never exceeds
        # the box it was measured from. Boxes that already overlap had no
        # leading between them to keep.
        want = round(high * 0.12)
        if pitch > 0:
            gap = max(2, round(pitch * 0.18))
            tall = min(high + 2 * want, max(high, pitch - gap))
        else:
            tall = high + 2 * want
        # A placed word is one with a width, so a height of zero reaches
        # here and gives y1 = y0 - 1. ImageMagick accepts that reversed
        # rectangle, paints nothing, and exits clean.
        tall = max(1, tall)
        reach = max(2, round(high * 0.35))
        # Jitter runs along the stroke and not across it. Varying the top and
        # bottom edges by even a pixel each closes a tight leading now and
        # then, and one welded pair of lines reads as the slab.
        # A bar is ruled and a brush stroke is not, so only one of the two
        # gets ends that differ from each other.
        # Floored at the drift, because Displace runs after this and can
        # pull an end inwards by that much. A pad of zero then left the
        # first letter of an erased word standing clear of the fluid.
        floor = drift if ragged else 0
        back = floor + rng.randint(0, reach) if ragged else reach // 2
        ahead = floor + rng.randint(0, reach) if ragged else reach // 2
        x0 = min(x.left for x in on) - back
        x1 = max(x.left + x.width for x in on) + ahead
        middle = (min(x.top for x in on)
                  + max(x.top + x.height for x in on)) / 2
        y0 = round(middle - tall / 2)
        y1 = y0 + tall - 1
        boxes.append((x0, y0, x1, y1))

    return boxes


def _strokes(words, keep: list[int], size: tuple[int, int], unit: float,
             dest: Path, magick: str, seed: int | None,
             band: tuple[int, int] | None = None,
             ragged: bool = True
             ) -> tuple[Path, tuple[int, int, int, int]] | None:
    """One stroke per run of erased words, as an alpha mask.

    Grouped by run rather than by word, which is bookkeeping and not a
    look: the pad is about a third of the type's height on each side and a
    word space is smaller than that, so per-word marks merge into the same
    stroke anyway. Measured, the two are indistinguishable at real
    spacing, and a test asserting otherwise passed against both. What the
    grouping buys is fewer rectangles to draw.

    Where the mark stops is visible, and that is at a kept word. Over the
    whole column the page reads as a panel, which is what this replaced.

    Nothing outside a word's own box is painted. That is what keeps a figure,
    a rule or a line of interface on the page: the fluid has no reason to be
    anywhere a word was not, and in the book it goes around the pasted plates
    rather than over them.
    """
    boxes = _stroke_boxes(words, keep, size, unit, seed, band, ragged)
    if not boxes:
        return None
    w, h = size

    # Everything after this is sized to the strokes rather than to the
    # capture. The brush field and the ghost blur are the expensive passes,
    # and at full page they cost about ten seconds a megapixel: measured on
    # one band of 24 lines, 4.9s on a 600px page and 49.7s on a 6000px one,
    # for identical output. A capture can be 30,000px tall.
    pad = _drift(unit) + 2
    bx0 = max(0, min(r[0] for r in boxes) - pad)
    by0 = max(0, min(r[1] for r in boxes) - pad)
    bx1 = min(w - 1, max(r[2] for r in boxes) + pad)
    by1 = min(h - 1, max(r[3] for r in boxes) + pad)
    bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
    if bw <= 0 or bh <= 0:
        return None
    marks = [f"rectangle {x0 - bx0},{y0 - by0} {x1 - bx0},{y1 - by0}"
             for x0, y0, x1, y1 in boxes]

    # Drawn in batches. A page can carry thousands of words, and one -draw
    # argument holding all of them runs past the command-line limit.
    flat = dest.with_name("_flat.png")
    _run([magick, "-size", f"{bw}x{bh}", "xc:black", str(flat)])
    for at in range(0, len(marks), 400):
        _run([magick, str(flat), "-fill", "white",
              "-draw", " ".join(marks[at:at + 400]), str(flat)])

    if not ragged:
        flat.replace(dest)
        _spare(dest, words, keep, magick, (bx0, by0))
        return dest, (bx0, by0, bw, bh)

    # The ends and edges wander. Blurred at the scale of a line rather than
    # of the page, so a stroke frays without reaching its neighbour.
    noise = dest.with_name("_strokenoise.png")
    _run([magick, "-size", f"{bw}x{bh}", *_seed(seed, 977), "xc:gray(50%)",
          "+noise", "Random", "-channel", "R", "-separate", "+channel",
          "-blur", f"0x{max(1.0, unit * 1.1):.1f}", "-auto-level", str(noise)])
    # Ends wander by a few pixels. In the book the stroke stops where the
    # brush lifted, which is never a straight edge.
    # Sideways far more than up and down, for the same reason: the ends of a
    # stroke are free to wander and its long edges are not.
    _run([magick, str(flat), str(noise), "-compose", "Displace",
          "-define", f"compose:args={_drift(unit)}x1",
          "-composite", "-alpha", "off", "-colorspace", "Gray", str(dest)])
    _spare(dest, words, keep, magick, (bx0, by0))
    for leftover in (flat, noise):
        leftover.unlink(missing_ok=True)
    return dest, (bx0, by0, bw, bh)


def _spare(mask: Path, words, keep: list[int], magick: str,
           origin: tuple[int, int] = (0, 0)) -> None:
    """Cut every kept word back out of the mask, after the displacement.

    Clamping the overshoot against the neighbour is the obvious fix, and it
    is the one that keeps losing: the stroke is drawn and then displaced by
    up to `drift` more, so any margin has to stay ahead of a jitter applied
    afterwards. Measured without this, at a one-pixel word gap, a kept word
    came back as `orush` with the stem of its `b` taken by the stroke on
    the word before it, and 36 of 42 kept words lost ink.

    Removing the boxes from the finished mask makes that impossible rather
    than unlikely. The fluid has no alpha over a kept word, whatever the
    brush did on its way past.
    """
    ox, oy = origin
    marks = [f"rectangle {w.left - ox},{w.top - oy} "
             f"{w.left + w.width - 1 - ox},{w.top + w.height - 1 - oy}"
             for w in (words[i] for i in keep if 0 <= i < len(words)) if w.placed]
    for at in range(0, len(marks), 400):
        _run([magick, str(mask), "-fill", "black",
              "-draw", " ".join(marks[at:at + 400]), str(mask)])


def _whiteout(png: Path, words, keep, dest: Path, box, magick: str,
              seed: int | None, color: str | None,
              band: tuple[int, int] | None = None) -> Path:
    work = dest.parent
    fluid = color or fluid_color(page_background(png, box, magick))
    unit = text_unit(words)
    w, h = page_size(png, magick)

    drawn = _strokes(words, keep, (w, h), unit, work / "_strokes.png",
                     magick, seed, band)
    if drawn is None:
        # Nothing to cover. Copying rather than rendering keeps a page whose
        # poem is the whole page from going through the brushwork for no
        # marks at all.
        shutil.copyfile(png, dest)
        return dest

    # Streaks along the line of type, counted over the lines the raster
    # holds rather than the whole page's. The raster is the strokes' own
    # bounding box, so dividing a long document's line count into it gives
    # a pass under a pixel tall: measured, a 419x538 band of strokes drew
    # 22.4px passes at 24 page lines and 0.54px at 1000, and `_brush`'s own
    # floors then flatten the layer to grain. The grain would otherwise
    # depend on how long the source page was.
    mask, (bx, by, bw, bh) = drawn
    under = [x for x in words if x.placed and by <= x.top <= by + bh - 1]
    passes = max(2, len({x.line for x in under}))
    streaks = _brush((bw, bh), passes, work / "_brush.png", magick, seed, unit)

    # Thin places live inside the strokes, so the streak field is multiplied
    # into the mask rather than laid over the whole page. Outside a stroke
    # the mask is already black and stays there.
    alpha = work / "_alpha.png"
    _run([magick, str(streaks), "+level", f"{GHOST_FLOOR * 100:.0f}%,100%",
          str(mask), "-compose", "Multiply", "-composite",
          "-alpha", "off", "-colorspace", "Gray", str(alpha)])

    # Vary the fluid's own tone as well as its opacity. Opacity alone cannot
    # show a brush mark on a page whose background is already near the
    # fluid's color: there is nothing underneath for a thin place to reveal.
    # The overlay is centred on mid grey, so it lightens and darkens the
    # fluid by a few values either way and leaves its color alone.
    layer = work / "_fluid.png"
    _run([magick, "-size", f"{bw}x{bh}", f"xc:{fluid}",
          "(", str(streaks), "+level", "18%,82%", ")",
          "-compose", "Overlay", "-composite",
          str(alpha), "-alpha", "off", "-compose", "CopyOpacity", "-composite",
          str(layer)])

    # Blur what sits under a stroke, and only there. Fluid scatters what is
    # beneath it, so where the stroke runs thin the ghost should carry a
    # word's shape and not its letters. Masked to the strokes so that kept
    # words, and everything that is not type, stay exactly as they were.
    ghost = work / "_ghost.png"
    _run([magick, str(png), "-crop", f"{bw}x{bh}+{bx}+{by}", "+repage",
          "-blur", f"0x{3.5 * unit:.1f}",
          str(mask), "-alpha", "off", "-compose", "CopyOpacity", "-composite",
          str(ghost)])

    _run([magick, str(png),
          str(ghost), "-geometry", f"+{bx}+{by}", "-compose", "Over",
          "-composite",
          str(layer), "-geometry", f"+{bx}+{by}", "-compose", "Over",
          "-composite", str(dest)])
    _cleanup(work)
    return dest


def _cleanup(work: Path) -> None:
    for name in ("_alpha.png", "_bar.png", "_brush.png", "_band.png",
                 "_fine.png", "_fluid.png", "_ghost.png", "_long.png",
                 "_strokes.png", "_flat.png", "_strokenoise.png"):
        (work / name).unlink(missing_ok=True)


def _browser(png: Path, words, keep, dest: Path, box, magick: str,
             seed: int | None, color: str | None, band, style: str,
             ranges, limit: int, chrome: str | None = None,
             timeout: int = 60) -> Path:
    """Draw the erasure by opening a generated document in a browser.

    One subprocess where the ImageMagick engine runs thirteen, and no crop
    pass afterwards: `overlay.document` stacks the framed spans itself, so
    what the browser screenshots is already the finished image.

    Reproducibility changes shape here, and weakens. `feTurbulence` has a
    normative PRNG in the Filter Effects spec, but the rasterisation is
    Skia's. The ImageMagick engine promises the same page within one
    ImageMagick build; this one promises it within one Chromium build, with
    the flags in `CHROME_FLAGS` pinned, on one raster path. That is more
    things varying, and the README says so.

    Still shells `magick` twice, for the page size and for the background
    sample the fluid is mixed from. Those are the last two pixel reads in
    the renderer and moving them off it is its own step.
    """
    unit = text_unit(words)
    w, h = page_size(png, magick)
    runs = _stroke_boxes(words, keep, (w, h), unit, seed, band,
                         ragged=(style == "whiteout"))
    if not runs:
        # `_whiteout` copies the page through here, and this engine's own
        # check below calls that a bug the project has shipped. An empty
        # box list has several causes, and "the poem is the whole page" is
        # only one of them: a reader that placed the kept words and missed
        # the rest reaches this too, and publishing the untouched capture
        # is the worst of the answers.
        raise RuntimeError(
            f"no stroke boxes for {len(words)} words with {len(keep)} kept, "
            f"so there is nothing to draw")

    kept = [(x.left, x.top, x.left + x.width - 1, x.top + x.height - 1)
            for i, x in enumerate(words) if i in set(keep) and x.placed]
    spans = _spans(_bands(words), ranges, round(FRAME_PAD * unit), limit)
    if not spans:
        spans = [(0, h)]
    x0, _, x1, _ = box
    left = max(0, x0)
    shown = max(1, min(w - left, x1 - x0))

    # Sampled whatever the fluid is, because the shadow falls on paper and
    # `--fluid` only says what the stroke is mixed from. Skipping the
    # sample left `shadow_color` reading pure white, which on a dark page
    # is a halo lighter than both the paper and the fluid, the inversion
    # `fluid_color` spends a paragraph refusing.
    paper = page_background(png, box, magick)
    doc = overlay.document(
        png.name, runs, kept, style=style, fluid=color or fluid_color(paper),
        shadow=shadow_color(paper), seed=seed, unit=unit,
        pitch=_pitch(words), spans=spans, size=(w, h), tear=TEAR,
        floor=GHOST_FLOOR, column=(left, shown))

    tall = sum(high for _, high in spans)
    # The destination goes first. `dest.exists()` afterwards asks whether a
    # file is there, never whether this run wrote it, and both callers
    # write to one fixed path, so the previous run's image is always
    # sitting at it. Chrome exits 0 on a missing `file://` url, so the
    # likeliest failure republished yesterday's picture.
    dest.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix="redactor-chrome-",
                                     ignore_cleanup_errors=True) as work:
        # Inside the scratch directory, not beside the png. A fixed name in
        # a shared output directory is two concurrent runs overwriting each
        # other's geometry, and the png is reached by an absolute url now
        # rather than by sitting next to the document.
        page = Path(work) / "overlay.html"
        page.write_text(doc.replace(f'xlink:href="{png.name}"',
                                    f'xlink:href="{png.resolve().as_uri()}"'),
                        encoding="utf-8")
        try:
            out = subprocess.run(
                [chrome or find_chrome(), *CHROME_FLAGS,
                 f"--user-data-dir={work}/profile",
                 f"--window-size={shown},{tall}",
                 f"--virtual-time-budget={min(timeout, 30) * 1000}",
                 f"--screenshot={dest}", page.as_uri()],
                capture_output=True, text=True, errors="replace",
                timeout=timeout, check=False)
        except BaseException:
            # A timeout leaves a part-written png exactly where the
            # publisher looks, and the next run's existence check blesses
            # it. Nothing half-drawn survives this function.
            dest.unlink(missing_ok=True)
            raise
    # Raising rather than copying the page through. A renderer that cannot
    # draw has to say so: `page_size` answering (0, 0) and `_whiteout`
    # falling back to `copyfile` are both bugs this project has already
    # shipped, and both looked like a clean exit.
    if out.returncode != 0:
        raise RuntimeError(
            f"the browser exited {out.returncode}: "
            f"{(out.stderr or '').strip()[:400]!r}")
    if not dest.exists() or dest.stat().st_size == 0:
        raise RuntimeError(
            f"the browser drew nothing to {dest}: "
            f"{(out.stderr or '').strip()[:400]!r}")
    drawn = page_size(dest, magick)
    if drawn != (shown, tall):
        # An unknown flag is ignored silently, so a renamed
        # `--force-device-scale-factor` is indistinguishable from one that
        # was honoured until the size is read back.
        raise RuntimeError(
            f"the browser drew {drawn[0]}x{drawn[1]} where {shown}x{tall} "
            f"was asked for")
    return dest


def erase(png: Path, words, keep: list[int], dest: Path,
          magick: str = "magick", style: str = "whiteout",
          seed: int | None = None, color: str | None = None,
          engine: str = "magick", chrome: str | None = None,
          timeout: int = 60) -> Path:
    if style not in STYLES:
        raise ValueError(f"unknown style {style!r}; expected one of {STYLES}")
    if engine not in ENGINES:
        raise ValueError(
            f"unknown engine {engine!r}; expected one of {ENGINES}")
    unit = text_unit(words)
    limit = page_height(png, magick)
    box = column(words, round(MARGIN * unit), page_height=limit)
    ranges = window(words, keep)
    band = covered(_bands(words), ranges, limit, unit)
    if engine == "browser":
        # No `_frame` after it. The document stacks the spans itself, so a
        # crop pass here would take the window out of the window.
        return _browser(png, words, keep, dest, box, magick, seed, color,
                        band, style, ranges, limit, chrome, timeout)
    if style == "whiteout":
        out = _whiteout(png, words, keep, dest, box, magick, seed, color,
                        band)
    else:
        out = _black(png, words, keep, dest, magick, band)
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
