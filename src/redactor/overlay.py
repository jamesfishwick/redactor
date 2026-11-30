"""The erasure as a document a browser can draw, in place of thirteen
ImageMagick passes.

Nothing here runs a browser. `document` returns a string, so every claim
about the marks can be checked by reading it, which makes this the one part
of the renderer a machine without ImageMagick can still test.

The geometry arrives already decided. `keep` is chosen after the reader has
closed its browser, so no renderer can ask a layout engine where a run of
erased words sits. It has to be told, and `render` is what tells it.

User space is page coordinates. Each framed span gets its own `<svg>` whose
`viewBox` starts at that span's top, so a mark keeps the coordinates it was
measured at and the noise stays anchored to the page instead of to the crop.
Without that anchoring one seed would mean a different texture at every
framing.

Why one `<svg>` per span: Blink clamps filter regions, and a capture can be
30,000px tall. A filter over 33 megapixels gets downsampled or dropped, and
it fails by the texture quietly vanishing. Splitting the page only helps if
each filter region is also per-span, and a per-span region needs a per-span
filter, which is why every id carries a span suffix. Repeating one id in
several `<svg>` elements of one HTML document is a document-wide collision,
and `url(#fluid)` would then resolve to whichever came first.
"""

from __future__ import annotations

from html import escape

# The spec default is linearRGB. Inheriting it implicitly is how two renders
# that read identically diverge, so it is stated on every filter.
LINEAR = 'color-interpolation-filters="sRGB"'

# Offsets so the fields in one filter are independent of each other. Any
# distinct set would do; these are fixed so a seed names one texture.
PASS, WARP, LONG, FINE, EDGE = 331, 449, 613, 977, 1151

EDGE_ALPHA = 0.18
"""How dark the stroke's own edge shadow goes.

Chosen by eye against four strengths rendered on one page. At 0.28 the
marks read as paper collage rather than as fluid, and the covered type
stops ghosting through. This is the value where a stroke still looks
like a thin film."""


def drift(unit: float) -> int:
    """How far the displacement can pull a stroke's end, in pixels.

    Here rather than in `render`, because this module is the one with no
    imports to give back and both engines need the number. Three things
    are sized from it and they have to agree: the pad inside each stroke
    box so a frayed end still covers its own last letter, the margin
    around the magick raster so the displacement has room to pull into,
    and the `feDisplacementMap` scale below. A copy in each is how they
    come apart, and there were three copies before this.
    """
    return max(3, round(unit * 3.0))


def _turbulence(kind: str, freq: str, octaves: int, seed: int,
                out: str) -> str:
    return (f'<feTurbulence type="{kind}" numOctaves="{octaves}" '
            f'seed="{seed}" baseFrequency="{freq}" result="{out}"/>')


def _grey(src: str, out: str) -> str:
    """One scalar field, replicated across RGB, at opaque alpha.

    `feTurbulence` writes three independent noise fields, one per channel.
    Anything downstream that reads a single channel therefore reads a
    different field depending on which channel it picks, so every field is
    reduced to luminance before it is used or multiplied.

    Alpha goes opaque in the same matrix. Measured on Chrome 158, that is
    housekeeping and not a correctness fix: a noisy alpha on either input of
    an `arithmetic` k1 multiply leaves the unpremultiplied result unchanged,
    because the product unpremultiplies back to c1*c2.
    """
    return (f'<feColorMatrix in="{src}" result="{out}" type="matrix" '
            f'values="0.33 0.33 0.33 0 0  0.33 0.33 0.33 0 0  '
            f'0.33 0.33 0.33 0 0  0 0 0 0 1"/>')


def _opaque(src: str, out: str) -> str:
    """Colour through unchanged, alpha forced to 1.

    For a field read as a displacement map. Chrome 158 reads the map's
    channels unpremultiplied, so a noisy alpha there changes nothing: a flood
    at alpha 1.0 and the same flood at 0.4 displace a rect to the identical
    pixel. This is kept because the spec does not promise that, and one
    primitive is a cheap way to stop depending on it.
    """
    return (f'<feColorMatrix in="{src}" result="{out}" type="matrix" '
            f'values="1 0 0 0 0  0 1 0 0 0  0 0 1 0 0  0 0 0 0 1"/>')


def _gamma(src: str, pull: float, out: str) -> str:
    """`-gamma g`, which is an exponent of 1/g. The reciprocal is the trap."""
    rows = "".join(f'<feFunc{c} type="gamma" amplitude="1" '
                   f'exponent="{1 / pull:.4f}" offset="0"/>' for c in "RGB")
    return (f'<feComponentTransfer in="{src}" result="{out}">'
            f'{rows}</feComponentTransfer>')


def _multiply(a: str, b: str, out: str) -> str:
    """`k1*i1*i2`, on premultiplied values, which is a plain multiply."""
    return (f'<feComposite in="{a}" in2="{b}" operator="arithmetic" '
            f'k1="1" k2="0" k3="0" k4="0" result="{out}"/>')


def brush(seed: int, unit: float, pitch: int) -> str:
    """Three scales of noise multiplied into one field named `field`.

    A primitive chain and not a `<filter>`, because a field cannot be shared
    between the spans. `feImage` does resolve a fragment inside its own
    `<svg>` on Chrome 158, but each span here is a separate `<svg>`, and one
    `<g>` carrying the field would have to live in exactly one of them. The
    spans that did not hold it got transparent black and no warning. So the
    field is built where it is consumed, once per span.

    The scales are what a loaded brush leaves: whole passes differing in how
    much fluid they carried, long thin places where it was drying, and a fine
    grain over both. One field cannot do it, because a single turbulence
    reads as static.

    Pass banding is the part that does not port. ImageMagick quantises space,
    resizing a `1 x passes` strip with no interpolation, and no SVG primitive
    does that. The hardness comes from an anisotropic frequency instead, near
    zero across and one cycle per line down, with `discrete` quantising the
    values it produces.
    """
    down = 1.0 / max(pitch, 2)
    steps = " ".join(f"{v:.2f}" for v in (0.62, 0.73, 0.84, 0.93, 1.0))
    bands = "".join(f'<feFunc{c} type="discrete" tableValues="{steps}"/>'
                    for c in "RGB")
    return (
        _turbulence("fractalNoise", f"0.0004 {down:.4f}", 1, seed + PASS, "p0")
        + _grey("p0", "p1")
        + f'<feComponentTransfer in="p1" result="p2">{bands}'
          f'</feComponentTransfer>'
        + _turbulence("fractalNoise", "0.01 0.01", 2, seed + WARP, "w0")
        + _opaque("w0", "warp")
        + f'<feDisplacementMap in="p2" in2="warp" scale="{pitch / 2:.1f}" '
          f'xChannelSelector="R" yChannelSelector="G" result="passes"/>'
        + _turbulence("fractalNoise", "0.004 0.09", 2, seed + LONG, "l0")
        + f'<feGaussianBlur in="l0" stdDeviation="{20 * unit:.1f} 0" '
          f'result="l1"/>'
        + _grey("l1", "l2")
        + _gamma("l2", 2.2, "long")
        + _turbulence("fractalNoise", "0.05 0.5", 3, seed + FINE, "f0")
        + f'<feGaussianBlur in="f0" stdDeviation="{3 * unit:.1f} 0" '
          f'result="f1"/>'
        + _grey("f1", "f2")
        + _gamma("f2", 3.0, "fine")
        + _multiply("long", "fine", "grain")
        + _multiply("grain", "passes", "field"))


def fluid_filter(tag: str, seed: int, unit: float, pitch: int,
                 floor: float, box: tuple[int, int, int, int],
                 shadow: str) -> str:
    """Tear the stroke's edges and thin it where the brush was drying.

    The alpha chain leaves the colour alone. The fluid's tone is the
    `fill` on the rects, so nothing between here and the output can shift
    it off what `fluid_color` mixed.

    The drop shadow at the end is the one deliberate exception, and it is
    colour the filter introduces. Measured on a cut across a stroke's
    bottom edge: fluid at (255, 254, 247), the shadow row at
    (230, 228, 215), paper at (250, 250, 240). So a pixel the filter adds
    does go darker than the paper, outside the mark rather than under it,
    which is what makes the mark visible on a white page.

    `feDisplacementMap` takes one `scale` for both axes, and a stroke's end
    wanders sideways much further than up and down. So the anisotropy goes
    into the map and not the scale: R carries the noise and G is pinned flat
    at 0.5, which displaces by zero.

    `box` is the filter region in page coordinates, already widened by the
    tear. A displaced edge samples with no edge extension, so an edge pushed
    outward past the region comes back transparent, which reads as the stroke
    end retreating inside its own word.
    """
    x, y, w, h = box
    amp = drift(unit)
    return (
        f'<filter id="fluid-{tag}" filterUnits="userSpaceOnUse" '
        f'x="{x}" y="{y}" width="{w}" height="{h}" {LINEAR}>'
        + brush(seed, unit, pitch)
        + _turbulence("fractalNoise", "0.08 0.08", 2, seed + EDGE, "e0")
        # R carries the noise and G is pinned to 0.5, which displaces by
        # zero vertically. A stroke's end wanders sideways much further than
        # up or down, and one `scale` drives both axes.
        + '<feColorMatrix in="e0" result="edge" type="matrix" '
          'values="1 0 0 0 0  0 0 0 0 0.5  0 0 0 0 0  0 0 0 0 1"/>'
        + f'<feDisplacementMap in="SourceGraphic" in2="edge" scale="{amp}" '
          f'xChannelSelector="R" yChannelSelector="G" result="torn"/>'
        # White at alpha = the field, so the multiply below leaves the fill
        # colour alone and only scales how much of it lands.
        + '<feColorMatrix in="field" result="a0" type="matrix" '
          'values="0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  1 0 0 0 0"/>'
        + f'<feComponentTransfer in="a0" result="thin"><feFuncA '
          f'type="linear" slope="{1 - floor:.3f}" intercept="{floor:.3f}"/>'
          f'</feComponentTransfer>'
        + _multiply("torn", "thin", "paint")
        # The lip of the dried stroke, throwing a shadow on the paper under
        # it. On a light page this is the whole of what separates a mark
        # from the page: `fluid_color` clamps to white, and `GHOST_FLOOR`
        # leaves four percent of alpha for the texture, so the stroke's own
        # tonal range sits inside the paper's. Measured on a 17px fixture,
        # the stroke's standard deviation goes from 3 to 5 with this and
        # its darkest pixel from 242 to 227, against paper at mean 246.
        #
        # Offset and blur scale with the type, or large text gets a
        # hairline and small text gets a slab. The filter region is already
        # widened by the tear, which is far more than this reaches.
        + f'<feDropShadow in="paint" dx="{max(1, round(0.6 * unit))}" '
          f'dy="{max(1, round(0.6 * unit))}" '
          f'stdDeviation="{0.6 * unit:.2f}" flood-color="{shadow}" '
          f'flood-opacity="{EDGE_ALPHA}"/>'
        + "</filter>")


def _rects(boxes, fill: str) -> str:
    """Inclusive page-coordinate boxes as rects, so a 1px word is 1px wide."""
    return "".join(
        f'<rect x="{x0}" y="{y0}" width="{x1 - x0 + 1}" '
        f'height="{y1 - y0 + 1}" fill="{fill}"/>'
        for x0, y0, x1, y1 in boxes)


def document(png: str, runs, kept, *, style: str, fluid: str, shadow: str,
             seed: int | None, unit: float, pitch: int, spans, size: tuple,
             tear: int, floor: float,
             column: tuple[int, int] | None = None) -> str:
    """One HTML page that draws the erasure when a browser opens it.

    `runs` are the stroke boxes and `kept` the word boxes cut back out of
    them, both inclusive and both in page coordinates. `spans` is what the
    finished image shows, one stacked `<div>` each.

    A kept word is cut out by a mask and not painted back over. CSS painting
    order applies `mask` after `filter`, so the spec guarantees the
    displacement cannot reach a kept word, where painting it back afterwards
    only guaranteed nothing had drawn over it yet.
    """
    if style not in ("whiteout", "black"):
        raise ValueError(f"unknown style {style!r}")
    width, height = size
    if width <= 0 or height <= 0:
        raise ValueError(f"cannot draw on a {width}x{height} page")
    # The visible column, which `render._frame` crops to on the other
    # engine. Marks are still placed in page coordinates and the `viewBox`
    # moves instead, so a run keeps the coordinates it was measured at.
    left, shown = column or (0, width)
    if shown <= 0:
        raise ValueError(f"cannot show a {shown}px column")

    # A browser seeds turbulence from an attribute, so there is no unseeded
    # render here. Asking for no seed gets the same texture every time, which
    # is a promise `--seed` cannot make of the ImageMagick engine.
    grain = 0 if seed is None else int(seed)
    ragged = style == "whiteout"
    paint = escape(fluid, quote=True) if ragged else "#000000"
    src = escape(png, quote=True)

    frames = []
    for i, (top, tall) in enumerate(spans):
        tag = str(i)
        rx, ry = left - tear, top - tear
        rw, rh = shown + 2 * tear, tall + 2 * tear
        page = (f'<image id="page-{tag}" xlink:href="{src}" x="0" y="0" '
                f'width="{width}" height="{height}"/>')
        band = f'x="{left}" y="{top}" width="{shown}" height="{tall}"'
        # The kept words come out of this mask as well as out of `spare`.
        # The ghost rides on this one, and a blurred copy of the page at
        # full opacity over a kept word is the word gone: measured on a
        # 12px fixture, the darkest pixel inside a kept box went from 0 to
        # 21 and the brightest from 250 to 165. `render.py` ran one mask
        # for both layers and punched the kept boxes out of it once.
        strokes = (f'<mask id="strokes-{tag}" maskUnits="userSpaceOnUse" '
                   f'{band}>{_rects(runs, "#fff")}'
                   f'{_rects(kept, "#000")}</mask>')
        spare = (f'<mask id="spare-{tag}" maskUnits="userSpaceOnUse" {band}>'
                 f'<rect {band} fill="#fff"/>'
                 f'{_rects(kept, "#000")}</mask>')
        defs = [page, strokes, spare]
        body = [f'<use xlink:href="#page-{tag}"/>']
        if ragged:
            region = f'x="{rx}" y="{ry}" width="{rw}" height="{rh}"'
            ghost = (f'<filter id="ghost-{tag}" filterUnits="userSpaceOnUse" '
                     f'{region} {LINEAR}><feGaussianBlur '
                     f'stdDeviation="{3.5 * unit:.1f}"/></filter>')
            defs.append(fluid_filter(tag, grain, unit, pitch, floor,
                                     (rx, ry, rw, rh),
                                     escape(shadow, quote=True)))
            defs.append(ghost)
            body.append(f'<g mask="url(#strokes-{tag})">'
                        f'<use xlink:href="#page-{tag}" '
                        f'filter="url(#ghost-{tag})"/></g>')
        wash = f' filter="url(#fluid-{tag})"' if ragged else ""
        body.append(f'<g{wash} mask="url(#spare-{tag})">'
                    f'{_rects(runs, paint)}</g>')
        frames.append(
            f'<div class="span" style="height:{tall}px">'
            f'<svg width="{shown}" height="{tall}" '
            f'viewBox="{left} {top} {shown} {tall}" '
            f'xmlns="http://www.w3.org/2000/svg" '
            f'xmlns:xlink="http://www.w3.org/1999/xlink">'
            f'<defs>{"".join(defs)}</defs>{"".join(body)}</svg></div>')

    return ('<!doctype html><html><head><meta charset="utf-8"><style>'
            'html,body{margin:0;padding:0;background:#fff}'
            '.span{display:block;overflow:hidden;font-size:0}'
            '</style></head><body>' + "".join(frames) + '</body></html>')
