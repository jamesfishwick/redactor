import re
import xml.etree.ElementTree as ET

import pytest

from redactor import overlay, render

SVG = "{http://www.w3.org/2000/svg}"

RUNS = [(40, 100, 199, 119), (210, 100, 259, 119), (40, 130, 289, 149)]
KEPT = [(60, 102, 99, 117), (220, 132, 249, 147)]
SPANS = [(94, 62), (400, 30)]
SIZE = (600, 5000)


def draw(**over):
    """One call with every argument named, so a test overrides just its own."""
    args = {"png": "page.png", "runs": RUNS, "kept": KEPT,
            "style": "whiteout", "fluid": "#fffef8", "shadow": "#958d75",
            "seed": 7, "unit": 1.0,
            "pitch": 20, "spans": SPANS, "size": SIZE, "tear": render.TEAR,
            "floor": render.GHOST_FLOOR}
    args.update(over)
    return overlay.document(**args)


def spans_of(doc):
    """Each span's `<svg>` as parsed XML.

    Parsing instead of matching substrings, because a document that does not
    parse renders as nothing at all and every substring assertion would still
    pass on it.
    """
    return [ET.fromstring(m) for m in re.findall(r"<svg\b.*?</svg>", doc)]


def rects(node):
    return [(int(r.get("x")), int(r.get("y")),
             int(r.get("width")), int(r.get("height")))
            for r in node.iter(f"{SVG}rect")]


def painted(svg):
    """The group holding the fluid: the only `<g>` with no mask of strokes."""
    out = [g for g in svg.iter(f"{SVG}g")
           if "spare" in (g.get("mask") or "")]
    assert len(out) == 1, "expected exactly one group of strokes"
    return out[0]


class TestEverySpanParses:
    def test_each_span_is_well_formed(self):
        assert len(spans_of(draw())) == len(SPANS)

    def test_a_fluid_with_a_quote_in_it_cannot_break_out(self):
        doc = draw(fluid='#fff" onload="x')
        assert 'onload="x' not in doc
        assert len(spans_of(doc)) == len(SPANS)

    def test_a_filename_with_a_quote_in_it_cannot_break_out(self):
        doc = draw(png='p.png" onerror="x')
        assert 'onerror="x' not in doc
        assert len(spans_of(doc)) == len(SPANS)


class TestOneStrokePerRun:
    def test_each_run_is_one_rect(self):
        for svg in spans_of(draw()):
            assert len(rects(painted(svg))) == len(RUNS)

    def test_a_run_box_is_inclusive_of_its_last_pixel(self):
        svg = spans_of(draw(runs=[(10, 20, 10, 20)]))[0]
        assert rects(painted(svg)) == [(10, 20, 1, 1)]


class TestTheKeptWordsAreCutOutByMask:
    def test_every_kept_word_is_in_the_spare_mask(self):
        svg = spans_of(draw())[0]
        mask = svg.find(f".//{SVG}mask[@id='spare-0']")
        black = [r for r in mask.iter(f"{SVG}rect") if r.get("fill") == "#000"]
        assert [(x, y, w, h) for x, y, w, h in
                ((int(r.get("x")), int(r.get("y")), int(r.get("width")),
                  int(r.get("height"))) for r in black)] == [
            (x0, y0, x1 - x0 + 1, y1 - y0 + 1) for x0, y0, x1, y1 in KEPT]

    def test_the_mask_is_on_the_group_the_filter_is_on(self):
        """CSS applies mask after filter, which is what makes a kept word
        untouchable instead of merely untouched."""
        g = painted(spans_of(draw())[0])
        assert g.get("filter") == "url(#fluid-0)"
        assert g.get("mask") == "url(#spare-0)"

    def test_no_kept_word_is_painted_back_over_the_fluid(self):
        doc = draw()
        after = doc[doc.index("url(#fluid-0)"):]
        assert "page-0" not in after[:after.index("</svg>")]


class TestUserSpaceStaysPageCoordinates:
    def test_a_run_keeps_its_page_y_under_any_framing(self):
        wide = rects(painted(spans_of(draw(spans=[(0, 5000)]))[0]))
        tight = rects(painted(spans_of(draw(spans=[(94, 62)]))[0]))
        assert wide == tight

    def test_the_viewbox_starts_at_the_span_top(self):
        for (top, tall), svg in zip(SPANS, spans_of(draw()), strict=True):
            assert svg.get("viewBox") == f"0 {top} {SIZE[0]} {tall}"
            assert svg.get("height") == str(tall)


class TestTheSeedNamesOneTexture:
    def test_the_same_seed_gives_the_same_document(self):
        assert draw(seed=11) == draw(seed=11)

    def test_a_different_seed_gives_a_different_document(self):
        assert draw(seed=11) != draw(seed=12)

    def test_every_field_is_seeded_from_it(self):
        doc = draw(seed=1000)
        seeds = sorted({int(s) for s in re.findall(r'seed="(\d+)"', doc)})
        assert seeds == sorted(1000 + o for o in
                               (overlay.PASS, overlay.WARP, overlay.LONG,
                                overlay.FINE, overlay.EDGE))

    def test_no_two_fields_share_a_seed(self):
        """A shared seed correlates two fields that are multiplied together,
        which collapses three scales of noise back towards one."""
        offsets = (overlay.PASS, overlay.WARP, overlay.LONG, overlay.FINE,
                   overlay.EDGE)
        assert len(set(offsets)) == len(offsets)

    def test_no_seed_still_draws(self):
        doc = draw(seed=None)
        assert len(spans_of(doc)) == len(SPANS)
        assert doc == draw(seed=0)


class TestEveryFilterNamesItsColourSpace:
    def test_no_filter_inherits_linear_rgb(self):
        """The spec default is linearRGB, and a filter that inherits it is
        how two renders that read the same diverge."""
        doc = draw()
        assert doc.count("<filter ") == doc.count('sRGB')
        assert doc.count("<filter ") == 2 * len(SPANS)


class TestTheIdsAreUniquePerSpan:
    def test_nothing_is_defined_twice_in_one_document(self):
        """Two `<svg>` elements in one HTML document share an id namespace,
        so a repeated id makes `url(#fluid)` resolve to the wrong span."""
        ids = re.findall(r'id="([^"]+)"', draw())
        assert len(ids) == len(set(ids))

    def test_every_reference_resolves_inside_its_own_span(self):
        doc = draw()
        for i, svg in enumerate(spans_of(doc)):
            here = {e.get("id") for e in svg.iter() if e.get("id")}
            used = set(re.findall(r"url\(#([^)]+)\)", ET.tostring(
                svg, encoding="unicode")))
            used |= {h.removeprefix("#") for h in (
                e.get("{http://www.w3.org/1999/xlink}href")
                for e in svg.iter()) if h and h.startswith("#")}
            assert used <= here, f"span {i} points outside itself"


class TestTheFluidStaysNearlyOpaque:
    def test_the_alpha_floor_is_the_renderers_own(self):
        doc = draw()
        slope, intercept = (float(x) for x in re.search(
            r'<feFuncA type="linear" slope="([\d.]+)" '
            r'intercept="([\d.]+)"/>', doc).groups())
        assert intercept == pytest.approx(render.GHOST_FLOOR, abs=5e-4)
        assert slope + intercept == pytest.approx(1.0, abs=1e-3)

    def test_a_lower_floor_reaches_further_down(self):
        low = float(re.search(r'intercept="([\d.]+)"', draw(floor=0.5))
                    .group(1))
        assert low == pytest.approx(0.5, abs=5e-4)

    def test_the_filter_touches_alpha_and_not_colour(self):
        """The fluid's tone comes from `fluid_color`, whose only invariant is
        that it is never darker than the paper. A filter that shifted colour
        could break that after the fact."""
        doc = draw(fluid="#fffef8")
        assert doc.count('fill="#fffef8"') == len(RUNS) * len(SPANS)
        assert "feBlend" not in doc
        assert "mode=" not in doc


class TestTheFilterRegionOutlivesTheTear:
    @pytest.mark.parametrize("tear", [0, 4, 16, 40])
    def test_the_region_reaches_past_the_span_by_the_tear(self, tear):
        doc = draw(tear=tear)
        found = re.findall(
            r'filterUnits="userSpaceOnUse" x="(-?\d+)" y="(-?\d+)" '
            r'width="(\d+)" height="(\d+)"', doc)
        want = [(str(-tear), str(top - tear), str(SIZE[0] + 2 * tear),
                 str(tall + 2 * tear)) for top, tall in SPANS]
        assert found == [w for w in want for _ in range(2)]

    def test_a_region_clamped_to_the_span_would_crop_the_tear(self):
        """Premise for the test above: the tear is what makes the region
        bigger than the span, so a zero tear must give an exact fit."""
        tight = re.search(r'filterUnits="userSpaceOnUse" x="(-?\d+)" '
                          r'y="(-?\d+)"', draw(tear=0)).groups()
        assert tight == ("0", str(SPANS[0][0]))


class TestNothingReliesOnFeImage:
    def test_the_field_is_built_where_it_is_used(self):
        """Blink will not resolve `feImage` to an element in the same
        document, so a field defined in its own filter cannot be borrowed."""
        assert "feImage" not in draw()

    def test_each_fluid_filter_carries_its_own_field(self):
        doc = draw()
        assert doc.count('result="field"') == len(SPANS)


def reduces_to_luminance(prim):
    """True for a matrix whose three colour rows read one weighted sum."""
    if prim.tag != f"{SVG}feColorMatrix":
        return False
    v = prim.get("values", "").split()
    if len(v) != 20:
        return False
    return v[0:3] == v[5:8] == v[10:13] and len(set(v[0:3])) == 1


def back(filt, name, seen=None):
    """Every primitive upstream of `name`, nearest first.

    Walking the whole chain rather than looking one hop back, because a blur
    or a transfer between a turbulence and its consumer hides the turbulence
    from a single-hop check while changing nothing about its channels.
    """
    made = {p.get("result"): p for p in filt if p.get("result")}
    seen = seen if seen is not None else set()
    out = []
    todo = [name]
    while todo:
        here = todo.pop()
        if here in seen or here not in made:
            continue
        seen.add(here)
        prim = made[here]
        out.append(prim)
        todo += [prim.get(a) for a in ("in", "in2") if prim.get(a)]
    return out


def touches_source(chain):
    """True when the chain reaches the drawn marks and not only noise."""
    return any(p.get(a) == "SourceGraphic"
               for p in chain for a in ("in", "in2"))


class TestAMultipliedFieldIsOneScalar:
    """`feTurbulence` writes three independent noise fields, one per channel.

    Multiplying two fields only means something if each is a single scalar,
    so every noise input to an arithmetic multiply has to trace back through
    a matrix that collapses the colour rows to one weighted sum. Without it
    the product differs per channel, and the texture then depends on which
    channel something downstream happens to read.

    This replaces a check that required alpha be forced opaque instead.
    Measured on Chrome 158, a noisy alpha on either input of an `arithmetic`
    k1 multiply leaves the unpremultiplied result unchanged, so that check
    was holding the code to a property that does not affect the output.
    """

    def test_every_multiplied_noise_field_is_reduced_first(self):
        checked = 0
        for svg in spans_of(draw()):
            for filt in svg.iter(f"{SVG}filter"):
                for prim in filt:
                    if prim.tag != f"{SVG}feComposite":
                        continue
                    if prim.get("operator") != "arithmetic":
                        continue
                    for slot in ("in", "in2"):
                        src = prim.get(slot)
                        if not src or src == "SourceGraphic":
                            continue
                        chain = back(filt, src)
                        if not any(p.tag == f"{SVG}feTurbulence"
                                   for p in chain):
                            continue
                        if touches_source(chain):
                            continue  # displaced marks, not a scalar field
                        checked += 1
                        assert any(reduces_to_luminance(p) for p in chain), (
                            f"{src} is multiplied without being reduced")
        assert checked == 5 * len(SPANS), "premise: the chains were walked"

    def test_the_walk_reaches_a_turbulence_two_hops_up(self):
        """Premise: `back` reaches past an intervening primitive, which a
        single-hop check could not do."""
        filt = spans_of(draw())[0].find(f".//{SVG}filter[@id='fluid-0']")
        chain = back(filt, "fine")
        assert any(p.tag == f"{SVG}feTurbulence" for p in chain)
        assert any(p.tag == f"{SVG}feGaussianBlur" for p in chain)

    def test_the_displacement_map_keeps_its_channels_apart(self):
        """The map is the one field that must not be reduced: R and G carry
        different numbers, because they drive different axes."""
        filt = spans_of(draw())[0].find(f".//{SVG}filter[@id='fluid-0']")
        edge = next(p for p in filt if p.get("result") == "edge")
        assert not reduces_to_luminance(edge)
        v = edge.get("values").split()
        assert v[0:5] == ["1", "0", "0", "0", "0"], "R passes the noise"
        assert v[5:10] == ["0", "0", "0", "0", "0.5"], "G is pinned flat"


class TestTheStrokeThrowsItsOwnEdgeShadow:
    """On a light page the edge is the only thing separating a mark from
    the paper, since `fluid_color` clamps to white and `GHOST_FLOOR` leaves
    four percent of alpha for the texture."""

    def shadow(self, doc=None):
        d = doc if doc is not None else draw()
        m = re.search(
            r'<feDropShadow in="paint" dx="(\d+)" dy="(\d+)" '
            r'stdDeviation="([\d.]+)" flood-color="([^"]+)" '
            r'flood-opacity="([\d.]+)"/>', d)
        assert m, "no edge shadow in the fluid filter"
        return (int(m[1]), int(m[2]), float(m[3]), m[4], float(m[5]))

    def test_the_tear_amplitude_is_the_renderers_own(self):
        """Three things are sized from this number and they have to agree.
        It lived in two files until now: `render._drift` for the stroke
        pad and the raster margin, and a copy here for the displacement
        scale, which is the arithmetic that decides where a stroke ends."""
        for unit in (0.25, 1.0, 1.67, 3.0, 5.0):
            doc = draw(unit=unit)
            amp = int(re.search(r'<feDisplacementMap in="SourceGraphic" '
                                r'in2="edge" scale="(\d+)"', doc).group(1))
            assert amp == overlay.drift(unit)
            assert amp == render._drift(unit), "the two engines disagree"

    def test_small_type_still_gets_an_amplitude(self):
        """The floor, asserted as a number rather than against the function
        that produced it. Comparing generated markup to its own generator
        moves both sides together: dropping `max(3, ...)` passed the test
        above, because `overlay.drift` fell with it.

        At `text_unit`'s minimum of 0.25 the raw product is 1, and a tear
        of one pixel does not reach past a word's own last letter."""
        assert overlay.drift(0.25) == 3
        assert round(0.25 * 3.0) == 1, "premise: the floor is doing the work"

    def test_the_shadow_falls_behind_the_fluid(self):
        dx, dy, _sd, colour, alpha = self.shadow()
        assert (dx, dy) == (1, 1)
        assert colour == "#958d75"
        assert alpha == overlay.EDGE_ALPHA

    def test_the_edge_stays_below_collage_strength(self):
        """A range, because reading `EDGE_ALPHA` back off the markup only
        proves the constant reached it. Mutating 0.18 to 0.28 survived that.

        Rendered at four strengths on one page of 17px type. At 0.28 the
        marks read as paper collage, the covered type stops ghosting
        through, and the stroke's darkest pixel falls from 227 to 212
        against paper at 246. At 0.18 it still reads as a thin film.
        """
        assert 0.10 <= overlay.EDGE_ALPHA < 0.25

    def test_it_is_the_last_primitive_so_it_lies_under_the_stroke(self):
        """`feDropShadow` draws its blurred copy behind its input, so it
        has to take the finished stroke and not a field upstream of it."""
        doc = draw()
        filt = doc[doc.index('<filter id="fluid-0"'):]
        filt = filt[:filt.index("</filter>")]
        assert filt.rindex("feDropShadow") > filt.index('result="paint"')

    @pytest.mark.parametrize("unit,dx,sd", [
        (1.0, 1, "0.60"), (1.67, 1, "1.00"), (3.0, 2, "1.80"),
        (5.0, 3, "3.00"),
    ])
    def test_the_edge_scales_with_the_type(self, unit, dx, sd):
        """Fixed pixels give large type a hairline and small type a slab."""
        got_dx, got_dy, got_sd = self.shadow(draw(unit=unit))[:3]
        assert (got_dx, got_dy) == (dx, dx)
        assert f"{got_sd:.2f}" == sd

    def test_the_shadow_never_vanishes_on_small_type(self):
        dx, dy = self.shadow(draw(unit=0.1))[:2]
        assert dx >= 1 and dy >= 1, "rounding must not erase the offset"

    def test_the_shadow_stays_inside_the_filter_region(self):
        """A shadow reaching past the region is clipped and the mark gets a
        straight edge on one side."""
        for unit in (1.0, 3.0, 5.0):
            dx, dy, sd = self.shadow(draw(unit=unit))[:3]
            assert max(dx, dy) + 3 * sd < render.TEAR

    def test_a_quote_in_the_shadow_cannot_break_out(self):
        doc = draw(shadow='#000" onload="x')
        assert 'onload="x' not in doc
        assert len(spans_of(doc)) == len(SPANS)

    def test_black_throws_no_shadow(self):
        assert "feDropShadow" not in draw(style="black")


class TestTheColumnCropsWhatIsShown:
    """`render._frame` crops the magick render to the text column. The
    browser engine has no crop pass, so the document does it by moving the
    `viewBox` instead, and the marks stay in page coordinates.

    Every other test here runs with `column=None`, so without these the
    parameter could be ignored outright and the suite would not notice.
    """

    COL = (120, 300)

    def test_the_viewbox_moves_to_the_column(self):
        for (top, tall), svg in zip(SPANS, spans_of(draw(column=self.COL)),
                                    strict=True):
            assert svg.get("viewBox") == f"120 {top} 300 {tall}"
            assert svg.get("width") == "300"
            assert svg.get("height") == str(tall)

    def test_a_mark_keeps_its_page_coordinates(self):
        """The crop moves the window, never the marks. A run drawn at a
        shifted x would land off the word it was measured on."""
        full = rects(painted(spans_of(draw())[0]))
        cropped = rects(painted(spans_of(draw(column=self.COL))[0]))
        assert full == cropped

    def test_the_page_image_is_not_moved_with_the_window(self):
        """The `<image>` sits at the page origin. Drawing it at the column
        offset applies the shift twice and slides the type under the
        marks."""
        svg = spans_of(draw(column=self.COL))[0]
        img = svg.find(f".//{SVG}image")
        assert (img.get("x"), img.get("y")) == ("0", "0")
        assert img.get("width") == str(SIZE[0])

    def test_the_masks_cover_the_column_and_not_the_page(self):
        svg = spans_of(draw(column=self.COL))[0]
        for which in ("strokes-0", "spare-0"):
            mask = svg.find(f".//{SVG}mask[@id='{which}']")
            assert (mask.get("x"), mask.get("width")) == ("120", "300")

    def test_the_filter_region_follows_the_column(self):
        doc = draw(column=self.COL, tear=16)
        found = re.findall(
            r'filterUnits="userSpaceOnUse" x="(-?\d+)" y="-?\d+" '
            r'width="(\d+)"', doc)
        assert found, "no filter regions in the document"
        assert all(x == "104" and w == "332" for x, w in found), found

    def test_a_column_with_no_width_is_refused(self):
        with pytest.raises(ValueError, match="column"):
            draw(column=(10, 0))

    def test_no_column_shows_the_whole_page(self):
        """The default has to stay what every other test here assumes."""
        svg = spans_of(draw())[0]
        assert svg.get("width") == str(SIZE[0])
        assert svg.get("viewBox").startswith("0 ")


class TestTheGhostIsMaskedToTheStrokes:
    """The covered type showing faintly through is the look, not a flaw, so
    the page is blurred and then masked to the strokes. `backdrop-filter`
    would clamp sampling to each mark's own bounds, which blurs only what
    sits under it and gives a different thing entirely."""

    def test_the_blurred_page_shows_only_under_a_stroke(self):
        svg = spans_of(draw())[0]
        ghosts = [g for g in svg.iter(f"{SVG}g")
                  if "strokes" in (g.get("mask") or "")]
        assert len(ghosts) == 1
        inside = ghosts[0].find(f"{SVG}use")
        assert inside.get("filter") == "url(#ghost-0)"
        assert inside.get("{http://www.w3.org/1999/xlink}href") == "#page-0"

    def test_the_stroke_mask_shows_the_runs(self):
        mask = spans_of(draw())[0].find(f".//{SVG}mask[@id='strokes-0']")
        white = [r for r in mask.iter(f"{SVG}rect") if r.get("fill") == "#fff"]
        assert [(int(r.get("x")), int(r.get("y")), int(r.get("width")),
                 int(r.get("height"))) for r in white] == [
            (x0, y0, x1 - x0 + 1, y1 - y0 + 1) for x0, y0, x1, y1 in RUNS]

    def test_a_kept_word_is_cut_out_of_the_ghost_too(self):
        """The ghost is a blurred page at full opacity, so a kept word left
        in this mask is painted over and nothing afterwards restores it.
        `spare` holds the fluid off a kept word; this holds the blur off."""
        mask = spans_of(draw())[0].find(f".//{SVG}mask[@id='strokes-0']")
        black = [r for r in mask.iter(f"{SVG}rect") if r.get("fill") == "#000"]
        assert [(int(r.get("x")), int(r.get("y")), int(r.get("width")),
                 int(r.get("height"))) for r in black] == [
            (x0, y0, x1 - x0 + 1, y1 - y0 + 1) for x0, y0, x1, y1 in KEPT]

    def test_the_cut_out_comes_after_the_runs_it_subtracts(self):
        """Mask content paints in document order, so a black rect ahead of
        the white one it subtracts is overpainted and does nothing."""
        doc = draw()
        mask = doc[doc.index('<mask id="strokes-0"'):]
        mask = mask[:mask.index("</mask>")]
        assert mask.index('fill="#fff"') < mask.index('fill="#000"')

    def test_the_sharp_page_lies_under_the_ghost(self):
        doc = draw()
        assert doc.index('<use xlink:href="#page-0"/>') < doc.index("#ghost-0")

    def test_black_draws_no_ghost(self):
        assert "ghost" not in draw(style="black")


class TestBlackDestroysWithoutTexture:
    def test_a_black_bar_carries_no_filter(self):
        doc = draw(style="black")
        assert "<filter" not in doc
        assert "feTurbulence" not in doc

    def test_a_black_bar_is_opaque_black_whatever_fluid_says(self):
        doc = draw(style="black", fluid="#fffef8")
        assert "#fffef8" not in doc
        assert doc.count('fill="#000000"') == len(RUNS) * len(SPANS)

    def test_a_black_bar_still_spares_the_kept_words(self):
        g = painted(spans_of(draw(style="black"))[0])
        assert g.get("mask") == "url(#spare-0)"


class TestADocumentThatCannotBeDrawnIsRefused:
    @pytest.mark.parametrize("size", [(0, 100), (100, 0), (-1, 100)])
    def test_a_degenerate_page_raises(self, size):
        with pytest.raises(ValueError, match="cannot draw"):
            draw(size=size)

    def test_an_unknown_style_raises(self):
        with pytest.raises(ValueError, match="unknown style"):
            draw(style="greyout")

    def test_no_spans_draws_an_empty_body(self):
        doc = draw(spans=[])
        assert spans_of(doc) == []
        assert "<body></body>" in doc
