"""The shared page read, and the pairing it has to preserve.

`read_page` hands back words and the image those words are positioned
against. OCR writes its screenshot over the DOM's capture at a different
scale, so returning one reader's words beside the other's image would put
every cover rectangle in the wrong place. These pin that it cannot.
"""

from __future__ import annotations

import io

import pytest

from redactor import dom, source
from redactor.source import Word


def words(n: int, tag: str = "w"):
    return [Word(f"{tag}{i}", left=10, top=i * 20, width=40, height=12)
            for i in range(n)]


@pytest.fixture
def readers(monkeypatch, tmp_path):
    """Both readers stubbed, each returning a count the test chooses."""
    state = {"dom": None, "ocr": [], "ocr_png": tmp_path / "ocr.png"}

    def fake_read(url, png, **kw):
        if state["dom"] is None:
            return None
        return dom.Read(state["dom"], str(png), "title", [])

    monkeypatch.setattr(dom, "read", fake_read)
    monkeypatch.setattr(source, "screenshot",
                        lambda url, png, **kw: state["ocr_png"])
    monkeypatch.setattr(source, "page_html", lambda url: None)
    monkeypatch.setattr(source, "from_image", lambda png, **kw: state["ocr"])
    return state


class TestReadPage:
    def test_a_good_dom_read_never_reaches_ocr(self, readers, tmp_path):
        readers["dom"] = words(200, "d")
        readers["ocr"] = words(999, "o")   # would win if it were consulted
        got, shot = dom.read_page("u", tmp_path / "p.png", least=120)
        assert next(w.text for w in got) == "d0"
        assert shot == tmp_path / "p.png"

    def test_ocr_words_come_with_the_ocr_image(self, readers, tmp_path):
        readers["dom"] = words(50, "d")
        readers["ocr"] = words(300, "o")
        got, shot = dom.read_page("u", tmp_path / "p.png", least=120)
        assert next(w.text for w in got) == "o0"
        assert shot == readers["ocr_png"]

    def test_dom_words_are_never_paired_with_the_ocr_image(self, readers,
                                                           tmp_path):
        # The DOM read is too thin to accept and OCR does no better, so the
        # only way to return anything here would be DOM words against the
        # screenshot OCR just wrote over them.
        readers["dom"] = words(50, "d")
        readers["ocr"] = words(30, "o")
        assert dom.read_page("u", tmp_path / "p.png", least=120) is None

    def test_a_thin_page_passes_when_the_caller_allows_it(self, readers,
                                                           tmp_path):
        readers["dom"] = words(50, "d")
        readers["ocr"] = words(30, "o")
        got, shot = dom.read_page("u", tmp_path / "p.png", least=20)
        assert len(got) == 50
        assert shot == tmp_path / "p.png"

    def test_neither_reader_answering_is_not_an_erasure(self, readers,
                                                        tmp_path):
        readers["dom"] = None
        readers["ocr"] = []
        assert dom.read_page("u", tmp_path / "p.png", least=20) is None

    def test_a_challenge_page_is_refused(self, readers, monkeypatch, tmp_path):
        readers["dom"] = None
        readers["ocr"] = [Word(t) for t in
                          ["Verifying", "you", "are", "human", "This", "may", "take", "a", "few", "seconds"]]
        monkeypatch.setattr(dom, "is_challenge", lambda ws: True)
        assert dom.read_page("u", tmp_path / "p.png", least=1) is None


class TestRankerScores:
    """A score per poem, not an index. One is comparable across pages."""

    def _pool(self):
        from redactor.candidates import Candidate
        from redactor.source import Word
        return ([Candidate(((0,),), 1), Candidate(((1,),), 1),
                 Candidate(((2,),), 1)],
                [Word("a"), Word("whale"), Word("harpoon")])

    def test_the_best_scored_poem_wins(self):
        from redactor import rank
        pool, _ = self._pool()
        got = rank._pick("1: 2 flat\n2: 5 turns the page\n3: 3 fine", pool)
        assert got[0] is pool[1]
        assert got[1] == "turns the page"

    def test_emphasis_round_the_numbers_survives(self):
        """Models bold them often enough to matter, and a stray asterisk
        would otherwise lose the line or land in the sentence."""
        from redactor import rank
        pool, _ = self._pool()
        assert rank._pick("**1**: **4** emphasis survives", pool)[1] == \
            "emphasis survives"

    def test_an_older_reply_still_names_a_poem(self):
        """One index and a sentence. Drift in the reply is not a reason to
        publish nothing."""
        from redactor import rank
        pool, _ = self._pool()
        said = []
        got = rank._pick("2\nit does something", pool, said.append)
        assert got[0] is pool[1]
        assert "one index" in said[0]

    def test_a_reply_naming_no_poem_ranks_nothing(self):
        from redactor import rank
        pool, _ = self._pool()
        assert rank._pick("no idea", pool) is None

    def test_a_score_for_a_poem_that_is_not_there_is_ignored(self):
        from redactor import rank
        pool, _ = self._pool()
        assert rank._pick("9: 5 a poem nobody offered", pool) is None


class TestRankerSaysWhy:
    """Three ways to get no ranking, and they are worth telling apart."""

    def _pool(self):
        from redactor.candidates import Candidate
        return [Candidate(((0, 1),), 1)], [Word("a"), Word("b")]

    def test_a_refusing_connector_reports_what_it_said(self, monkeypatch):
        import urllib.error

        from redactor import rank

        def refuse(req, timeout=None):
            raise urllib.error.HTTPError(
                req.full_url, 403, "Forbidden", {},
                io.BytesIO(b'{"error":{"message":"credits are exhausted"}}'))

        monkeypatch.setattr(rank, "discover", lambda *a, **k: "conn-1")
        monkeypatch.setattr(rank.urllib.request, "urlopen", refuse)
        said = []
        pool, words = self._pool()
        assert rank.by_gateway(pool, words, "u", log=said.append) is None
        assert "403" in said[0]
        assert "credits are exhausted" in said[0]

    def test_a_missing_connector_says_so_instead(self, monkeypatch):
        from redactor import rank
        monkeypatch.setattr(rank, "discover", lambda *a, **k: None)
        said = []
        pool, words = self._pool()
        assert rank.by_gateway(pool, words, "u", log=said.append) is None
        assert "no openrouter connector" in said[0]

    def test_by_model_hands_the_gateway_its_arguments(self, monkeypatch):
        # These were accepted and dropped, so naming a connection silently
        # got whichever one discovery happened to find.
        from redactor import rank
        seen = {}

        def spy(candidates, words, url, connection=None, model=None,
                shortlist=60, timeout=120, log=None):
            seen["connection"] = connection
            return

        monkeypatch.setattr(rank, "by_gateway", spy)
        monkeypatch.setattr(rank, "by_claude_code",
                            lambda *a, **k: None)
        pool, words = self._pool()
        rank.by_model(pool, words, "u", connection="chosen-by-caller")
        assert seen["connection"] == "chosen-by-caller"


class TestTearSparesTheType:
    """The torn edge may wander in the margin and nowhere else."""

    def _span(self):
        # Two words flush against each other, as a justified line sets them.
        return [Word("is", left=100, top=50, width=20, height=12),
                Word("shall", left=124, top=50, width=40, height=12)]

    def test_the_mask_is_forced_opaque_over_the_words(self, monkeypatch,
                                                      tmp_path):
        from redactor import render
        drawn = []
        monkeypatch.setattr(render, "_run", drawn.append)
        words = self._span()
        mask = tmp_path / "m.png"
        # chip origin sits 7px left and above the run, the tear's reach
        render._spare_the_type(mask, [0, 1], words, left=93, top=43,
                               magick="magick")
        rect = next(c[c.index("-draw") + 1] for c in drawn if "-draw" in c)
        assert rect == "rectangle 7,7 71,19"

    def test_the_rectangle_covers_every_word_in_the_run(self, monkeypatch,
                                                        tmp_path):
        # The right edge has to come from the last word, not the first: the
        # bug this guards published a poem ending in "shal".
        from redactor import render
        drawn = []
        monkeypatch.setattr(render, "_run", drawn.append)
        words = self._span()
        render._spare_the_type(tmp_path / "m.png", [0, 1], words,
                               left=100, top=50, magick="magick")
        rect = next(c[c.index("-draw") + 1] for c in drawn if "-draw" in c)
        right = int(rect.split()[-1].split(",")[0])
        assert right == 64                      # 124 + 40 - 100


class TestSpelledInitialisms:
    """CMU answers for the word when a word shares an initialism's spelling."""

    def test_an_initialism_is_read_letter_by_letter(self):
        from redactor.prosody import syllables
        assert syllables("AI") == 2

    def test_the_lowercase_word_keeps_its_own_reading(self):
        # Capitalisation is the only evidence available, so lowercase stays
        # the animal CMU has an entry for.
        from redactor.prosody import syllables
        assert syllables("ai") == 1

    def test_initialisms_cmu_already_knows_are_left_alone(self):
        # These are right in CMU because it holds them under their own
        # entries, so listing them here would add a way to be wrong.
        from redactor.prosody import syllables
        assert syllables("FBI") == 3
        assert syllables("HTML") == 4
        assert syllables("URL") == 3

    def test_an_acronym_said_as_a_word_is_not_spelled_out(self):
        from redactor.prosody import syllables
        assert syllables("NASA") == 2

    def test_the_line_this_came_from_no_longer_scans_as_ten(self):
        from redactor.prosody import syllables
        line = ["do", "it", "for", "AI", "tools", "you", "like", "to", "help", "you"]
        assert sum(syllables(w) for w in line) == 11


class TestControlsAndSocialRows:
    """Furniture an extractor vouches for.

    Both reached a pool on a live BBC article. The allowlist could not
    refuse either: `Save` is a word the page also uses, and the follow
    trailer is an ordinary paragraph that an extractor run over the
    rendered DOM keeps, though the same extractor run over the raw HTML
    drops it.
    """

    def _chrome(self, html):
        import pytest
        pytest.importorskip("playwright")
        from playwright.sync_api import sync_playwright

        from redactor import dom

        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1100,
                                                  "height": 2000})
                page.set_content(html)
                raw = page.evaluate(dom.EXTRACT)
            finally:
                browser.close()
        return {w["t"]: w["chrome"] for w in raw}

    def test_a_button_label_is_not_prose(self):
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<button aria-label='Save'><span>Save</span></button>"
            "<p>Daphne saved the pudding for the winter.</p>"
            "</article></body></html>")
        assert "Save" in got, "the fixture never produced the button label"
        assert got["Save"], "a button label reached the pool"
        assert not got["pudding"], "the article prose was called furniture"

    def test_a_follow_row_is_furniture(self):
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<p>Daphne steamed the pudding every autumn.</p>"
            "<p>Follow BBC Gloucestershire on "
            "<a href='https://www.facebook.com/bbcglos'>Facebook</a>, "
            "<a href='https://x.com/bbcglos'>X</a> and "
            "<a href='https://www.instagram.com/bbcglos'>Instagram</a>.</p>"
            "</article></body></html>")
        for word in ("Follow", "Facebook", "Instagram"):
            assert got.get(word), f"{word!r} reached the pool"
        assert not got["steamed"], "the article prose was called furniture"

    def test_one_social_link_in_a_sentence_is_not_a_row(self):
        """A paragraph may name a website without being a share bar. The
        rule wants two distinct platforms, so prose survives."""
        got = self._chrome(
            "<!doctype html><html><body><article><p>"
            "She posted the recipe to "
            "<a href='https://www.facebook.com/groups/puddings'>a group</a> "
            "and forgot about it until the winter came round again."
            "</p></article></body></html>")
        assert "recipe" in got, "the fixture never produced the prose"
        assert not got["recipe"]
        assert not got["winter"]


class TestTheWholeArticleIsRead:
    """The read returns the article, not a sample of it.

    A long page used to have one heading-delimited section drawn at random,
    and the bar for that was 300 words. One 956-word Wikipedia page came
    back as 186. The candidate space grows roughly exponentially in the
    words available, so most of what the page could make never existed.
    """

    def _page(self, secs=6, each=400):
        return [{"t": f"w{i}", "sec": i // each, "chrome": False,
                 "x": 10, "y": 10 + i, "w": 9, "h": 9}
                for i in range(secs * each)]

    def test_a_long_page_keeps_every_word(self):
        pool = self._page()
        assert len(pool) == 2400, "the fixture must be long enough to have been cut"
        assert len(dom._choose(pool, True, "")) == 2400

    def test_furniture_is_still_dropped(self):
        """Keeping the whole article is not keeping the whole page."""
        pool = self._page(secs=1, each=400)
        for w in pool[:50]:
            w["chrome"] = True
        assert len(dom._choose(pool, True, "")) == 350
        assert len(dom._choose(pool, False, "")) == 400

    def test_a_named_section_still_wins(self):
        pool = self._page(secs=2, each=400)
        pool[700]["t"] = "Fairuse"
        got = dom._choose(pool, True, "Fairuse")
        assert got and got[0]["t"] == "Fairuse"
        assert len(got) < 800, "a named section should not be the whole page"

    def test_the_read_is_the_same_twice(self):
        """Nothing in it draws, so there is nothing left to seed."""
        pool = self._page()
        assert dom._choose(pool, True, "") == dom._choose(pool, True, "")


class TestTheCaptureCeiling:
    """What the clip cuts must not stay in the word list.

    The clip caps height, so on a very long page the bottom falls outside
    the image. A word there still carries a box, so it would be kept,
    erased around and rendered against pixels the file does not hold.
    """

    def test_words_below_the_clip_are_dropped(self):
        kept = [{"t": "a", "x": 0, "y": 0, "w": 9, "h": 9},
                {"t": "b", "x": 0, "y": dom.MAX_CAPTURE + 500, "w": 9, "h": 9}]
        clip = dom._clip(kept, 1100)
        assert clip["height"] == dom.MAX_CAPTURE, "the fixture must hit the cap"
        got = [w["t"] for w in dom._within(kept, clip)]
        assert got == ["a"]

    def test_a_page_inside_the_ceiling_keeps_everything(self):
        kept = [{"t": "a", "x": 0, "y": 0, "w": 9, "h": 9},
                {"t": "b", "x": 0, "y": 4000, "w": 9, "h": 9}]
        clip = dom._clip(kept, 1100)
        assert clip["height"] < dom.MAX_CAPTURE
        assert len(dom._within(kept, clip)) == 2


class TestRealScansion:
    """CMU gives a monosyllable no stress, so ten of them match anything."""

    def test_the_library_separates_what_the_digits_cannot(self):
        from redactor.prosody import violations
        good = violations(["When", "I", "do", "count", "the", "clock", "that", "tells", "the", "time"])
        junk = violations(["cat", "dog", "bird", "hawk", "fish", "owl", "wren", "finch", "crow", "jay"])
        if good is None:
            pytest.skip("prosodic is not installed")
        assert good == 0
        assert junk > 1

    def test_the_cheap_check_cannot_separate_them(self):
        # Both pass `scans`, which is the whole reason the parser is here.
        from redactor.prosody import scans
        pat = "0101010101"
        assert scans(["When", "I", "do", "count", "the", "clock", "that", "tells", "the", "time"], pat)
        assert scans(["cat", "dog", "bird", "hawk", "fish", "owl", "wren", "finch", "crow", "jay"], pat)

    def test_a_missing_library_costs_nothing(self, monkeypatch):
        from redactor import prosody
        monkeypatch.setattr(prosody, "_parser", lambda: None)
        assert prosody.violations(["any", "words", "at", "all"]) is None

    def test_a_parse_failure_costs_one_candidate(self, monkeypatch):
        # espeak is wanted for a word CMU cannot pronounce. `scans` already
        # refuses those, so this is unreachable from the ladder, but a raise
        # here must not end the run.
        from redactor import prosody

        class Boom:
            def Text(self, _):
                raise RuntimeError("espeak not installed")

        monkeypatch.setattr(prosody, "_parser", Boom)
        # Not None, which is reserved for an absent parser and tells the caller
        # to fall back to the cheap stress check. A line that raised has to
        # cost its candidate instead, which is what this test's name claims and
        # what the assertion used to contradict.
        assert prosody.violations(["zxqv"]) == prosody.INF_VIOLATIONS
        assert prosody.violations(["zxqv"]) > 1


class TestScoringLeavesTimeToDraw:
    """Finding rhyme classes must not consume the whole rung."""

    def test_scoring_stops_at_half_the_budget(self, monkeypatch):
        # One table per class, each slower than a tenth of the budget, so a
        # loop bounded by the full deadline would score them all and leave
        # the draw nothing.
        import redactor.ladder as L

        built = []
        clock = {"t": 0.0}
        monkeypatch.setattr(L.time, "monotonic", lambda: clock["t"])

        class SlowSpace:
            def __init__(self, *a, **k):
                built.append(k.get("parts"))
                clock["t"] += 3.0

            def count(self):
                return 0

        monkeypatch.setattr(L, "Space", SlowSpace)
        monkeypatch.setattr(L, "rhyme_classes",
                            lambda w, **k: {f"P{i}": {f"w{i}"} for i in range(25)})
        monkeypatch.setattr(L, "_draw", lambda *a, **k: [])
        L.climb([Word("x")] * 40, budget_s=20.0, want=1)
        # Unrhymed rungs build a table too and carry no `parts`, so only the
        # scored classes count here.
        scored = [b for b in built if b]
        rhymed = sum(1 for r in L.RUNGS if L.SCHEMES.get(r))
        # 20s budget, half is 10s, three seconds a table: four per rung.
        assert len(scored) == 4 * rhymed, f"scored {len(scored)} classes"


class TestAgentParserIsComplete:
    """Every `args.x` the agent reads must be something its parser defines.

    An unattended run died on `args.seed` after two minutes of real work,
    because the CLI defines `--seed` and the agent's parser never did. The
    crash landed on the publish line, which only runs when a page is found
    and ranked, so nothing cheaper would have caught it.
    """

    def test_every_attribute_main_reads_is_defined(self):
        import ast
        import pathlib

        from redactor import run

        src = pathlib.Path(run.__file__).read_text()
        wanted = {
            node.attr
            for node in ast.walk(ast.parse(src))
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "args"
        }
        assert wanted, "found no args.* reads, so this test proves nothing"
        have = vars(run.build_parser().parse_args([]))
        missing = sorted(wanted - set(have))
        assert not missing, f"parser defines no {missing}"


class TestGalleryHeaderIsNotDuplicated:
    """GALLERY.md is reformatted on commit, so its head is not a fixed string."""

    def _published(self, stored, monkeypatch):
        from redactor import publish

        sent = {}
        monkeypatch.setattr(publish, "_call", lambda *a, **k: {"x": 1})
        monkeypatch.setattr(publish, "_inline_text", lambda _: stored)
        monkeypatch.setattr(publish, "put_file",
                            lambda c, r, p, data, m: sent.update(body=data))
        publish._prepend_gallery("c", "o/r", stamp="2026-01-01", url="u",
                                 poem="p", form="haiku", image_url=None,
                                 folder="f")
        return sent["body"].decode()

    def test_a_reflowed_header_is_still_replaced(self, monkeypatch):
        from redactor.publish import GALLERY_HEAD

        # What the formatter leaves behind: one long line, no hard wrap.
        reflowed = ("# Gallery\n\nEvery erasure this agent has published, "
                    "newest first. Each one deletes words from a single page "
                    "and keeps the rest in their original order.\n\n"
                    "## 2025-12-31\n\n```\nold\n```\n\n---\n")
        out = self._published(reflowed, monkeypatch)
        assert out.count("# Gallery") == 1, "the header was duplicated"
        assert out.startswith(GALLERY_HEAD)
        assert "2025-12-31" in out, "the older entry was dropped"

    def test_an_empty_gallery_keeps_one_header(self, monkeypatch):
        out = self._published("# Gallery\n\nsomething\n\n", monkeypatch)
        assert out.count("# Gallery") == 1


class TestTheAllowlistComparison:
    """The allowlist asks whether a node's text is in the article.

    `String.includes` answered a near-enough question: case-sensitive, and
    matching anywhere including inside a longer word.
    """

    def _off(self, html, article):
        import pytest
        pytest.importorskip("playwright")
        from playwright.sync_api import sync_playwright

        from redactor import dom

        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1100,
                                                  "height": 2000})
                page.set_content(html)
                page.evaluate("t => { window.__redactorRead = t; }", article)
                raw = page.evaluate(dom.EXTRACT)
            finally:
                browser.close()
        return {w["t"]: w["off"] for w in raw}

    def test_a_leading_capital_does_not_make_prose_furniture(self):
        """The case the measurement turned up.

        A cell repeating a sentence the article opens with a capital was
        called furniture, because the comparison was case-sensitive and the
        cell's own copy was lowercase.
        """
        article = "The quiet harbour kept its little boats asleep tonight."
        html = ("<!doctype html><html><body><div>"
                "<p>the quiet harbour kept its little boats asleep</p>"
                "</div></body></html>")
        off = self._off(html, article)
        assert off, "EXTRACT returned nothing, so nothing was compared"
        assert not any(off.values()), f"called furniture: {off}"

    def test_a_short_node_does_not_match_inside_a_longer_word(self):
        """`art` is not in an article that only says `particular`."""
        article = "Nothing particular to interest me on shore."
        html = ("<!doctype html><html><body><div>"
                "<nav><span>art</span></nav>"
                "<p>Nothing particular to interest me on shore.</p>"
                "</div></body></html>")
        off = self._off(html, article)
        assert "art" in off, "the fixture never produced the short node"
        assert off["art"], "a toolbar word matched inside `particular`"
        assert not off["particular"], "the article's own word was rejected"


class TestPageLinesAreGroupedByInk:
    """A line is a stretch of ink a reader sees unbroken.

    Contiguity decides which poems exist, so what counts as one line is
    load-bearing. Two earlier answers asked the DOM: keying on the tag name
    joined two table cells, and keying on the element split a paragraph
    wherever an anchor or an emphasis fell inside it.
    """

    def test_a_small_gap_on_one_row_is_one_line(self):
        assert len(set(dom._page_lines([
            (10, 10, 30, 16), (44, 10, 30, 16), (78, 10, 30, 16),
        ]))) == 1

    def test_a_column_gap_on_one_row_is_two(self):
        ids = dom._page_lines([(10, 10, 30, 16), (300, 10, 30, 16)])
        assert ids[0] != ids[1]

    def test_the_next_row_is_a_new_line(self):
        ids = dom._page_lines([(10, 10, 30, 16), (10, 40, 30, 16)])
        assert ids[0] != ids[1]

    def test_a_word_below_and_just_right_is_a_new_line(self):
        """Wrapped text runs back to the margin, so the gap alone catches
        it and makes the row test look redundant. It is not. A short
        heading followed by body text that starts a few pixels past where
        the heading ended gives a gap of a word space across two rows, and
        the gap test passes it. Dropping the row check left the suite
        green.
        """
        ids = dom._page_lines([(10, 10, 30, 16), (44, 40, 30, 16)])
        assert 44 - 40 <= 16, "the fixture must sit inside the gap allowance"
        assert ids[0] != ids[1]

    def test_boxes_overlapping_by_a_pixel_still_join(self):
        """Measured gaps ran as low as -1, so a hard floor of zero split
        pairs the page sets as one word space."""
        assert len(set(dom._page_lines([(10, 10, 30, 16),
                                        (39, 10, 30, 16)]))) == 1

    def test_the_threshold_scales_with_the_type(self):
        """The same 12 pixels, read two ways.

        At 40px type it is a word space. At 4px type it is three times the
        line height, which is a column. A fixed pixel threshold answers
        both the same and is wrong about one of them.
        """
        big = dom._page_lines([(10, 10, 30, 40), (52, 10, 30, 40)])
        small = dom._page_lines([(10, 10, 8, 4), (30, 10, 8, 4)])
        assert big[0] == big[1]
        assert small[0] != small[1]

    def test_an_inline_element_does_not_break_the_line(self, tmp_path):
        """The cost the element rule was paying.

        An anchor or an emphasis inside a paragraph is its own element, so
        two words a reader sees four pixels apart were charged as two runs.
        Over four pages, every pair split that way had the same gap as the
        pairs that were joined.
        """
        import pytest
        pytest.importorskip("playwright")

        from redactor import dom

        html = ("<!doctype html><html><body><article><p>"
                "The keeper walked the long stone wall and counted "
                "<em>every single lantern</em> he had lit that evening, "
                "thinking of the winter and the boats that never came."
                "</p></article></body></html>")
        page = tmp_path / "p.html"
        page.write_text(html)
        got = dom.read(f"file://{page}", tmp_path / "p.png", body_only=False)
        assert got is not None, "the fixture page did not read at all"
        at = {x.text: x for x in got.words}
        for want in ("counted", "every", "lantern", "he"):
            assert want in at, f"{want!r} did not survive the read"
        # The <em> opens after `counted` and closes before `he`, so both
        # boundaries are inside one visual line.
        assert at["counted"].top == at["every"].top, "the fixture wrapped"
        assert at["counted"].line == at["every"].line
        assert at["lantern"].line == at["he"].line

    def test_two_cells_of_one_row_are_two_lines(self, tmp_path):
        """The error the gap rule still has to refuse.

        Both cells of a table row sit on one baseline, and a tag-and-y key
        called them one line, so a single run joined the last word of one
        cell to the first of the next across the padding between them. That
        is the join the `Enumerator` docstring says the check exists for.
        """
        import pytest
        pytest.importorskip("playwright")

        from redactor import dom

        html = ("<!doctype html><html><body><article><table><tr>"
                "<td style='width:420px'>the quiet harbour kept its little "
                "boats</td>"
                "<td style='width:420px'>asleep beneath a wide and silver "
                "moon</td>"
                "</tr></table></article></body></html>")
        page = tmp_path / "t.html"
        page.write_text(html)
        got = dom.read(f"file://{page}", tmp_path / "t.png", body_only=False)
        assert got is not None, "the fixture page did not read at all"
        ws = got.words
        at = {x.text: x for x in ws}
        for want in ("boats", "asleep"):
            assert want in at, f"{want!r} did not survive the read: {ws}"
        boats, asleep = at["boats"], at["asleep"]
        # Without these the assertion below could hold for the wrong reason:
        # a fixture that wrapped would put them on two baselines anyway.
        assert boats.top == asleep.top, "the cells did not share a baseline"
        assert asleep.left - (boats.left + boats.width) > 100, (
            "the cells are not far enough apart to be a visible break")
        assert boats.line != asleep.line


class TestASeedReachesEveryDraw:
    """`--seed` has to reach the candidate draw, not just the brush.

    README documented `--no-llm --seed 7` as deterministic while the
    candidates the climb draws ran off an unseeded `random.Random()`, and
    the section the read picked was drawn unseeded too. Three runs of that
    exact command on a local fixture gave two different poems. The read no
    longer draws at all, so the climb is the one left to seed.
    """

    def test_erase_page_seeds_the_climb(self, monkeypatch, tmp_path):
        from redactor import agent, ladder

        seen = {}

        def fake_read_page(url, png, **kw):
            return [Word("w", width=4)] * 3, tmp_path / "p.png"

        def fake_climb(words, **kw):
            seen["climb"] = kw.get("rng")

        monkeypatch.setattr(dom, "read_page", fake_read_page)
        monkeypatch.setattr(ladder, "climb", fake_climb)
        mine = __import__("random").Random(7)
        agent.erase_page("u", out=tmp_path, rng=mine)
        assert seen["climb"] is mine, "the climb drew its candidates unseeded"

    def test_the_read_takes_no_generator(self):
        """It made no random choice once sections went, so it should not
        advertise one: a parameter that is accepted and ignored reads as
        determinism a caller does not get."""
        import inspect

        for fn in (dom.read, dom.read_page):
            assert "rng" not in inspect.signature(fn).parameters, fn.__name__


class TestDigitsNeverReachThePool:
    """A token holding a digit is not countable, so it is not poem material.

    `prosody` strips all but letters before the CMU lookup, so a digit is
    worth nothing: "2026" counted zero and "52-year-old" counted two. A
    published tanka's second line read "grandmother's 52-year-old Christmas"
    at a counted seven against a spoken eleven.
    """

    def test_normalize_ok_refuses_a_token_holding_a_digit(self):
        from redactor.source import normalize_ok

        assert normalize_ok("Christmas")
        assert not normalize_ok("2026")          # counted 0
        assert not normalize_ok("52-year-old")   # counted 2, spoken 5
        assert not normalize_ok("COVID-19")      # counted 2, spoken 4

    def test_every_token_the_gate_admits_is_worth_a_syllable(self):
        """The gate and the counter have to agree about what is countable.

        Asserting the refusals alone would pass on a gate that refused
        everything, so this pins the other direction: nothing the gate lets
        through counts zero.
        """
        from redactor.prosody import syllables
        from redactor.source import normalize_ok

        for token in ["Christmas", "2026", "52-year-old", "COVID-19", "3D",
                      "[", "2", "]", "(1888", "1949)", "ago", "I", "'s"]:
            if normalize_ok(token):
                assert syllables(token) > 0, f"{token!r} admitted, worth 0"

    def test_the_browser_read_applies_the_gate_too(self, tmp_path):
        """Only the OCR path applied it, so the browser was the way in.

        Measured on four cached pages before this: 28 of 186 words on a
        Wikipedia read were reference markers like `[ 2 ]`, and 97 of 362 on
        a gallery index were dates. Every one of them failed `normalize_ok`
        already; nothing asked it.
        """
        import pytest
        pytest.importorskip("playwright")

        from redactor import dom

        prose = ("Daphne Townsend would make her Christmas pudding every "
                 "autumn in 1965 and hang it in the pantry until the "
                 "following winter, when the 52-year-old recipe came out "
                 "again for another season of visitors.")
        page = tmp_path / "p.html"
        page.write_text(f"<!doctype html><html><body><article><p>{prose}</p>"
                        f"</article></body></html>")
        got = dom.read(f"file://{page}", tmp_path / "p.png", body_only=False)
        assert got is not None, "the fixture page did not read at all"
        texts = [w.text for w in got.words]
        assert "Christmas" in texts, f"the prose did not survive: {texts}"
        assert "1965" not in texts
        assert "52-year-old" not in texts


class TestFurnitureInsideTheArticle:
    """The blocklist only catches furniture somebody already met.

    A BBC article's share row sits inside the article element and matches none
    of the CHROME selectors, so `Share Save Add I don't know how long,` came
    back as a tetrameter and was very nearly published. An article extractor
    puts none of those three words in the article, so its text is the
    allowlist over whole nodes.
    """

    def _run(self, html):
        """Extract from a page built here, with Readability loaded."""
        import pytest
        pytest.importorskip("playwright")
        from playwright.sync_api import sync_playwright

        from redactor import dom

        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1100, "height": 2000})
                page.set_content(html)
                raw = page.evaluate(dom.EXTRACT)
            finally:
                browser.close()
        return [w["t"] for w in raw if not w["chrome"]]

    def test_a_node_outside_the_parsed_article_is_furniture(self):
        """The allowlist, tested on its own rather than through Readability.

        An earlier version of this test built a page and hoped Readability
        would call the toolbar furniture. It did not, so the test passed on
        code that was wrong and proved nothing about the condition. What is
        mine to pin is that EXTRACT honours the text it is given, so the text
        is given here.
        """
        import pytest
        pytest.importorskip("playwright")
        from playwright.sync_api import sync_playwright

        from redactor import dom

        prose = ("Daphne Townsend would make her Christmas pudding every "
                 "autumn and hang it in the pantry until the following winter.")
        html = f"""<!doctype html><html><body><div id="main">
            <div class="toolbar"><span>Share</span><span>Save</span></div>
            <p>{prose}</p>
          </div></body></html>"""
        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1100, "height": 2000})
                page.set_content(html)
                # The article as an extractor reported it, with the toolbar
                # absent. No marked ancestor, so this is the only thing that
                # can tell the toolbar from the prose.
                page.evaluate("t => { window.__redactorRead = t; }", prose)
                raw = page.evaluate(dom.EXTRACT)
            finally:
                browser.close()
        # EXTRACT reports the allowlist as `off` and the selector list as
        # `chrome`; `_body_words` rules on which to honour. Both are applied
        # here, which is what the read does on a page the filter fits.
        kept, why = dom._body_words(raw)
        kept = [w["t"] for w in kept]
        assert why == "", why
        assert "pudding" in kept, "the prose was dropped with the furniture"
        for word in ("Share", "Save"):
            assert word not in kept, (
                f"{word!r} survived as body text, so a share row reads as prose")

    def test_a_page_the_extractor_refused_keeps_its_words(self):
        """The allowlist is set only where the parse succeeded, so a page it
        refuses falls back to the selector list instead of coming back empty.
        One already-published source reads as two words on the DOM path and is
        carried by the OCR fallback, so an empty answer here would be worse
        than a coarse one."""
        import pytest
        pytest.importorskip("playwright")
        from playwright.sync_api import sync_playwright

        from redactor import dom

        html = ("<!doctype html><html><body><table><tr><td>Neysa McMein "
                "painted covers</td></tr></table></body></html>")
        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1100, "height": 2000})
                page.set_content(html)
                raw = page.evaluate(dom.EXTRACT)   # __redactorRead never set
            finally:
                browser.close()
        kept = [w["t"] for w in dom._body_words(raw)[0]]
        assert "Neysa" in kept, "a page the extractor refused lost its words"


class TestTheAllowlistCannotEmptyAPage:
    """A refinement that removes everything has misread the page.

    The article text filters furniture the selectors miss, but it is matched
    against live DOM nodes and one BBC request returned a variant that aligned
    with nothing. Every word became furniture, the DOM read came back empty,
    and the page fell through to OCR. A filter must not be able to do that.
    """

    def _pool(self, kept, dropped):
        return ([{"t": "a", "chrome": False, "off": False}] * kept
                + [{"t": "b", "chrome": False, "off": True}] * dropped)

    def test_a_working_allowlist_is_honoured(self):
        words, why = dom._body_words(self._pool(80, 20))
        assert len(words) == 80
        assert why == "", why

    def test_an_allowlist_that_matches_nothing_is_refused(self):
        words, why = dom._body_words(self._pool(0, 100))
        assert len(words) == 100, "the page was emptied by its own filter"
        assert "0 of 100" in why
        assert "selectors alone" in why, why

    def test_the_fallback_says_so(self):
        """Silence here would mean furniture in a poem with nothing in the log
        to explain where it came from."""
        words, why = dom._body_words(self._pool(5, 95))
        assert len(words) == 100
        assert why, "the coarse filter was used with no note"

    def test_the_threshold_is_the_only_thing_deciding(self):
        n = 100
        edge = int(dom.KEEP_AT_LEAST * n)
        assert dom._body_words(self._pool(edge, n - edge))[1] == ""
        assert dom._body_words(self._pool(edge - 1, n - edge + 1))[1] != ""

    def test_a_page_of_pure_furniture_is_still_empty(self):
        words, why = dom._body_words([{"t": "a", "chrome": True, "off": True}] * 5)
        assert words == []
        assert why == "", why
