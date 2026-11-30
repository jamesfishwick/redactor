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
    state = {"dom": None, "ocr": [], "steel": None, "refused": False,
             "ocr_png": tmp_path / "ocr.png"}

    def fake_read(url, png, **kw):
        # The real `read` reports through the verdict before it returns, and
        # a refusal returns None, so a stub that skips this cannot reach the
        # branch that reads it.
        got = kw.get("verdict")
        if got is not None:
            got.refused = state["refused"]
        if state["dom"] is None:
            return None
        return dom.Read(state["dom"], str(png), "title", [])

    monkeypatch.setattr(dom, "read", fake_read)
    monkeypatch.setattr(source, "screenshot",
                        lambda url, png, **kw: state["ocr_png"])
    monkeypatch.setattr(source, "page_html", lambda url: None)
    monkeypatch.setattr(source, "from_image", lambda png, **kw: state["ocr"])
    # Without this the suite reaches the live gateway: `read_page` calls
    # `via_steel` on any thin read, and four of these tests did exactly that,
    # passing only because the gateway refuses callers outside a Sprite.
    monkeypatch.setattr(dom, "via_steel", lambda url, log=None: state["steel"])
    for var in ("REDACTOR_CONNECTION", "REDACTOR_STEEL_CONNECTION",
                "REDACTOR_OPENROUTER_CONNECTION"):
        monkeypatch.delenv(var, raising=False)
    return state


class TestReadPage:
    def test_a_good_dom_read_never_reaches_ocr(self, readers, tmp_path):
        readers["dom"] = words(200, "d")
        readers["ocr"] = words(999, "o")   # would win if it were consulted
        got, shot, _blocks = dom.read_page("u", tmp_path / "p.png", least=120)
        assert next(w.text for w in got) == "d0"
        assert shot == tmp_path / "p.png"

    def test_ocr_words_come_with_the_ocr_image(self, readers, tmp_path):
        readers["dom"] = words(50, "d")
        readers["ocr"] = words(300, "o")
        got, shot, _blocks = dom.read_page("u", tmp_path / "p.png", least=120)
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
        got, shot, _blocks = dom.read_page("u", tmp_path / "p.png", least=20)
        assert len(got) == 50
        assert shot == tmp_path / "p.png"

    def test_neither_reader_answering_is_not_an_erasure(self, readers,
                                                        tmp_path):
        readers["dom"] = None
        readers["ocr"] = []
        assert dom.read_page("u", tmp_path / "p.png", least=20) is None

    def test_read_page_honours_the_challenge_predicate(
            self, readers, monkeypatch, tmp_path):
        # Named for the plumbing, because that is all it can show: it stubs
        # out the predicate that decides. Whether the real list matches a
        # real interstitial is `TestEveryPhraseCarriesAPage`, which exists
        # because this test's old name hid a phrase that matched nothing.
        readers["dom"] = None
        readers["ocr"] = [Word(t) for t in
                          ["Verifying", "you", "are", "human", "This", "may", "take", "a", "few", "seconds"]]
        monkeypatch.setattr(dom, "is_challenge", lambda ws, **k: True)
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

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
    def test_a_button_label_is_not_prose(self):
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<button aria-label='Save'><span>Save</span></button>"
            "<p>Daphne saved the pudding for the winter.</p>"
            "</article></body></html>")
        assert "Save" in got, "the fixture never produced the button label"
        assert got["Save"], "a button label reached the pool"
        assert not got["pudding"], "the article prose was called furniture"

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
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

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_a_wrapper_holding_a_follow_row_keeps_its_article(self):
        """`closest` climbs, so the question has to be asked of the row.

        A heading has no `p` or `li` ancestor and bare prose has none either,
        so both resolve to the wrapper div, and a wrapper on a news page
        holds the share row as well as the body. Measured before this guard:
        23 of 23 words came back furniture, headline included, which then
        set `rescued=True` and put the consent list in front of the article.
        """
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<div class='article-body'>"
            "<h1>The harbour at midwinter</h1>"
            "Daphne steamed the pudding every autumn without fail."
            "<p>Follow us on "
            "<a href='https://www.facebook.com/x'>Facebook</a> and "
            "<a href='https://x.com/y'>X</a>.</p>"
            "</div></article></body></html>")
        for word in ("midwinter", "Daphne", "pudding"):
            assert word in got, f"the fixture never produced {word!r}"
            assert not got[word], f"{word!r} was called furniture"
        # The row itself still goes, or the guard has simply switched it off.
        assert got.get("Facebook"), "the follow row escaped"

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_two_platforms_are_enough(self):
        """The threshold was pinned from below only.

        The other fixtures here carry one link and three, so raising the
        count to three passes both and the two-platform row the comment
        cites walks through. This is that row.
        """
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<p>Daphne steamed the pudding every autumn.</p>"
            "<p>Follow us on "
            "<a href='https://www.facebook.com/x'>Facebook</a> and "
            "<a href='https://x.com/y'>X</a>.</p>"
            "</article></body></html>")
        assert "Follow" in got, "the fixture never produced the row"
        assert got["Follow"], "a two-platform row escaped"
        assert not got["pudding"], "the article prose was called furniture"

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_a_list_built_share_row_is_furniture(self):
        """The commonest share-row markup, and the rule could not see it.

        Judged at the innermost block each `li` holds one platform, so the
        count never reached two and every label came back as prose. Nothing
        caught that: the other fixtures here put their links in one
        paragraph, which is the shape a trailer takes and not the shape an
        icon bar takes.
        """
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<p>Daphne steamed the pudding every autumn.</p>"
            "<ul class='share'>"
            "<li><a href='https://www.facebook.com/x'>Facebook</a></li>"
            "<li><a href='https://x.com/y'>X</a></li>"
            "</ul></article></body></html>")
        for word in ("Facebook", "X"):
            assert word in got, f"the fixture never produced {word!r}"
            assert got[word], f"{word!r} reached the pool as prose"
        assert not got["pudding"], "the article prose was called furniture"

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_a_div_per_icon_share_row_is_furniture(self):
        """The same hole, one tag down. A row of nested divs put each link
        alone in its own block, so the labels came back as body words in the
        middle of the article."""
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<p>Daphne steamed the pudding every autumn.</p>"
            "<div class='share'>"
            "<div><a href='https://www.facebook.com/x'>Facebook</a></div>"
            "<div><a href='https://www.instagram.com/y'>Instagram</a></div>"
            "</div></article></body></html>")
        for word in ("Facebook", "Instagram"):
            assert word in got, f"the fixture never produced {word!r}"
            assert got[word], f"{word!r} reached the pool as prose"
        assert not got["pudding"], "the article prose was called furniture"

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_a_list_of_article_links_is_not_a_row(self):
        """The climb stops where prose starts, and a related-links list is
        the case that tests it: every item is a link and no two of them are
        social, so the list survives."""
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<p>Daphne steamed the pudding every autumn.</p>"
            "<ul><li><a href='/recipes/winter'>Winter recipes</a></li>"
            "<li><a href='https://x.com/y'>Our feed</a></li>"
            "</ul></article></body></html>")
        for word in ("Winter", "feed"):
            assert word in got, f"the fixture never produced {word!r}"
            assert not got[word], f"{word!r} was called furniture"

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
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

    def test_nothing_in_the_choice_draws(self):
        """Comparing a pure function to itself proved nothing.

        `test_the_read_takes_no_generator` pins the signature. What is
        left to pin here is that the body holds no randomness, which the
        source answers and two equal calls do not.
        """
        import ast
        import inspect
        import textwrap

        tree = ast.parse(textwrap.dedent(inspect.getsource(dom._choose)))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        for name in ("random", "shuffle", "sample", "choice", "choices", "rng"):
            assert name not in names, f"_choose reaches for {name!r}"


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

    def test_words_past_the_right_edge_are_dropped(self):
        """The clip fixes x at 0 and width at the viewport, so a
        horizontally overflowing page puts boxes outside the image. Only
        the vertical half was asked once, and `render.column` has no x
        clamp of its own to catch what got through."""
        kept = [{"t": "a", "x": 10, "y": 0, "w": 40, "h": 9},
                {"t": "b", "x": 1050, "y": 0, "w": 300, "h": 9}]
        clip = dom._clip(kept, 1100)
        assert clip["width"] == 1100 and 1050 + 300 > 1100, \
            "the fixture must overflow the capture"
        assert [w["t"] for w in dom._within(kept, clip)] == ["a"]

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


class TestConnectionOverrideIsScoped:
    """One pinned connection must not answer for every provider."""

    def test_the_bare_override_does_not_answer_for_steel(self, monkeypatch):
        import urllib.request

        from redactor import rank
        for v in ("REDACTOR_STEEL_CONNECTION", "REDACTOR_OPENROUTER_CONNECTION",
                  "REDACTOR_GITHUB_CONNECTION"):
            monkeypatch.delenv(v, raising=False)
        monkeypatch.setenv("REDACTOR_CONNECTION", "pinned-elsewhere")

        def refuse(*a, **k):
            raise OSError("no gateway in tests")

        monkeypatch.setattr(urllib.request, "urlopen", refuse)
        # Steel would otherwise have been handed another provider's id.
        assert rank.discover("steel") is None

    def test_a_provider_can_be_pinned_on_its_own(self, monkeypatch):
        from redactor import rank
        monkeypatch.setenv("REDACTOR_STEEL_CONNECTION", "pinned-steel")
        assert rank.discover("steel") == "pinned-steel"


class TestChromeFilterCannotEmptyThePage:
    """Filtering away every word means the heuristic missed.

    Asked of `_body_words`, which is where the rescue lives. `_choose`
    carried one too and `read` could not reach it, because `read` sets
    every `chrome` to False before calling it, so these same assertions
    passed there while guarding nothing the product runs.
    """

    def test_an_all_chrome_page_is_kept_rather_than_dropped(self):
        from redactor import dom
        raw = [{"t": f"w{i}", "chrome": True, "sec": 0} for i in range(40)]
        kept, why, rescued = dom._body_words(raw, allowlisted=True)
        assert len(kept) == 40
        assert rescued, "the caller must be told these are unverified"
        assert why == "", why

    def test_furniture_is_still_dropped_when_something_remains(self):
        from redactor import dom
        raw = ([{"t": "nav", "chrome": True, "sec": 0}]
               + [{"t": f"w{i}", "chrome": False, "sec": 0} for i in range(5)])
        kept, _why, rescued = dom._body_words(raw, allowlisted=True)
        assert [w["t"] for w in kept] == ["w0", "w1", "w2", "w3", "w4"]
        assert not rescued

    def test_an_empty_read_is_still_empty(self):
        from redactor import dom
        assert dom._body_words([], allowlisted=True) == ([], "", False)

    def test_a_declining_extractor_is_not_an_allowlist_pass(self):
        """An empty note means the allowlist ran, and it could not.

        `_article_text` returns nothing on an ImportError, on an extract
        exception, and whenever trafilatura finds no article, which it does
        on short and table-built pages. Nothing then sets the allowlist,
        every word arrives without an `off` key, the fine pass keeps all of
        them, and 100% retention reported itself as verified.
        """
        from redactor import dom
        raw = [{"t": f"w{i}", "chrome": False, "sec": 0} for i in range(5)]
        kept, why, rescued = dom._body_words(raw, allowlisted=False)
        assert len(kept) == 5
        assert not rescued
        assert "selectors alone" in why, why
        # With the allowlist available the same input says nothing.
        assert dom._body_words(raw, allowlisted=True)[1] == ""


class TestBaseHrefIsSafe:
    """The url reaches `_based` from an issue title anyone can write."""

    def test_a_quote_in_the_url_cannot_open_a_tag(self):
        from redactor.dom import _based
        out = _based("<html><body>x</body></html>",
                     'https://e.com/a"><script>alert(1)</script><x y="')
        assert "<script>" not in out
        assert "&quot;" in out or "&#" in out

    def test_a_non_http_scheme_is_refused(self):
        from redactor.dom import _based
        markup = "<html><head></head><body>x</body></html>"
        assert _based(markup, "javascript:alert(1)") == markup

    def test_the_doctype_stays_first(self):
        # Ahead of it, Chromium parses in quirks mode and every measured box
        # comes from a layout the page never had.
        from redactor.dom import _based
        out = _based("<!DOCTYPE html><html><body>x</body></html>",
                     "https://e.com/")
        assert out.lower().startswith("<!doctype html>")
        assert "<base href=" in out

    def test_a_base_inside_a_comment_does_not_count(self):
        from redactor.dom import _based
        out = _based('<html><head><!-- <base href="old"> --></head><body>x',
                     "https://e.com/")
        # The commented one does not count, so a real tag still goes in, and
        # it lands ahead of the comment where the parser will use it.
        assert '<base href="https://e.com/">' in out
        assert out.index("<base href=") < out.index("<!--")


class TestSteelSaysWhy:
    """Four ways `via_steel` returns nothing, and they differ."""

    def _call(self, monkeypatch, payload=None, err=None):
        import io

        from redactor import dom, rank
        monkeypatch.setattr(rank, "discover", lambda *a, **k: "conn")

        def fake(req, timeout=None):
            if err:
                raise err
            import json as j
            return io.BytesIO(j.dumps(payload).encode())

        class Ctx(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def opener(req, timeout=None):
            if err:
                raise err
            import json as j
            return Ctx(j.dumps(payload).encode())

        # `via_steel` imports urllib inside itself, so there is no
        # `dom.urllib` to patch; the real module is the seam.
        import urllib.request
        monkeypatch.setattr(urllib.request, "urlopen", opener)
        said = []
        return dom.via_steel("u", log=said.append), said

    def test_markup_comes_back_when_the_shape_is_right(self, monkeypatch):
        got, _ = self._call(monkeypatch, {"content": {"html": "<html>hi</html>"}})
        assert got == "<html>hi</html>"

    def test_content_as_a_string_is_accepted(self, monkeypatch):
        got, _ = self._call(monkeypatch, {"content": "<html>hi</html>"})
        assert got == "<html>hi</html>"

    def test_a_list_payload_does_not_raise(self, monkeypatch):
        # This walked blindly and raised AttributeError out of a function
        # whose callers do not wrap it.
        got, said = self._call(monkeypatch, [{"html": "x"}])
        assert got is None
        assert "not an object" in said[0]

    def test_a_200_carrying_an_error_says_so(self, monkeypatch):
        got, said = self._call(monkeypatch, {"error": "navigation timeout"})
        assert got is None
        assert "navigation timeout" in said[0]

    def test_an_http_refusal_reports_the_gateway_message(self, monkeypatch):
        import io
        import urllib.error
        err = urllib.error.HTTPError(
            "u", 403, "Forbidden", {},
            io.BytesIO(b'{"error":"credits are exhausted"}'))
        got, said = self._call(monkeypatch, err=err)
        assert got is None
        assert "403" in said[0] and "credits are exhausted" in said[0]

    def test_no_connector_is_distinct_from_a_refusal(self, monkeypatch):
        from redactor import dom, rank
        monkeypatch.setattr(rank, "discover", lambda *a, **k: None)
        said = []
        assert dom.via_steel("u", log=said.append) is None
        assert "no steel connector" in said[0]


class TestSteelBranchInReadPage:
    """Every branch of the Steel stage, none of which the suite reached."""

    def _run(self, monkeypatch, tmp_path, dom_words, steel_read, least=120):
        from redactor import dom, source

        def fake_read(url, png, **kw):
            if kw.get("html") is not None:
                return steel_read(png)
            return (dom.Read(dom_words, str(png), "DOM title", [])
                    if dom_words else None)

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: "<html>x")
        monkeypatch.setattr(source, "screenshot",
                            lambda url, png, **kw: tmp_path / "ocr.png")
        monkeypatch.setattr(source, "page_html", lambda url: None)
        monkeypatch.setattr(source, "from_image", lambda png, **kw: [])
        said = []
        got = dom.read_page("u", tmp_path / "page.png", least=least,
                            log=said.append)
        return got, said

    def test_a_better_steel_read_wins_and_keeps_its_own_image(
            self, monkeypatch, tmp_path):
        from redactor import dom

        def steel(png):
            return dom.Read(words(200, "s"), str(png), "DOM title", [])

        got, _ = self._run(monkeypatch, tmp_path, words(5, "d"), steel)
        assert got is not None
        w, shot, _blocks = got
        assert next(x.text for x in w) == "s0"
        # The capture must be the one the winning words were measured against.
        assert shot.name.endswith(".steel.png")

    def test_a_shorter_steel_read_is_refused(self, monkeypatch, tmp_path):
        from redactor import dom

        def steel(png):
            return dom.Read(words(2, "s"), str(png), "DOM title", [])

        # Steel only runs when the DOM read is under `least`, so a refused
        # Steel read leaves a read that was already too thin and the page is
        # given up. The log is the observable.
        got, said = self._run(monkeypatch, tmp_path, words(50, "d"), steel,
                              least=100)
        assert got is None
        assert any("keeping the DOM read" in m for m in said)

    def test_a_different_title_is_refused(self, monkeypatch, tmp_path):
        # Steel follows its own redirects, so more words can be another page.
        from redactor import dom

        def steel(png):
            return dom.Read(words(300, "s"), str(png), "Elsewhere", [])

        got, said = self._run(monkeypatch, tmp_path, words(50, "d"), steel,
                              least=100)
        assert got is None, "a redirect elsewhere must not be published"
        assert any("Elsewhere" in m for m in said)

    def test_steel_returning_nothing_says_so(self, monkeypatch, tmp_path):
        got, said = self._run(monkeypatch, tmp_path, words(5, "d"),
                              lambda png: None)
        assert got is None
        assert any("would not read" in m for m in said)


class TestUnterminatedComment:
    """A comment with no closing marker runs to the end of the document."""

    def test_the_base_tag_does_not_land_inside_it(self):
        # Blanking needed a closing `-->`, so nothing was blanked, `<head>`
        # was found inside the comment, and the tag went where no browser
        # would read it. Steel returns markup this broken routinely.
        from redactor.dom import _based
        out = _based("<html><!-- never closed <head><title>t</title></head>"
                     "<body>x</body></html>", "https://e.com/")
        assert out.index("<base") < out.index("<!--"), \
            "the base tag is inside an unterminated comment"


class TestLegacyConnectionNamesGithub:
    """`bin/poll` defaults REDACTOR_CONNECTION to a GitHub connection id."""

    def test_the_bare_name_answers_for_github(self, monkeypatch):
        from redactor import rank
        for v in ("REDACTOR_GITHUB_CONNECTION", "REDACTOR_OPENROUTER_CONNECTION"):
            monkeypatch.delenv(v, raising=False)
        monkeypatch.setenv("REDACTOR_CONNECTION", "gh-conn-id")
        assert rank.discover("github") == "gh-conn-id"

    def test_it_does_not_answer_for_openrouter(self, monkeypatch):
        # Honouring it here sent ranking traffic to an openrouter endpoint
        # carrying a github connection id.
        import urllib.request

        from redactor import rank
        monkeypatch.delenv("REDACTOR_OPENROUTER_CONNECTION", raising=False)
        monkeypatch.setenv("REDACTOR_CONNECTION", "gh-conn-id")

        def refuse(*a, **k):
            raise OSError("no gateway in tests")

        monkeypatch.setattr(urllib.request, "urlopen", refuse)
        assert rank.discover("openrouter") is None


# The wording of a real consent wall, which is what the CONSENT list exists
# for: it holds no bot-challenge phrase, so the bare test clears it.
WALL_TEXT = ("We and our 1,438 partners store and access personal data on "
             "your device Manage options Accept all cookies to continue")
WALL = WALL_TEXT.split()

BODY_TEXT = ("Call me Ishmael some years ago never mind how long precisely")
BODY = BODY_TEXT.split()

INTERSTITIAL_TEXT = ("Just a moment Verifying you are human This may take a "
                     "few seconds")
INTERSTITIAL = INTERSTITIAL_TEXT.split()


class TestOcrCannotUndoARefusal:
    """A refusal has to reach the reader that runs after it.

    Measured before this: the DOM refused a 198-word consent wall, OCR read
    the same pixels eleven lines later, and `read_page` published them. Both
    outcomes arrive at the caller as None, so the refusal had nowhere to go.
    """

    def test_a_page_the_dom_refused_is_not_published_by_ocr(
            self, readers, tmp_path):
        # Ordinary prose from OCR, carrying no wall or challenge wording, so
        # the refusal is the only thing that can refuse it. Given the wall
        # text instead, this passed with the refusal deleted, because the
        # consent list caught it: coverage that reads as coverage and holds
        # nothing. OCR of an interstitial under a site's own masthead is the
        # real shape of the leak.
        readers["dom"] = None
        readers["refused"] = True
        readers["ocr"] = [Word(t) for t in BODY * 30]
        assert len(readers["ocr"]) >= 120, "must clear `least` to be a leak"
        assert not dom.is_challenge([w.text for w in readers["ocr"]],
                                    consent=True), \
            "these words must be publishable, or the refusal is not what fails"
        assert dom.read_page("u", tmp_path / "p.png", least=120) is None

    def test_a_page_the_dom_could_not_read_is_still_read_by_ocr(
            self, readers, tmp_path):
        # The counterpart, and the reason the two cases cannot be merged.
        # OCR exists for the page the DOM could not read, such as a page
        # that is an image of text. Refusing both deletes the fallback
        # instead of guarding it.
        readers["dom"] = None
        readers["refused"] = False
        readers["ocr"] = words(200, "o")
        got = dom.read_page("u", tmp_path / "p.png", least=120)
        assert got is not None and len(got[0]) == 200

    def test_ocr_gets_the_consent_test_after_a_verified_read_too(
            self, readers, tmp_path):
        # Keyed to the DOM's verdict instead, this published. The DOM can
        # filter an overlay correctly, keep a few real body words, and
        # report nothing wrong -- and OCR then reads the overlay off the
        # screenshot, because OCR has no furniture filter to apply.
        readers["dom"] = words(5, "d")
        readers["refused"] = False
        readers["ocr"] = [Word(t) for t in WALL * 20]
        assert dom.read_page("u", tmp_path / "p.png", least=120) is None

    def test_a_page_with_no_wall_in_it_still_reads(self, readers, tmp_path):
        # The counterpart, so "refuse everything" cannot pass for a fix.
        readers["dom"] = words(5, "d")
        readers["ocr"] = [Word(t) for t in BODY * 30]
        got = dom.read_page("u", tmp_path / "p.png", least=120)
        assert got is not None and len(got[0]) == len(BODY) * 30

    def test_the_log_tells_a_refusal_from_a_thin_read(self, readers, tmp_path):
        readers["dom"] = None
        readers["refused"] = True
        readers["ocr"] = []
        said = []
        dom.read_page("u", tmp_path / "p.png", least=120, log=said.append)
        assert any("refused the page" in m for m in said)
        assert not any("gave 0 words" in m for m in said)


class TestConsentWordingOnlyCountsWhenUnverified:
    """`consent=` is the whole difference between the two word lists."""

    def test_a_wall_is_refused_once_the_filter_has_been_bypassed(self):
        assert dom.is_challenge(WALL, consent=True)

    def test_the_same_wall_clears_the_bare_test(self):
        assert not dom.is_challenge(WALL)

    def test_the_phrases_are_collocations_and_catch_prose_too(self):
        # The cost of the wider list, pinned rather than papered over: an
        # article about privacy law says "legitimate interest" in earnest.
        # It is only applied where the furniture filter was bypassed, which
        # is the only place the exposure exists.
        text = ("The court weighed the legitimate interest of the publisher "
                "against the reader's expectation of privacy")
        prose = text.split()
        assert not dom.is_challenge(prose)
        assert dom.is_challenge(prose, consent=True)


class TestTheDoctypeStaysFirst:
    """Anything ahead of the doctype puts Chromium in quirks mode.

    Measured in Chromium with the base tag inserted first:
    `document.compatMode` is "BackCompat", and every box this module
    measures then comes from a layout the page never had.
    """

    @pytest.mark.parametrize("lead", [
        "",
        "﻿",
        "  \n",
        "<!-- saved from url -->",
        '<?xml version="1.0" encoding="utf-8"?>',
        '<?xml version="1.0"?>\n<!-- saved -->\n',
    ])
    def test_the_base_tag_goes_after_it(self, lead):
        from redactor.dom import _based
        out = _based(f"{lead}<!DOCTYPE html><html><body>x</body></html>",
                     "https://e.com/")
        assert out[:out.index("<base")] == f"{lead}<!DOCTYPE html>"


class TestBaseHrefLeavesWhatItShould:
    def test_an_unclosed_ipv6_bracket_is_left_alone(self):
        # `urlsplit` raises ValueError on this, and the url arrives from an
        # issue title, so anyone can reach the raise.
        from redactor.dom import _based
        markup = "<html><head></head><body>x</body></html>"
        assert _based(markup, "http://[::1") == markup

    def test_a_page_that_already_has_a_base_is_untouched(self):
        # Two base tags are worse than none: the browser honours the first,
        # so injecting ours would be read and the page's own ignored.
        from redactor.dom import _based
        markup = ('<html><head><base href="https://orig.example/">'
                  "</head><body>x</body></html>")
        assert _based(markup, "https://e.com/") == markup


class TestWhyToleratesEveryPayloadShape:
    """`_why` runs inside `except HTTPError`, so a raise there kills the run.

    Nothing between it and the top wraps it: `read_page` does not wrap the
    `via_steel` call, and neither does `agent.erase_page`.
    """

    def _why(self, body):
        import urllib.error

        from redactor import rank
        err = urllib.error.HTTPError("u", 403, "Forbidden", {},
                                     io.BytesIO(body))
        return rank._why(err)

    @pytest.mark.parametrize("body,want", [
        (b'{"error":"credits are exhausted"}', "credits are exhausted"),
        (b'{"error":{"message":"no connector"}}', "no connector"),
        (b'"authentication failed"', "authentication failed"),
        (b"null", "None"),
        (b"[1, 2]", "[1, 2]"),
        (b'{"error":null}', "error"),
        (b"not json at all", "Forbidden"),
    ])
    def test_a_string_comes_back_whatever_the_shape(self, body, want):
        got = self._why(body)
        assert isinstance(got, str), "a raise here kills the reporting path"
        assert want in got


def raw_words(texts, chrome=False, tag="P"):
    """Words in the shape `EXTRACT` hands back from the page."""
    return [{"t": t, "x": 10, "y": i * 20, "w": 40, "h": 12,
             "chrome": chrome, "tag": tag, "sec": 0}
            for i, t in enumerate(texts)]


class TestReadReportsItsVerdict:
    """The real `read`, with the browser faked.

    The `readers` fixture stubs `dom.read` whole, so it can only imitate the
    verdict. What the reader downstream depends on is the real function
    writing it, and nothing exercised that: a `read` that never recorded a
    refusal left the whole suite green.
    """

    def _fake_playwright(self, raw, title, png_written):
        class Page:
            def goto(self, url, **kw):
                pass

            def set_content(self, html, **kw):
                pass

            def wait_for_timeout(self, ms):
                pass

            def add_script_tag(self, **kw):
                pass

            def content(self):
                # `read` hands this to the article extractor. Empty markup
                # means it finds no article, so the allowlist stays unset
                # and the selector pass is what these tests exercise.
                return "<html><body></body></html>"

            def evaluate(self, script, arg=None):
                return raw if script is dom.EXTRACT else None

            def title(self):
                return title

            def screenshot(self, path=None, **kw):
                png_written.append(path)

        class Browser:
            def new_page(self, **kw):
                return Page()

            def close(self):
                pass

        class Chromium:
            def launch(self, **kw):
                return Browser()

        class PW:
            chromium = Chromium()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return PW

    def _read(self, monkeypatch, tmp_path, raw, title="A page", section=""):
        import sys
        import types

        written = []
        pw = self._fake_playwright(raw, title, written)
        # Supplied through `sys.modules` rather than patched onto the real
        # module, because the browser is an optional extra and the suite has
        # to pass without it. `read` imports it inside itself, so this is
        # the seam, and it makes the function testable either way. The class
        # is the stand-in for `sync_playwright` itself: `read` calls it and
        # uses the result as a context manager.
        api = types.ModuleType("playwright.sync_api")
        api.sync_playwright = pw
        pkg = types.ModuleType("playwright")
        pkg.sync_api = api
        monkeypatch.setitem(sys.modules, "playwright", pkg)
        monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
        verdict = dom.Verdict()
        said = []
        got = dom.read("https://e.com/p", tmp_path / "p.png", section=section,
                       verdict=verdict, log=said.append)
        return got, verdict, said

    def test_an_ordinary_page_is_neither_refused_nor_unverified(
            self, monkeypatch, tmp_path):
        raw = raw_words(BODY)
        got, verdict, said = self._read(monkeypatch, tmp_path, raw)
        assert got is not None
        assert verdict.refused is False
        assert not any("unverified" in m for m in said)

    def test_a_bot_challenge_is_recorded_as_refused(
            self, monkeypatch, tmp_path):
        raw = raw_words(INTERSTITIAL)
        got, verdict, _ = self._read(monkeypatch, tmp_path, raw)
        assert got is None
        assert verdict.refused is True, \
            "the reader that runs next has no other way to learn this"

    def test_a_page_with_no_words_is_not_a_refusal(
            self, monkeypatch, tmp_path):
        # The distinction the whole fix turns on. OCR exists for this case,
        # so recording it as a refusal would delete the fallback.
        got, verdict, _ = self._read(monkeypatch, tmp_path, [])
        assert got is None
        assert verdict.refused is False

    def test_a_wall_kept_past_the_filter_is_refused(
            self, monkeypatch, tmp_path):
        raw = raw_words(WALL, chrome=True)
        got, verdict, said = self._read(monkeypatch, tmp_path, raw)
        assert got is None
        assert verdict.refused is True
        # And it does not announce them as kept on the way out. The line
        # said the words were kept unverified, and the next decision threw
        # them away.
        assert not any("are unverified" in m for m in said)
        assert any("the wrong page" in m for m in said)

    def test_a_body_the_filter_over_reached_on_is_unverified_not_refused(
            self, monkeypatch, tmp_path):
        # The album page: a content wrapper classed `banner` swallowed all
        # 261 words. They are kept, and marked for the next reader.
        raw = raw_words(BODY, chrome=True)
        got, verdict, said = self._read(monkeypatch, tmp_path, raw)
        assert got is not None
        assert verdict.refused is False
        # Said only now that the words really are kept.
        assert any("are unverified" in m for m in said)

    def test_the_rescue_line_counts_the_words_it_kept(
            self, monkeypatch, tmp_path):
        """The line carries two counts and nothing made them differ.

        Every other read here asks for the whole article, where `_choose`
        hands back the pool it was given, so the words that matched the
        filter and the words kept are the same number. The line could report
        either one twice and read correct. Asking for a named part makes them
        diverge, so a count taken from the wrong list fails here.
        """
        import re

        raw = raw_words(BODY, chrome=True)
        # Four words to a heading, which is what `_named_raw` walks: it stops
        # at the third distinct one.
        for i, word in enumerate(raw):
            word["sec"] = i // 4
        got, _verdict, said = self._read(monkeypatch, tmp_path, raw,
                                         section=BODY[0])
        assert got is not None
        line = next(m for m in said if "are unverified" in m)
        matched, kept = (int(n) for n in re.findall(r"\d+", line))
        assert matched == len(raw)
        assert kept < matched, \
            "the named part took the whole page, so nothing is tested"


class TestTheChallengeListMatchesTheRealWording:
    def test_a_cloudflare_interstitial_is_caught(self):
        # The list held "verify you are human" and the page says "Verifying
        # you are human", so the phrase this guard was written for matched
        # nothing. The stub in `test_a_challenge_page_is_refused` hid it.
        assert dom.is_challenge(INTERSTITIAL)

    def test_that_phrase_carries_it_on_its_own(self):
        # Without this, the test above passes on "just a moment", which the
        # same fixture happens to contain, and the broken phrase stays
        # broken. Measured: it did.
        assert dom.is_challenge(
            ["Verifying", "you", "are", "human", "before", "continuing"])


class TestTheTwoListsGetDifferentWindows:
    def test_a_wall_under_a_masthead_is_still_caught(self):
        # Judged on the opening words, eighty words of site furniture ahead
        # of the wall hid every phrase in it. The measured incident was 198
        # words, so this is not a corner.
        assert dom.is_challenge(["lorem"] * 80 + WALL, consent=True)

    def test_an_interstitial_phrase_deep_in_a_body_is_not_a_refusal(self):
        # Why the narrow window stays for CHALLENGE: it holds ordinary
        # English, and a page is allowed to say "just a moment" in earnest.
        assert not dom.is_challenge(["word"] * 100 + ["just", "a", "moment"])

    def test_an_interstitial_still_counts_at_the_top(self):
        assert dom.is_challenge(["just", "a", "moment"] + ["word"] * 100)


class TestAHiddenBaseDoesNotCount:
    """A `<base ` that no parser will read must not suppress injection."""

    @pytest.mark.parametrize("hiding", [
        "<script>document.write('<base href=\"x\">');</script>",
        "<template><base href=\"x\"></template>",
        "<style>/* <base href=\"x\"> */</style>",
        "<!-- <base href=\"x\"> -->",
        "<script>var s = '<base href=\"x\">';",   # never closed
    ])
    def test_the_real_tag_still_goes_in(self, hiding):
        # Skipping injection leaves the capture rendering unstyled against
        # about:blank, and nothing errors: the poem looks right over an
        # image that is not the page. Steel returns third-party markup.
        from redactor.dom import _based
        out = _based(f"<!DOCTYPE html><html><head>{hiding}</head>"
                     "<body>x</body></html>", "https://e.com/")
        assert '<base href="https://e.com/">' in out


class TestSteelIsNotAskedToRouteAroundARefusal:
    def test_a_refused_page_is_not_handed_to_a_third_party(
            self, readers, tmp_path, monkeypatch):
        # A site declining automated access is still declining it, and the
        # measurement in `via_steel`'s docstring says the proxy returns the
        # same interstitial. The call costs up to STEEL_TIMEOUT seconds.
        asked = []
        monkeypatch.setattr(dom, "via_steel",
                            lambda url, log=None: asked.append(url))
        readers["dom"] = None
        readers["refused"] = True
        readers["ocr"] = []
        assert dom.read_page("u", tmp_path / "p.png", least=120) is None
        assert asked == []

    def test_a_page_the_dom_could_not_read_is_still_handed_over(
            self, readers, tmp_path, monkeypatch):
        asked = []

        def steel(url, log=None):
            asked.append(url)

        monkeypatch.setattr(dom, "via_steel", steel)
        readers["dom"] = None
        readers["refused"] = False
        readers["ocr"] = []
        dom.read_page("u", tmp_path / "p.png", least=120)
        assert asked == ["u"], "this is the case Steel exists for"


# Earnest prose that the consent list matches. The furniture filter is what
# keeps this safe, so the page has to reach `read` with its words verified.
EARNEST_TEXT = ("The court weighed the legitimate interest of the publisher "
                "against the reader's expectation of privacy and found for "
                "neither side without further argument")
EARNEST = EARNEST_TEXT.split()


class TestTheConsentListIsKeyedToTheFilterInsideRead:
    """Driving `read`, because the keying lives there and nothing reached it.

    `TestConsentWordingOnlyCountsWhenUnverified` calls `is_challenge` beside
    the code instead of through it, so it cannot see which argument `read`
    passes. Measured: hard-coding `consent=True` there left all 232 tests
    passing, while an article saying "legitimate interest" in earnest was
    refused outright, Steel and OCR included.
    """

    def test_verified_words_are_judged_on_the_challenge_list_alone(
            self, monkeypatch, tmp_path):
        probe = TestReadReportsItsVerdict()
        raw = raw_words(EARNEST, chrome=False)
        got, verdict, _ = probe._read(monkeypatch, tmp_path, raw)
        assert dom.is_challenge(EARNEST, consent=True), \
            "this page must trip the wider list, or it tests nothing"
        assert verdict.refused is False
        assert got is not None, "an article may say 'legitimate interest'"

    def test_the_same_words_are_refused_once_the_filter_was_bypassed(
            self, monkeypatch, tmp_path):
        probe = TestReadReportsItsVerdict()
        raw = raw_words(EARNEST, chrome=True)
        got, verdict, _ = probe._read(monkeypatch, tmp_path, raw)
        assert verdict.refused is True
        assert got is None


ESSAY_TEXT = ("The whole essay turns on one question. Not whether the "
              "machine can think, but whether you are human in any sense "
              "the word still carries.")
ESSAY = ESSAY_TEXT.split()


class TestTheChallengeListStaysOffOrdinaryEnglish:
    def test_an_essay_asking_whether_you_are_human_is_not_refused(self):
        # The bare phrase "you are human" refused this. The cost is higher
        # than it looks: a refusal now stops Steel and OCR as well, so the
        # page is lost rather than read by something else. Pages about
        # machines thinking are squarely what this project erases.
        assert not dom.is_challenge(ESSAY)


class TestSteelsRefusalCostsSteelsRead:
    """Whose pixels were refused decides what the refusal costs.

    A refusal from the local browser stops everything, because OCR reads
    those same pixels. A refusal Steel collects is about Steel's machines
    and its own fetch, so it costs Steel's read. Returning None for it
    dropped a page the local browser had read and not refused, which is the
    distinction the whole arrangement rests on, inverted.
    """

    def _run(self, monkeypatch, tmp_path, steel_refuses, dom_words):
        from redactor import source
        shots = []

        def fake_read(url, png, **kw):
            verdict = kw.get("verdict")
            if kw.get("html") is not None:
                if verdict is not None:
                    verdict.refused = steel_refuses
                return None
            return (dom.Read(dom_words, str(png), "DOM title", [])
                    if dom_words else None)

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: "<html>x")
        monkeypatch.setattr(source, "screenshot",
                            lambda url, png, **kw: shots.append(png) or png)
        monkeypatch.setattr(source, "page_html", lambda url: None)
        monkeypatch.setattr(source, "from_image",
                            lambda png, **kw: words(300, "o"))
        said = []
        got = dom.read_page("u", tmp_path / "p.png", least=120,
                            log=said.append)
        return got, shots, said

    def test_a_thin_local_read_still_reaches_ocr(
            self, monkeypatch, tmp_path):
        # The page the fix broke. An image-of-text page renders a 50-word
        # caption here, Steel's datacenter address draws an interstitial,
        # and OCR is the reader that exists for exactly this page.
        got, shots, said = self._run(monkeypatch, tmp_path,
                                     steel_refuses=True,
                                     dom_words=words(50, "d"))
        assert got is not None, \
            "the local browser read this page and did not refuse it"
        assert len(got[0]) == 300
        assert shots, "OCR has to have actually run"
        assert any("its read is dropped" in m for m in said)

    def test_a_local_read_of_nothing_also_reaches_ocr(
            self, monkeypatch, tmp_path):
        got, _, _ = self._run(monkeypatch, tmp_path, steel_refuses=True,
                              dom_words=None)
        assert got is not None and len(got[0]) == 300

    def test_markup_that_would_not_parse_says_so_instead(
            self, monkeypatch, tmp_path):
        # The two Steel failures read the same from here and mean different
        # things, so the log has to separate them.
        got, _, said = self._run(monkeypatch, tmp_path, steel_refuses=False,
                                 dom_words=None)
        assert got is not None
        assert any("would not read" in m for m in said)
        assert not any("its read is dropped" in m for m in said)

    def test_only_the_local_refusal_stops_the_readers(
            self, readers, tmp_path, monkeypatch):
        # The other side of the same rule, so "never stop" cannot pass for
        # a fix either.
        asked = []
        monkeypatch.setattr(dom, "via_steel",
                            lambda url, log=None: asked.append(url))
        readers["dom"] = None
        readers["refused"] = True
        readers["ocr"] = [Word(t) for t in BODY * 30]
        assert dom.read_page("u", tmp_path / "p.png", least=120) is None
        assert asked == []


# One page per phrase. The list is incomplete by construction, so what can
# be held mechanically is that no phrase sits in it untested: thirteen of
# seventeen survived individual deletion before this, and two matched no
# wording any vendor emits.
CHALLENGE_SAMPLES = {
    "performing security verification":
        "example.com is performing security verification before you continue",
    "checking your browser": "Checking your browser before accessing the site",
    "enable javascript": "Please enable JavaScript and cookies to continue",
    "turn javascript on": "Please turn JavaScript on and reload the page",
    "verifying you are human": "Verifying you are human This may take a few seconds",
    "verify you are human": "Please verify you are human to continue",
    "verify that you are human": "We need to verify that you are human",
    "just a moment": "Just a moment while we check your connection",
    "access denied": "Access Denied You do not have permission to view this page",
    "request blocked": "Request blocked by the network security policy",
    "unusual traffic": "Our systems have detected unusual traffic from your network",
    "you have been blocked": "Sorry you have been blocked from this website",
    "are you a robot": "Are you a robot Confirm below to continue reading",
    "i'm not a robot": "Before you continue tick the box I'm not a robot",
    "press and hold to confirm": "Press and Hold to confirm before continuing",
    "incapsula incident": "Request unsuccessful Incapsula incident ID 1234-5678",
    "pardon our interruption": "Pardon Our Interruption as you were browsing",
}

CONSENT_SAMPLES = {
    "partners store":
        "We and our 1,438 partners store and use personal data on your device",
    "manage options": "Manage options and continue to the site",
    "legitimate interest": "Some partners process data under legitimate interest",
    "accept all cookies": "Accept all cookies to continue reading this article",
    "access information on a device":
        "Some vendors access information on a device to build a profile",
    "non-essential cookies": "Reject non-essential cookies and continue",
}


class TestEveryPhraseCarriesAPage:
    @pytest.mark.parametrize("phrase,page", sorted(CHALLENGE_SAMPLES.items()))
    def test_a_challenge_phrase_refuses_the_page_that_says_it(
            self, phrase, page):
        assert dom.is_challenge(page.split()), phrase

    @pytest.mark.parametrize("phrase,page", sorted(CONSENT_SAMPLES.items()))
    def test_a_consent_phrase_refuses_the_wall_that_says_it(
            self, phrase, page):
        assert dom.is_challenge(page.split(), consent=True), phrase
        # And only under `consent`, or the collocation would be refusing
        # ordinary prose on every read.
        assert not dom.is_challenge(page.split()), phrase

    def test_no_challenge_phrase_is_added_without_a_page(self):
        assert set(dom.CHALLENGE) == set(CHALLENGE_SAMPLES)

    def test_no_consent_phrase_is_added_without_a_page(self):
        assert set(dom.CONSENT) == set(CONSENT_SAMPLES)

    @pytest.mark.parametrize("phrase,page", sorted(CHALLENGE_SAMPLES.items())
                             + sorted(CONSENT_SAMPLES.items()))
    def test_a_page_demonstrates_only_its_own_phrase(self, phrase, page):
        # Otherwise the pairing proves the dict has a key rather than that
        # the key does any work: four samples carried a second phrase from
        # the same list, so deleting either left the parametrised case
        # passing on the other one.
        others = [p for p in (*dom.CHALLENGE, *dom.CONSENT) if p != phrase]
        text = " ".join(page.split()).lower()
        assert phrase in text
        assert [p for p in others if p in text] == []


class TestWhatTheNarrowWindowCosts:
    """The false positives these lists do have, recorded rather than found.

    Both are pre-existing phrases and both are ordinary English. They only
    fire in the opening words, which is the whole argument for the window.
    """

    @pytest.mark.parametrize("opening", [
        "He waited just a moment before answering the question",
        "Access denied the report said and nobody could say who had denied it",
    ])
    def test_an_opening_that_says_one_is_refused(self, opening):
        assert dom.is_challenge(opening.split())

    @pytest.mark.parametrize("opening", [
        "She pressed and held the shutter open in the failing light",
        "I thought I would sail about a little and see the watery world",
        "The whole essay turns on whether you are human in any sense",
        # Each of these was refused by an entry added to catch a real
        # interstitial. "a human being" is not a corner of English, and the
        # cost is total: a refusal stops all three readers.
        "Nobody doubts you are a human being with a history and a body",
        "What the chapter argues is that you are a human animal first",
        "The point I want to make is that a person is not a robot",
        "The press and hold gesture was new to the iPhone that year",
    ])
    def test_prose_the_lists_leave_alone(self, opening):
        assert not dom.is_challenge(opening.split())


class TestTheRescueLogCountsBothThings:
    def test_it_separates_what_matched_from_what_was_kept(
            self, monkeypatch, tmp_path):
        """The line reports the matched pool and the kept words apart.

        The two differed because a long page drew one of its sections. The
        read keeps the whole article now, so they coincide unless a section
        was asked for by name, and the line still has to name each rather
        than report one of them twice.

        Words are spelled rather than numbered because a token holding a
        digit is not poem material and never reaches the word list.
        """
        words = [f"w{'x' * (i % 7 + 1)}" for i in range(400)]
        raw = [{"t": t, "x": 10, "y": i * 20, "w": 40, "h": 12,
                "chrome": True, "tag": "P", "sec": i // 200}
               for i, t in enumerate(words)]
        probe = TestReadReportsItsVerdict()
        got, _, said = probe._read(monkeypatch, tmp_path, raw)
        assert got is not None
        assert any(f"every one of {len(raw)} words" in m for m in said)
        assert any(f"the {len(got.words)} kept here" in m for m in said)


class TestTheReaderRunsWithoutALog:
    """`log` is diagnostics. No branch may depend on being handed one.

    Measured before this: with no log, the Steel branch fell past its own
    guard into the comparison below and dereferenced the read it had just
    found to be None. Both fixtures covering that branch hardcode a log, so
    the suite read as covering it and exercised only its logging half.
    """

    def _run(self, monkeypatch, tmp_path, steel_read, **kw):
        from redactor import source

        def fake_read(url, png, **called):
            if called.get("html") is not None:
                return steel_read(png)
            return dom.Read(words(50, "d"), str(png), "DOM title", [])

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: "<html>x")
        monkeypatch.setattr(source, "screenshot",
                            lambda url, png, **k: tmp_path / "ocr.png")
        monkeypatch.setattr(source, "page_html", lambda url: None)
        monkeypatch.setattr(source, "from_image",
                            lambda png, **k: words(300, "o"))
        # No `log=`, which is the default and what the crash needed.
        return dom.read_page("u", tmp_path / "p.png", least=120, **kw)

    def test_markup_that_will_not_read_does_not_raise(
            self, monkeypatch, tmp_path):
        got = self._run(monkeypatch, tmp_path, lambda png: None)
        assert got is not None and len(got[0]) == 300

    def test_a_refusal_from_steel_does_not_raise_either(
            self, monkeypatch, tmp_path):
        def steel(png):
            return None

        got = self._run(monkeypatch, tmp_path, steel)
        assert got is not None and len(got[0]) == 300

    def test_a_steel_read_that_wins_does_not_raise(
            self, monkeypatch, tmp_path):
        # The other side of the same guard, so "always fall through" cannot
        # pass for a fix.
        def steel(png):
            return dom.Read(words(400, "s"), str(png), "DOM title", [])

        got = self._run(monkeypatch, tmp_path, steel)
        assert got is not None and len(got[0]) == 400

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
                page.evaluate(dom.SET_ARTICLE_TEXT, article)
                raw = page.evaluate(dom.EXTRACT)
            finally:
                browser.close()
        return {w["t"]: w["off"] for w in raw}

    @pytest.mark.allow_subprocess   # a real JS regex engine is the subject
    def test_a_very_long_text_node_does_not_kill_the_read(self):
        """The allowlist used to compile the node's own text.

        That made the node's length the engine's problem: V8 compiles a
        literal of 32,000 characters and throws at 33,000, and `read` wraps
        the whole session in a broad except, so one `pre`-wrapped document
        came back as a page with no words on it. A statute or a Gutenberg
        page is exactly that node.
        """
        body = "lorem ipsum dolor sit amet " * 1800     # ~48,600 chars
        assert len(body) > 40000, "the fixture is not long enough to throw"
        off = self._off(f"<!doctype html><html><body><div><pre>{body}</pre>"
                        f"</div></body></html>", body.strip())
        assert off, "EXTRACT returned nothing, so it did not survive"
        assert not any(off.values()), "the article's own text read as furniture"

    @pytest.mark.allow_subprocess   # a real JS regex engine is the subject
    def test_regex_metacharacters_match_literally(self):
        """`C++`, `a[i]` and `f(x)` are prose here and a pattern to a regex
        engine. The escape that handled them is gone with the compile."""
        article = "C++ was the language and a[i] held f(x) then."
        off = self._off(
            f"<!doctype html><html><body><div><p>{article}</p></div>"
            f"</body></html>", article)
        assert "language" in off, "the fixture never produced the prose"
        assert not any(off.values()), f"prose called furniture: {off}"

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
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

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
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

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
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

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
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
            return [Word("w", width=4)] * 3, tmp_path / "p.png", ()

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


class TestTheSeedReachesTheCli:
    """`--seed 7` is the README's own claim and nothing made it to CI.

    Dropping `rng=rng` from the climb in `cli.py` left the suite green, and
    so did dropping the generator in `run.py`, because nothing imports
    either entry point. The existing cover is on `agent.erase_page`, a
    layer below the wiring that broke.
    """

    def _poem(self, monkeypatch, tmp_path, seed):
        from test_pipeline import MOBY

        from redactor import cli, dom, render, source

        ws = [source.Word(t, left=10 + 40 * i, top=10, width=36, height=12,
                          line="r0")
              for i, t in enumerate(MOBY)]
        monkeypatch.setattr(dom, "read_page",
                            lambda *a, **k: (ws, tmp_path / "p.png", ()))
        monkeypatch.setattr(render, "erase", lambda *a, **k: tmp_path / "e.png")
        out = []
        monkeypatch.setattr("builtins.print",
                            lambda *a, **k: out.append(" ".join(map(str, a))))
        cli.main(["u", "--no-llm", "--no-pos", "--seed", str(seed),
                  "-o", str(tmp_path)])
        return "\n".join(out)

    def test_the_same_seed_gives_the_same_poem(self, monkeypatch, tmp_path):
        a = self._poem(monkeypatch, tmp_path, 7)
        b = self._poem(monkeypatch, tmp_path, 7)
        assert a, "the run produced no output, so nothing is compared"
        assert a == b

    def test_a_different_seed_can_give_a_different_poem(self, monkeypatch,
                                                        tmp_path):
        """Without this the equality above passes on a pipeline that always
        returns the same poem whatever the seed."""
        seen = {self._poem(monkeypatch, tmp_path, n) for n in range(12)}
        assert len(seen) > 1, "the seed changes nothing, so it is not read"


class TestAPoollessPageSaysSo:
    """The last silent exit in `read`.

    `normalize_ok` wants an ASCII letter, so a Cyrillic, Greek or CJK page
    loses every word after the screenshot has been taken, and a page that
    is mostly numerals goes the same way. Returning None without a word
    makes that indistinguishable from a browser failure, so the caller
    pays for a refetch and a full OCR pass that will fail identically.
    """

    def test_a_page_with_no_countable_word_logs_why(self, monkeypatch,
                                                    tmp_path):
        raw = raw_words(["\u041f\u0440\u0438\u0432\u0435\u0442",
                         "\u043c\u0438\u0440", "\u0441\u043d\u043e\u0432\u0430"])
        probe = TestReadReportsItsVerdict()
        got, verdict, said = probe._read(monkeypatch, tmp_path, raw)
        assert got is None, "the fixture must empty the pool"
        assert verdict.refused is False, "an unreadable page is not a refusal"
        assert any("counted for a form" in m for m in said), said

    def test_an_ordinary_page_does_not_say_it(self, monkeypatch, tmp_path):
        raw = raw_words(BODY)
        probe = TestReadReportsItsVerdict()
        got, _verdict, said = probe._read(monkeypatch, tmp_path, raw)
        assert got is not None
        assert not any("counted for a form" in m for m in said), said


class TestTheRenderIsGivenTheRefusedInk:
    """`_halo` clamps against the word list, so ink absent from it is ink
    the clamp cannot see. Both entry points have to hand the obstacles on,
    and dropping either argument left the suite green."""

    def _ws(self, tmp_path):
        from test_pipeline import MOBY

        from redactor.source import Word
        words = [Word(t, left=10 + 40 * i, top=10, width=36, height=12,
                      line="r0.0")
                 for i, t in enumerate(MOBY)]
        blocks = (Word("1965", left=4000, top=10, width=40, height=12,
                       line="!0"),)
        return words, blocks

    def test_the_cli_passes_them_to_erase(self, monkeypatch, tmp_path):
        from redactor import cli, dom, render

        words, blocks = self._ws(tmp_path)
        seen = {}
        monkeypatch.setattr(dom, "read_page",
                            lambda *a, **k: (words, tmp_path / "p.png", blocks))

        def fake_erase(png, ws, keep, dest, **kw):
            seen["texts"] = [w.text for w in ws]
            return dest

        monkeypatch.setattr(render, "erase", fake_erase)
        monkeypatch.setattr("builtins.print", lambda *a, **k: None)
        cli.main(["u", "--no-llm", "--no-pos", "--seed", "7",
                  "-o", str(tmp_path)])
        assert "1965" in seen.get("texts", []), \
            "the refused box never reached the render"

    def test_the_agent_run_passes_them_to_erase(self):
        """Read rather than run.

        `run.main` reaches a connector before it reaches the render, and
        stubbing the whole way there tests the stubs. The repo already
        walks this module's source for the same reason. What has to hold
        is that the one `render.erase` call in the publisher hands over
        the obstacles alongside the words, which is one argument and the
        thing that was silently droppable.
        """
        import ast
        import inspect

        from redactor import run

        tree = ast.parse(inspect.getsource(run))
        calls = [n for n in ast.walk(tree)
                 if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "erase"]
        assert len(calls) == 1, f"{len(calls)} erase calls, expected one"
        words_arg = calls[0].args[1]
        assert isinstance(words_arg, ast.List), (
            "the render is handed `words` alone, so `_halo` cannot clamp "
            "against the ink the pool refused")
        names = {e.value.id for e in words_arg.elts
                 if isinstance(e, ast.Starred)
                 and isinstance(e.value, ast.Name)}
        assert names == {"words", "blocks"}, names


class TestRunSeedsTheErase:
    """The other half of `--seed`, on the path that publishes unattended.

    `cli.main` has a test. `run.main` did not, and nothing imports it except
    an AST walk over its parser, so dropping the generator it builds left
    the whole suite green on the reader that actually ships poems.
    """

    def test_run_hands_erase_page_a_generator_when_seeded(self, monkeypatch,
                                                          tmp_path):
        import random as _random

        from redactor import agent, run

        seen = {}

        def fake_erase(url, **kw):
            seen["rng"] = kw.get("rng")

        monkeypatch.setattr(agent, "erase_page", fake_erase)
        monkeypatch.setattr(run.rank, "discover", lambda *a, **k: "conn")
        monkeypatch.setattr(run.agent, "next_job", lambda *a, **k: (
            "page", [type("J", (), {"url": "u", "section": ""})()]))
        monkeypatch.setattr(run.agent, "gallery", lambda *a, **k: [])
        monkeypatch.setattr(run.agent, "forms_in", lambda g: [])
        run.main(["--seed", "7", "-o", str(tmp_path)])
        assert isinstance(seen.get("rng"), _random.Random), \
            "the seeded run drew its candidates unseeded"

    def test_an_unseeded_run_hands_none(self, monkeypatch, tmp_path):
        """Unattended is the default and must stay a fresh draw, so this
        pins the other direction rather than only the presence."""
        from redactor import agent, run

        seen = {}

        def fake_erase(url, **kw):
            seen["rng"] = kw.get("rng")

        monkeypatch.setattr(agent, "erase_page", fake_erase)
        monkeypatch.setattr(run.rank, "discover", lambda *a, **k: "conn")
        monkeypatch.setattr(run.agent, "next_job", lambda *a, **k: (
            "page", [type("J", (), {"url": "u", "section": ""})()]))
        monkeypatch.setattr(run.agent, "gallery", lambda *a, **k: [])
        monkeypatch.setattr(run.agent, "forms_in", lambda g: [])
        run.main(["-o", str(tmp_path)])
        assert seen.get("rng", "missing") is None


class TestTheExtractorReachesTheAllowlist:
    """The chain this branch exists for, run end to end.

    Nothing exercised it. Replacing `_article_text` with a function
    returning nothing left all tests green, because every real-browser
    `dom.read` call passed `body_only=False`, which never consults `off`,
    and the one `body_only=True` test used a fake whose markup the
    extractor declines by construction.
    """

    @pytest.mark.allow_subprocess   # the extractor runs against a real layout
    def test_a_furniture_node_inside_the_article_is_dropped(self, tmp_path):
        from redactor import dom

        prose = ("Daphne Townsend would make her Christmas pudding every "
                 "autumn and hang it in the pantry until the following "
                 "winter, when the whole family came to eat it together "
                 "beside the fire with a little drop of stout poured over.")
        page = tmp_path / "p.html"
        page.write_text(
            f"<!doctype html><html><body><article>"
            f"<div class='toolbar'><span>Sharpen</span></div>"
            f"<p>{prose}</p></article></body></html>")

        body = dom._article_text(page.read_text())
        assert body, "the extractor declined, so the allowlist is not tested"
        assert "Sharpen" not in body, "the extractor kept the toolbar"

        got = dom.read(f"file://{page}", tmp_path / "p.png", body_only=True)
        assert got is not None, "the page did not read at all"
        texts = [w.text for w in got.words]
        assert "pudding" in texts, f"the prose did not survive: {texts}"
        assert "Sharpen" not in texts, "the allowlist did not run"

    def test_the_window_property_is_read_from_the_module(self):
        """Two tests wrote the JS literal by hand, so renaming the global
        in production left both green while the read broke."""
        from redactor import dom

        assert "__redactorRead" in dom.SET_ARTICLE_TEXT
        assert "__redactorRead" in dom.EXTRACT


class TestTheGateRunsAfterTheGrouping:
    """A dropped token must not fabricate a line break.

    `normalize_ok` ran one line before `_page_lines`, which measures the gap
    to the previous surviving box. So a dropped token's own width was
    charged to its neighbours and read as a column. One row of 28 words came
    back as three lines because a four-digit year left a 40px hole and a
    hyphenated numeral an 82px one. Grouping first took one Wikipedia read
    from 19 line ids to 11 and its tanka space from 828 to 2,467.
    """

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
    def test_furniture_between_kept_words_breaks_the_run(self, tmp_path):
        """Furniture goes before the grouping, so it leaves no refusal.

        Breaking the id on the pool gate alone covered the numerals and
        left this: a one-glyph button label between two kept words sat in
        one run with them, so `_halo` took the bounding box of both and
        the chip carried the label. Rendered, the poem read "water and"
        and the image read "water x and".
        """
        from redactor import dom

        page = tmp_path / "f.html"
        page.write_text(
            "<!doctype html><html><head><style>body{font:16px Georgia}"
            "button{font:inherit;padding:0;margin:0;border:0;background:none}"
            "</style></head><body><article><p>a quiet water "
            "<button>x</button> and salt on the sill</p></article></body>"
            "</html>")
        got = dom.read(f"file://{page}", tmp_path / "f.png", body_only=True)
        assert got is not None, "the fixture page did not read at all"
        at = {w.text: w for w in got.words}
        for want in ("water", "and"):
            assert want in at, f"{want!r} did not survive the read"
        assert "x" not in at, "the button label reached the pool"
        assert [o.text for o in got.obstacles] == ["x"], \
            f"the label was not carried as an obstacle: {got.obstacles}"
        # An obstacle's id must match no page line, so appending them to
        # the word list cannot let `_runs` join one to a kept word that
        # happens to sit beside it in the index.
        assert not ({o.line for o in got.obstacles}
                    & {w.line for w in got.words})
        # Narrow enough that the gap alone does not break the line, which
        # is what made this invisible to the numeral fixture.
        gap = at["and"].left - (at["water"].left + at["water"].width)
        assert gap < at["water"].height, (
            f"gap {gap} already exceeds the line threshold, so this would "
            f"pass without any refusal rule")
        assert at["water"].line != at["and"].line

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
    def test_a_dropped_numeral_does_not_split_its_row(self, tmp_path):
        from redactor import dom

        prose = ("The keeper walked the long stone wall in 1965 and counted "
                 "every lantern he had lit that evening, thinking of the "
                 "52-year-old recipe and the boats that never came back "
                 "home again before the tide turned and the gulls went "
                 "inland ahead of the weather that was coming in.")
        page = tmp_path / "p.html"
        page.write_text(f"<!doctype html><html><body><article><p>{prose}"
                        f"</p></article></body></html>")
        got = dom.read(f"file://{page}", tmp_path / "p.png", body_only=False)
        assert got is not None, "the fixture page did not read at all"
        at = {w.text: w for w in got.words}
        assert "1965" not in at and "52-year-old" not in at, \
            "the gate did not run, so this proves nothing about its order"
        assert "in" in at and "and" in at, "the fixture lost its prose"

        # The grouping half: every word on a visual row shares the base id
        # that `_page_lines` assigned. A hole read as a column would give
        # the words after it a different base, which is the bug.
        rows: dict[int, set[str]] = {}
        for w in got.words:
            rows.setdefault(w.top, set()).add(w.line.split(".")[0])
        assert rows, "no words were positioned"
        for top, bases in rows.items():
            assert len(bases) == 1, (
                f"row at y={top} split into {len(bases)} groups around a "
                f"dropped token")
        # Two rows, so this is not passing because everything landed on one
        # line regardless.
        assert len(rows) > 1
        # And the refusal half: the id does break at the dropped token,
        # because its ink is still on the page and a run across it would
        # restore the numeral into the render.
        #
        # Positional, not keyed by text. `and` occurs four times in this
        # prose, so a dict lookup picked an arbitrary one on another row
        # and the assertion passed under a build with no break at all.
        texts = [w.text for w in got.words]
        i = texts.index("wall")
        assert texts[i + 1:i + 3] == ["in", "and"], \
            f"the numeral did not drop out of this span: {texts[i:i + 4]}"
        assert got.words[i + 1].line != got.words[i + 2].line, \
            "a run may span the dropped numeral"
        # The pair before it is unbroken, so the break is the refusal
        # rather than every word getting its own id.
        assert got.words[i].line == got.words[i + 1].line


class TestDigitsNeverReachThePool:
    """A token holding a digit is not countable, so it is not poem material.

    `prosody` strips all but letters before the CMU lookup, so a digit is
    worth nothing: "2026" counted zero and "52-year-old" counted two. A
    published tanka's second line read "grandmother's 52-year-old Christmas"
    at a counted seven against a spoken ten.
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

        tokens = ["Christmas", "2026", "52-year-old", "COVID-19", "3D",
                  "[", "2", "]", "(1888", "1949)", "ago", "I", "'s"]
        admitted = [t for t in tokens if normalize_ok(t)]
        # Without this the loop below is vacuous on a gate that refuses
        # everything, which is the hole the docstring above claims to close.
        assert admitted == ["Christmas", "ago", "I", "'s"], admitted
        for token in admitted:
            assert syllables(token) > 0, f"{token!r} admitted, worth 0"

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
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

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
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
                page.evaluate(dom.SET_ARTICLE_TEXT, prose)
                raw = page.evaluate(dom.EXTRACT)
            finally:
                browser.close()
        # EXTRACT reports the allowlist as `off` and the selector list as
        # `chrome`; `_body_words` rules on which to honour. Both are applied
        # here, which is what the read does on a page the filter fits.
        kept, why, _ = dom._body_words(raw, allowlisted=True)
        kept = [w["t"] for w in kept]
        assert why == "", why
        assert "pudding" in kept, "the prose was dropped with the furniture"
        for word in ("Share", "Save"):
            assert word not in kept, (
                f"{word!r} survived as body text, so a share row reads as prose")

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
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
        # The refusal is now said rather than inferred. Reading it off the
        # words could not work: an unset allowlist leaves every `off` False,
        # which is indistinguishable from an allowlist that kept everything,
        # so this assertion held under both and tested neither.
        assert not any(w.get("off") for w in raw), \
            "the allowlist was set, so this is not the refused case"
        kept, why, rescued = dom._body_words(raw, allowlisted=False)
        assert "Neysa" in [w["t"] for w in kept], \
            "a page the extractor refused lost its words"
        assert "selectors alone" in why, why
        assert not rescued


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
        words, why, _ = dom._body_words(self._pool(80, 20), allowlisted=True)
        assert len(words) == 80
        assert why == "", why

    def test_an_allowlist_that_matches_nothing_is_refused(self):
        words, why, _ = dom._body_words(self._pool(0, 100), allowlisted=True)
        assert len(words) == 100, "the page was emptied by its own filter"
        assert "0 of 100" in why
        assert "selectors alone" in why, why

    def test_the_fallback_says_so(self):
        """Silence here would mean furniture in a poem with nothing in the log
        to explain where it came from."""
        words, why, _ = dom._body_words(self._pool(5, 95), allowlisted=True)
        assert len(words) == 100
        assert why, "the coarse filter was used with no note"

    def test_the_threshold_is_the_only_thing_deciding(self):
        n = 100
        edge = int(dom.KEEP_AT_LEAST * n)
        assert dom._body_words(self._pool(edge, n - edge), allowlisted=True)[1] == ""
        assert dom._body_words(self._pool(edge - 1, n - edge + 1), allowlisted=True)[1] != ""

    def test_a_page_the_selectors_emptied_is_rescued(self):
        """Kept and flagged, rather than dropped.

        A page where every word matched the furniture filter is more often
        the filter over-reaching than a page with no body: CHROME carries
        substring matchers, and a content wrapper named for one of them
        swallows the page. The words come back unverified, which is what
        puts the consent phrases in front of them.
        """
        raw = [{"t": "a", "chrome": True, "off": True}] * 5
        words, why, rescued = dom._body_words(raw, allowlisted=True)
        assert len(words) == 5
        assert rescued
        assert why == "", why

    def test_nothing_in_means_nothing_out(self):
        assert dom._body_words([], allowlisted=True) == ([], "", False)
