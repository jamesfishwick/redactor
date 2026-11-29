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


class TestSectionIsDrawn:
    """A long page offers many sections, and the maximum is not a choice."""

    def _page(self):
        # Three sections: one huge, two ordinary, plus one below the floor.
        pool = []
        for sec, n in ((0, 4000), (1, 300), (2, 300), (3, 10)):
            pool += [{"t": f"w{sec}", "chrome": False, "sec": sec}
                     for _ in range(n)]
        return pool

    def test_the_longest_does_not_win_every_time(self):
        import random

        from redactor import dom
        seen = set()
        for seed in range(40):
            got = dom._a_section(self._page(), random.Random(seed))
            seen.add(got[0]["sec"])
        assert len(seen) > 1, "every draw returned the same section"

    def test_a_section_under_the_floor_is_never_drawn_alone(self):
        import random

        from redactor import dom
        for seed in range(40):
            got = dom._a_section(self._page(), random.Random(seed))
            assert got[0]["sec"] != 3

    def test_weight_is_capped_where_the_enumerator_stops(self):
        # Without the cap a section far past the limit would take nearly
        # every draw, and the words past it are truncated anyway.
        import random

        from redactor import dom
        pool = [{"t": "a", "chrome": False, "sec": 0}
                for _ in range(dom.SECTION_CAP * 50)]
        pool += [{"t": "b", "chrome": False, "sec": 1} for _ in range(5000)]
        drawn = {dom._a_section(pool, random.Random(s))[0]["sec"]
                 for s in range(40)}
        assert 1 in drawn

    def test_a_short_page_is_left_whole(self):
        from redactor import dom
        pool = [{"t": "a", "chrome": False, "sec": 0} for _ in range(50)]
        assert len(dom._a_section(pool)) == 50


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
        assert prosody.violations(["zxqv"]) is None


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
    """Filtering away every word means the heuristic missed."""

    def test_an_all_chrome_page_is_kept_rather_than_dropped(self):
        from redactor import dom
        raw = [{"t": f"w{i}", "chrome": True, "sec": 0} for i in range(40)]
        kept, rescued, named = dom._choose(raw, True, "")
        assert len(kept) == 40
        assert rescued, "the caller must be told these are unverified"
        assert named is False, "no section was asked for"

    def test_furniture_is_still_dropped_when_something_remains(self):
        from redactor import dom
        raw = ([{"t": "nav", "chrome": True, "sec": 0}]
               + [{"t": f"w{i}", "chrome": False, "sec": 0} for i in range(5)])
        kept, rescued, _ = dom._choose(raw, True, "")
        assert [w["t"] for w in kept] == ["w0", "w1", "w2", "w3", "w4"]
        assert not rescued

    def test_an_empty_read_is_still_empty(self):
        from redactor import dom
        assert dom._choose([], True, "") == ([], False, False)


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
        w, shot = got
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

    def test_a_different_title_is_published_against_the_url_asked_for(
            self, monkeypatch, tmp_path):
        # A title comparison stood here and refused this. Steel is asked for
        # the url `publish` records, so whatever that url serves Steel's
        # machines is an honest answer for it, and a reader following the
        # source link gets the same thing. Refusing it cost a correct
        # 900-word read whose local shell had rendered "Loading...".
        from redactor import dom

        def steel(png):
            return dom.Read(words(300, "s"), str(png), "Elsewhere", [])

        got, said = self._run(monkeypatch, tmp_path, words(50, "d"), steel,
                              least=100)
        assert got is not None and len(got[0]) == 300
        assert not any("refused" in m for m in said)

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

            def evaluate(self, script):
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

    def _read(self, monkeypatch, tmp_path, raw, title="A page"):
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
        got = dom.read("https://e.com/p", tmp_path / "p.png",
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


APPEAL_TEXT = "subscribe to continue reading"
APPEAL = APPEAL_TEXT.split()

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
        others = [p for p in (*dom.CHALLENGE, *dom.CONSENT, *dom.WALL)
                  if p != phrase]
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
        # A long page draws one section, so the two numbers differ and the
        # line cannot report one of them twice. With both the same, calling
        # the matched pool the kept words was free to reinstate.
        raw = [{"t": f"w{i}", "x": 10, "y": i * 20, "w": 40, "h": 12,
                "chrome": True, "tag": "P", "sec": i // 200}
               for i in range(400)]
        probe = TestReadReportsItsVerdict()
        got, _, said = probe._read(monkeypatch, tmp_path, raw)
        assert got is not None
        assert len(got.words) < len(raw), "a section has to have been drawn"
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


WALL_SAMPLES = {
    "sign in to continue reading":
        "Sign in to continue reading this article",
    "sign in to keep reading":
        "Sign in to keep reading the rest of the story",
    "log in to continue reading":
        "Log in to continue reading the rest of this story",
    "subscribe to continue reading":
        "Subscribe to continue reading We hope you enjoyed your free article",
    "this article is for subscribers":
        "This article is for subscribers only",
    "you have reached your article limit":
        "You have reached your article limit for this month",
    "create a free account to continue reading":
        "Create a free account to continue reading",
}


class TestAPaywallIsNotThePageEither:
    """The guard the title comparison was standing in for.

    A paywall or a sign-in page answers with words that are not the page,
    which is what CHALLENGE already judges. Identity was the wrong question:
    Steel is asked for the url `publish` records, so a different edition of
    that url is an honest answer. Whether the words are the article is the
    question that was going unasked.
    """

    @pytest.mark.parametrize("phrase,page", sorted(WALL_SAMPLES.items()))
    def test_a_wall_phrase_catches_the_page_that_says_it(self, phrase, page):
        assert dom.is_wall(page.split()), phrase

    @pytest.mark.parametrize("phrase,page", sorted(WALL_SAMPLES.items()))
    def test_a_wall_is_not_a_challenge(self, phrase, page):
        # What separates them is what the finding costs. A challenge stops
        # every reader, and a wall stops one read.
        assert not dom.is_challenge(page.split(), consent=True), phrase

    def test_no_wall_phrase_is_added_without_a_page(self):
        assert set(dom.WALL) == set(WALL_SAMPLES)

    @pytest.mark.parametrize("phrase,page", sorted(WALL_SAMPLES.items()))
    def test_a_page_demonstrates_only_its_own_wall_phrase(self, phrase, page):
        others = [p for p in (*dom.CHALLENGE, *dom.CONSENT, *dom.WALL)
                  if p != phrase]
        text = " ".join(page.split()).lower()
        assert phrase in text
        assert [p for p in others if p in text] == []

    @pytest.mark.parametrize("opening", [
        # Each was refused by a shorter form of one of these phrases. A
        # tutorial telling its reader to sign in is the kind of page this
        # erases, so the reading verb is what keeps the phrases apart from
        # prose.
        "You'll need to sign in to continue, and then pick a workspace",
        "Subscribe to read our weekly newsletter about letterpress",
        "The library will sign in to continue its membership this year",
        "He had reached his limit and said so plainly to everyone there",
        "The article is for anyone who has ever set type by hand",
    ])
    def test_prose_the_wall_list_leaves_alone(self, opening):
        assert not dom.is_wall(opening.split())

    def test_an_appeal_below_the_fold_keeps_the_article(self):
        # The window is the whole argument for the list: a long free
        # article carrying a subscribe appeal in its footer is the article.
        assert not dom.is_wall(["word"] * 100 + APPEAL)

    def test_the_same_appeal_at_the_top_is_a_wall(self):
        assert dom.is_wall(APPEAL + ["word"] * 100)


class TestASectionAskedForByNameIsNotSubstituted:
    """Steel answering a different question must not win on word count."""

    def _run(self, monkeypatch, tmp_path, steel_found, section="§ 107"):
        from redactor import source
        shots = []

        def fake_read(url, png, **kw):
            verdict = kw.get("verdict")
            if kw.get("html") is not None:
                if verdict is not None:
                    verdict.named = steel_found
                return dom.Read(words(300, "s"), str(png), "T", [])
            if verdict is not None:
                verdict.named = True
            return dom.Read(words(50, "d"), str(png), "T", [])

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: "<html>x")
        monkeypatch.setattr(source, "screenshot",
                            lambda url, png, **k: shots.append(png) or png)
        monkeypatch.setattr(source, "page_html", lambda url: None)
        monkeypatch.setattr(source, "from_image", lambda png, **k: [])
        said = []
        got = dom.read_page("u", tmp_path / "p.png", least=100,
                            section=section, log=said.append)
        return got, said

    def test_a_section_absent_from_steels_markup_is_dropped(
            self, monkeypatch, tmp_path):
        # `_choose` draws some other section when the heading is missing,
        # and 300 unrelated words then beat a correct narrow read of 50.
        # The titles match here, which is why a title comparison never saw
        # this: it is the same page.
        got, said = self._run(monkeypatch, tmp_path, steel_found=False)
        assert got is None or len(got[0]) == 50
        assert any("different question" in m for m in said)

    def test_a_section_steel_did_find_is_taken(self, monkeypatch, tmp_path):
        got, said = self._run(monkeypatch, tmp_path, steel_found=True)
        assert got is not None and len(got[0]) == 300
        assert not any("different question" in m for m in said)

    def test_with_no_section_asked_for_the_guard_is_silent(
            self, monkeypatch, tmp_path):
        got, _ = self._run(monkeypatch, tmp_path, steel_found=False,
                           section="")
        assert got is not None and len(got[0]) == 300


class TestReadReportsWhetherItFoundTheSection:
    """The real `read`, because the stub above sets `named` itself.

    Measured: with `_choose` made to stop reporting a found section, and
    with `read` made to stop recording it, the whole suite stayed green.
    The section tests drive a stubbed reader, so they can only imitate the
    signal they depend on. Same gap as the refusal verdict had.
    """

    def _read(self, monkeypatch, tmp_path, texts, section):
        probe = TestReadReportsItsVerdict()
        raw = raw_words(texts)
        import sys
        import types

        written = []
        pw = probe._fake_playwright(raw, "A page", written)
        api = types.ModuleType("playwright.sync_api")
        api.sync_playwright = pw
        pkg = types.ModuleType("playwright")
        pkg.sync_api = api
        monkeypatch.setitem(sys.modules, "playwright", pkg)
        monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
        verdict = dom.Verdict()
        got = dom.read("https://e.com/p", tmp_path / "p.png",
                       section=section, verdict=verdict)
        return got, verdict

    STATUTE = ("§ 107 Limitations on exclusive rights Fair use "
               "Notwithstanding the provisions of sections 106 and 106A the "
               "fair use of a copyrighted work is not an infringement")

    def test_a_heading_that_is_there_is_reported_found(
            self, monkeypatch, tmp_path):
        got, verdict = self._read(monkeypatch, tmp_path,
                                  self.STATUTE.split(), "§ 107")
        assert got is not None
        assert verdict.named is True

    def test_a_heading_that_is_absent_is_reported_missing(
            self, monkeypatch, tmp_path):
        # A section is drawn instead, so the read succeeds and answers a
        # different question. That is exactly what the caller has to know.
        got, verdict = self._read(monkeypatch, tmp_path,
                                  self.STATUTE.split(), "§ 512")
        assert got is not None
        assert verdict.named is False

    def test_asking_for_no_section_reports_missing(
            self, monkeypatch, tmp_path):
        got, verdict = self._read(monkeypatch, tmp_path,
                                  self.STATUTE.split(), "")
        assert got is not None
        assert verdict.named is False


class TestAWallLeavesTheFallbacksTheirTurn:
    """A wall stops the read that found it. A challenge stops the page.

    Measured before they were told apart: a twelve-word gate shell was
    refused as the wrong page and Steel, which had the article behind it,
    was never asked. The reasoning that licenses stopping every reader was
    measured on a bot challenge, where the same interstitial came back
    through a residential proxy. A paywall is not that.
    """

    def _run(self, monkeypatch, tmp_path, dom_walled, ocr_words):
        from redactor import source
        asked, shots = [], []

        def fake_read(url, png, **kw):
            verdict = kw.get("verdict")
            if kw.get("html") is None and verdict is not None:
                verdict.walled = dom_walled

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel",
                            lambda url, log=None: asked.append(url))
        monkeypatch.setattr(source, "screenshot",
                            lambda url, png, **k: shots.append(png) or png)
        monkeypatch.setattr(source, "page_html", lambda url: None)
        monkeypatch.setattr(source, "from_image", lambda png, **k: ocr_words)
        got = dom.read_page("u", tmp_path / "p.png", least=120)
        return got, asked, shots

    def test_a_walled_dom_read_still_reaches_steel_and_ocr(
            self, monkeypatch, tmp_path):
        got, asked, shots = self._run(monkeypatch, tmp_path, dom_walled=True,
                                      ocr_words=words(300, "o"))
        assert asked == ["u"], "steel may be able to pay its way in"
        assert shots, "and OCR gets its turn too"
        assert got is not None and len(got[0]) == 300

    def test_a_wall_in_the_ocr_words_is_the_end_of_it(
            self, monkeypatch, tmp_path):
        # OCR is the last reader, so there is nothing left to fall back to
        # and the appeal would be the poem.
        wall = [Word(t) for t in
                ("Subscribe to continue reading " * 40).split()]
        got, _, _ = self._run(monkeypatch, tmp_path, dom_walled=False,
                              ocr_words=wall)
        assert got is None

    def test_a_challenge_still_stops_everything(self, readers, tmp_path,
                                                monkeypatch):
        asked = []
        monkeypatch.setattr(dom, "via_steel",
                            lambda url, log=None: asked.append(url))
        readers["dom"] = None
        readers["refused"] = True
        readers["ocr"] = [Word(t) for t in BODY * 30]
        assert dom.read_page("u", tmp_path / "p.png", least=120) is None
        assert asked == []


class TestReadTellsAWallFromAChallenge:
    """The real `read`, because the two verdicts are decided there.

    Measured: with `read` made to record a wall as a refusal, and again
    with the wall dropped from the condition that ends the read, the whole
    suite stayed green. The tests that cover the consequence set the
    verdict themselves, so they can only imitate the decision they depend
    on. Fifth time on this branch.
    """

    def _read(self, monkeypatch, tmp_path, texts):
        probe = TestReadReportsItsVerdict()
        return probe._read(monkeypatch, tmp_path, raw_words(texts))

    def test_a_wall_is_recorded_as_a_wall_and_ends_the_read(
            self, monkeypatch, tmp_path):
        got, verdict, said = self._read(monkeypatch, tmp_path,
                                        APPEAL + ["word"] * 40)
        assert got is None, "a wall is not an article"
        assert verdict.walled is True
        assert verdict.refused is False, \
            "a refusal would stop Steel, which may be able to pay its way in"
        assert any("wall standing in" in m for m in said)

    def test_a_challenge_is_recorded_as_a_refusal(
            self, monkeypatch, tmp_path):
        got, verdict, said = self._read(monkeypatch, tmp_path, INTERSTITIAL)
        assert got is None
        assert verdict.refused is True
        assert verdict.walled is False
        assert any("the wrong page" in m for m in said)

    def test_an_article_is_neither(self, monkeypatch, tmp_path):
        got, verdict, _ = self._read(monkeypatch, tmp_path, BODY)
        assert got is not None
        assert verdict.refused is False and verdict.walled is False


def sectioned(parts):
    """Raw words carrying a heading index, the way `EXTRACT` reports them."""
    out = []
    for sec, text in enumerate(parts):
        for word in text.split():
            out.append({"t": word, "x": 10, "y": 20 * len(out), "w": 40,
                        "h": 12, "chrome": False, "tag": "P", "sec": sec})
    return out


class TestASectionIsFoundByItsHeadingOnly:
    """A passing mention is not the section.

    Measured before this: with "§ 107" appearing only inside § 512 as a
    cross-reference, `_choose` reported the section found and handed back a
    slice starting in the middle of that sentence.
    """

    def test_a_cross_reference_does_not_answer_for_the_heading(self):
        raw = sectioned(["§ 512 Limitations on liability",
                         "the court cited § 107 in passing and moved on"])
        kept, _, named = dom._choose(raw, True, "§ 107")
        assert named is False
        assert "cited" not in [w["t"] for w in kept[:2]]

    def test_the_heading_itself_does_answer(self):
        raw = sectioned(["§ 512 Limitations on liability",
                         "§ 107 Fair use of a copyrighted work"])
        kept, _, named = dom._choose(raw, True, "§ 107")
        assert named is True
        assert [w["t"] for w in kept[:2]] == ["§", "107"]

    def test_a_mention_before_the_heading_does_not_block_it(self):
        # A page may cite a section before it reaches it.
        raw = sectioned(["the court cited § 107 in passing",
                         "§ 107 Fair use of a copyrighted work"])
        kept, _, named = dom._choose(raw, True, "§ 107")
        assert named is True
        assert [w["t"] for w in kept[:2]] == ["§", "107"]


class TestTheDomsOwnSubstitutionIsCaughtToo:
    """The rule Steel's read is held to, on the reader that runs first.

    Steel only runs when the DOM read was thin, so a fat substituted DOM
    read is the one case the Steel guard structurally cannot see. Measured
    before this: 500 words of some other section published, no log line.
    """

    def _run(self, monkeypatch, tmp_path, steel_found, dom_words=500):
        from redactor import source
        asked, shots = [], []

        def fake_read(url, png, **kw):
            verdict = kw.get("verdict")
            if kw.get("html") is not None:
                if verdict is not None:
                    verdict.named = steel_found
                return (dom.Read(words(300, "s"), str(png), "T", [])
                        if steel_found else None)
            if verdict is not None:
                verdict.named = False
            return dom.Read(words(dom_words, "d"), str(png), "T", [])

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel",
                            lambda url, log=None: asked.append(url) or "<html>")
        monkeypatch.setattr(source, "screenshot",
                            lambda url, png, **k: shots.append(png) or png)
        monkeypatch.setattr(source, "page_html", lambda url: None)
        monkeypatch.setattr(source, "from_image", lambda png, **k: words(900, "o"))
        said = []
        got = dom.read_page("u", tmp_path / "p.png", least=120,
                            section="§ 107", log=said.append)
        return got, asked, shots, said

    def test_a_fat_substituted_dom_read_is_set_aside(self, monkeypatch,
                                                     tmp_path):
        got, asked, _, said = self._run(monkeypatch, tmp_path,
                                        steel_found=True)
        assert asked == ["u"], "the DOM answered a different question"
        assert got is not None and len(got[0]) == 300, "steel found it"
        assert any("different question" in m for m in said)

    def test_with_nobody_finding_it_nothing_is_published(self, monkeypatch,
                                                         tmp_path):
        got, _, shots, _ = self._run(monkeypatch, tmp_path, steel_found=False)
        assert got is None, "a section nobody has is not 500 other words"
        assert shots == [], "and OCR cannot answer a section request"

    def test_ocr_is_not_asked_for_a_section(self, monkeypatch, tmp_path):
        got, _, shots, said = self._run(monkeypatch, tmp_path,
                                        steel_found=False, dom_words=50)
        assert got is None
        assert shots == []
        assert any("reads whole" in m for m in said)
