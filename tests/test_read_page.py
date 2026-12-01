"""The shared page read, and the pairing it has to preserve.

`read_page` hands back words and the image those words are positioned
against. Both readers go through one browser at one scale now, and both
fill the pair together, so the two cannot come apart. These pin that,
and pin what each reader is allowed to undo.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import pytest

from redactor import dom
from redactor.source import Word


def words(n: int, tag: str = "w"):
    return [Word(f"{tag}{i}", left=10, top=i * 20, width=40, height=12)
            for i in range(n)]


@pytest.fixture
def readers(monkeypatch, tmp_path):
    """Both readers stubbed, each returning a count the test chooses."""
    state = {"dom": None, "steel": None, "refused": False}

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
    # Without this the suite reaches the live gateway: `read_page` calls
    # `via_steel` on any thin read, and four of these tests did exactly that,
    # passing only because the gateway refuses callers outside a Sprite.
    monkeypatch.setattr(dom, "via_steel", lambda url, log=None: state["steel"])
    for var in ("REDACTOR_CONNECTION", "REDACTOR_STEEL_CONNECTION",
                "REDACTOR_OPENROUTER_CONNECTION"):
        monkeypatch.delenv(var, raising=False)
    return state


class TestReadPage:
    def test_a_good_dom_read_is_taken_as_it_stands(self, readers, tmp_path):
        readers["dom"] = words(200, "d")
        got, shot = dom.read_page("u", tmp_path / "p.png", least=120)
        assert next(w.text for w in got) == "d0"
        assert shot == tmp_path / "p.png"

    def test_a_thin_read_with_no_fallback_is_refused(self, readers,
                                                     tmp_path):
        # The DOM read is under `least` and Steel answers with nothing, so
        # there is no second opinion to take. Returning the thin read would
        # publish a page nobody judged worth erasing.
        readers["dom"] = words(50, "d")
        assert dom.read_page("u", tmp_path / "p.png", least=120) is None

    def test_a_thin_page_passes_when_the_caller_allows_it(self, readers,
                                                           tmp_path):
        readers["dom"] = words(50, "d")
        got, shot = dom.read_page("u", tmp_path / "p.png", least=20)
        assert len(got) == 50
        assert shot == tmp_path / "p.png"

    def test_neither_reader_answering_is_not_an_erasure(self, readers,
                                                        tmp_path):
        readers["dom"] = None
        assert dom.read_page("u", tmp_path / "p.png", least=20) is None



class TestTheLineBoxComesBackFromTheBrowser:
    """`_bands` needs the line box, and only the browser knows it.

    A word's own box is its glyphs. The line box is what decides where the
    next line starts, and clustering word tops cannot recover it: a 19px
    box on a 20px pitch leaves a 1px gap, which the old slack of 2 merged.
    """

    def test_read_carries_the_line_box_onto_every_word(self, monkeypatch,
                                                       tmp_path):
        probe = TestReadReportsItsVerdict()
        raw = raw_words(["alpha", "beta", "gamma"], line_height=19, pitch=20)
        got, _, _ = probe._read(monkeypatch, tmp_path, raw)
        assert got is not None
        assert [w.line_height for w in got.words] == [19, 19, 19]
        # Rebased by the clip exactly as `top` is, or the two disagree.
        assert [w.line_top - w.top for w in got.words] == [0, 0, 0]

    def test_a_reader_with_no_browser_reports_no_line_box(self, monkeypatch,
                                                          tmp_path):
        probe = TestReadReportsItsVerdict()
        got, _, _ = probe._read(monkeypatch, tmp_path,
                                raw_words(["alpha", "beta"]))
        assert got is not None
        assert [w.line_height for w in got.words] == [0, 0]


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
        # Over SECTION_CAP in total, because that is the only size that
        # draws now: under it the enumerator reads the whole pool and there
        # is nothing to sample. Three sections above the floor, one huge,
        # plus one below it.
        from redactor import dom
        pool = []
        for sec, n in ((0, dom.SECTION_CAP), (1, 300), (2, 300), (3, 10)):
            pool += [{"t": f"w{sec}", "chrome": False, "sec": sec}
                     for _ in range(n)]
        assert len(pool) >= dom.SECTION_CAP, "the fixture would not draw"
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
        # Not None, which is reserved for an absent parser and tells the
        # caller to fall back to the cheap stress check. A line that raised
        # has to cost its candidate instead, which is what this test's name
        # claims and what the assertion used to contradict.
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
        from redactor import dom

        def fake_read(url, png, **kw):
            if kw.get("html") is not None:
                return steel_read(png)
            return (dom.Read(dom_words, str(png), "DOM title", [])
                    if dom_words else None)

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: "<html>x")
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
CONSENT_TEXT = ("We and our 1,438 partners store and access personal data on "
             "your device Manage options Accept all cookies to continue")
CONSENT_WORDS = CONSENT_TEXT.split()

BODY_TEXT = ("Call me Ishmael some years ago never mind how long precisely")
BODY = BODY_TEXT.split()

INTERSTITIAL_TEXT = ("Just a moment Verifying you are human This may take a "
                     "few seconds")
INTERSTITIAL = INTERSTITIAL_TEXT.split()


class TestARefusalIsReportedNotSwallowed:
    """A refusal and an empty read both arrive at the caller as None.

    Measured before the verdict existed: the DOM refused a 198-word
    consent wall, the reader after it read the same page, and `read_page`
    published it. The refusal had nowhere to go. Which reader runs next
    has changed since, and the log line is what still tells the two
    outcomes apart.
    """

    def test_the_log_tells_a_refusal_from_a_thin_read(self, readers, tmp_path):
        readers["dom"] = None
        readers["refused"] = True
        said = []
        dom.read_page("u", tmp_path / "p.png", least=120, log=said.append)
        assert any("refused the page" in m for m in said)
        assert not any("gave 0 words" in m for m in said)


class TestARefusalIsAboutThePageNotTheDraw:
    """`refused` was decided on whatever section `_choose` drew.

    `walled` was too until the wall guard moved to the whole document.
    The expensive verdict stayed behind, and a refusal stops every reader,
    so the asymmetry ran the wrong way.

    Measured on the fixture below: the draw found the challenge wording on
    0 of 40 seeds, because `_a_section` has a 150-word floor and the
    section carrying it holds eight words. So `read` came back unrefused
    and `read_page` handed the url to Steel, which is the one thing a
    challenge is supposed to prevent.

    The two explanatory sections are long enough to put the page over
    `SECTION_CAP`, which is the size that draws at all: under the cap the
    whole pool is read and this difference cannot arise.
    """

    def _page(self):
        def part(text, sec):
            return [{"t": t, "x": 10, "y": i * 20, "w": 40, "h": 12,
                     "chrome": False, "tag": "P", "sec": sec}
                    for i, t in enumerate(text.split())]
        # The wording sits in a short section, the way a block page puts
        # its headline above two long explanatory ones.
        long_ = (dom.SECTION_CAP // 2) // 13 + 1
        return (part("Sorry you have been blocked from this website", 0)
                + part("Why have I been stopped here and what the operator "
                       "can do about it " * long_, 1)
                + part("You can email the site owner to let them know you "
                       "were prevented from reading " * long_, 2))

    def test_the_draw_cannot_reach_the_wording(self):
        # The premise. Without it the test below passes on a page where
        # every draw happens to carry the challenge.
        import random
        raw = self._page()
        drawn = set()
        for seed in range(20):
            kept, rescued, _ = dom._choose(raw, True, "", random.Random(seed))
            drawn.add(dom.is_challenge([w["t"] for w in kept],
                                       consent=rescued))
        assert drawn == {False}, (
            "the draw reaches the wording here, so this fixture cannot "
            "show the difference")

    def test_every_draw_still_refuses_the_page(self, monkeypatch, tmp_path):
        import random
        probe = TestReadReportsItsVerdict()
        raw = self._page()
        for seed in range(8):
            _, verdict, _ = probe._read(monkeypatch, tmp_path, raw,
                                        rng=random.Random(seed))
            assert verdict.refused, (
                f"seed {seed} drew a section with no challenge wording in "
                f"it and the page went unrefused")


class TestAChallengeOutranksAWall:
    """A page can say both things at once, and the two cost differently.

    A wall leaves the reader after it its turn, because Steel fetches from
    its own machines and may pay its way in. A challenge stops the page,
    because the site has declined automated access and asking again from
    somewhere else is a way around that.

    A JavaScript-gated paywall says both. Every other fixture here says
    one, so nothing pinned which verdict wins. Measured: demoting the
    refusal to a wall on such a page passed all 336 tests and sent the url
    to Steel.
    """

    BOTH = ("Please", "enable", "JavaScript", "and", "cookies", "to",
            "continue", "Subscribe", "to", "continue", "reading", "this",
            "article", "and", "support", "our", "journalism")

    def test_a_page_carrying_both_is_refused_and_not_merely_walled(
            self, monkeypatch, tmp_path):
        # The premise. Without it the fixture could carry one signal and
        # the assertion below would hold for the wrong reason.
        assert dom.is_challenge(list(self.BOTH)), "fixture must read challenge"
        assert dom.is_wall(list(self.BOTH)), "and must read wall"

        probe = TestReadReportsItsVerdict()
        got, verdict, _ = probe._read(monkeypatch, tmp_path,
                                      raw_words(self.BOTH))
        assert verdict.refused, (
            "the challenge has to outrank the wall, or the url goes to a "
            "third party after this browser was declined")
        assert got is None


class TestTheWallGuardReadsPastTheFurniture:
    """The window is eighty words and a masthead spends them.

    `EXTRACT` returns the document in reading order with `chrome` as a
    flag rather than a filter, so a page opens with its skip-link, nav and
    cookie bar. Handing that straight to `is_wall` meant the furniture
    used the window up. Measured on a nav of plain words ahead of
    "Subscribe to continue reading": 76 words still finds the wall, 77
    does not. `is_challenge` documents the same failure and is handed the
    filtered words for it.
    """

    GATE = ("Subscribe", "to", "continue", "reading", "this", "article",
            "and", "support", "the", "journalism", "that", "makes", "it")

    def test_a_long_nav_does_not_hide_the_wall(self, monkeypatch, tmp_path):
        probe = TestReadReportsItsVerdict()
        raw = (raw_words(["Menu"] * 100, chrome=True, tag="NAV")
               + raw_words(self.GATE))
        # Without this the fixture never reaches the window at all and the
        # test passes against the bug it is named for.
        assert len(raw) - len(self.GATE) > 80, "nav must outlast the window"
        got, verdict, _ = probe._read(monkeypatch, tmp_path, raw)
        assert verdict.walled, "the wall sits past the nav and still counts"
        assert got is None, "a walled read hands back nothing"

    CHECK = ("Just", "a", "moment", "while", "the", "site", "checks",
             "your", "browser", "before", "you", "can", "continue")

    def test_a_long_nav_does_not_hide_the_challenge(
            self, monkeypatch, tmp_path):
        """The twin of the wall case above, for the refusal.

        The wall had this test and the refusal did not, so judging the
        challenge on unfiltered words passed the whole suite: an
        interstitial behind a long nav came back read, and a poem went out
        built from a page that had declined the read.
        """
        probe = TestReadReportsItsVerdict()
        raw = (raw_words(["Menu"] * 100, chrome=True, tag="NAV")
               + raw_words(self.CHECK))
        assert len(raw) - len(self.CHECK) > 80, "nav must outlast the window"
        assert not dom.is_challenge([w["t"] for w in raw]), \
            "unfiltered, the nav must hide it, or this tests nothing"
        got, verdict, _ = probe._read(monkeypatch, tmp_path, raw)
        assert verdict.refused, "the challenge sits past the nav and counts"
        assert got is None, "a refused read hands back nothing"

    def test_a_page_with_no_challenge_behind_its_nav_still_reads(
            self, monkeypatch, tmp_path):
        # The other side, so "always refused" cannot pass for a fix.
        probe = TestReadReportsItsVerdict()
        body = ("The court weighed the publisher against the archive and "
                "found for neither of them in the end ") * 6
        raw = (raw_words(["Menu"] * 100, chrome=True, tag="NAV")
               + raw_words(body.split()))
        got, verdict, _ = probe._read(monkeypatch, tmp_path, raw)
        assert not verdict.refused
        assert got is not None and got.words

    def test_a_page_with_no_wall_behind_its_nav_still_reads(
            self, monkeypatch, tmp_path):
        # The other side, so "always walled" cannot pass for a fix.
        probe = TestReadReportsItsVerdict()
        body = ("The court weighed the publisher against the archive and "
                "found for neither of them in the end ") * 6
        raw = (raw_words(["Menu"] * 100, chrome=True, tag="NAV")
               + raw_words(body.split()))
        got, verdict, _ = probe._read(monkeypatch, tmp_path, raw)
        assert not verdict.walled
        assert got is not None and got.words


class TestTheDomsOwnSubstitutionIsNotSilent:
    """`read` wrote `named` and `read_page` read it only for Steel.

    A section asked for by name and not found sends `_choose` to draw some
    other section. The DOM's draw happens first and wins on word count, so
    it went out with no log line at all. Steel's was already held to this.
    """

    def test_a_drawn_section_is_set_aside_and_said_so(self, readers,
                                                      tmp_path, monkeypatch):
        asked = []
        monkeypatch.setattr(dom, "via_steel",
                            lambda url, log=None: asked.append(url))

        def fake_read(url, png, **kw):
            verdict = kw.get("verdict")
            if verdict is not None:
                verdict.named = False      # drew a section, did not find it
            return dom.Read(words(400, "d"), str(png), "T", [])

        monkeypatch.setattr(dom, "read", fake_read)
        said = []
        got = dom.read_page("u", tmp_path / "p.png", least=120,
                            section="§ 512", log=said.append)
        assert got is None, "a drawn section answers a different question"
        assert asked == ["u"], "steel may have the section this browser lacks"
        assert any("drew a section" in m for m in said)

    def test_a_found_section_goes_out_untouched(self, readers, tmp_path,
                                                monkeypatch):
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: None)

        def fake_read(url, png, **kw):
            verdict = kw.get("verdict")
            if verdict is not None:
                verdict.named = True
            return dom.Read(words(400, "d"), str(png), "T", [])

        monkeypatch.setattr(dom, "read", fake_read)
        said = []
        got = dom.read_page("u", tmp_path / "p.png", least=120,
                            section="§ 512", log=said.append)
        assert got is not None and len(got[0]) == 400
        assert not any("drew a section" in m for m in said)


class TestConsentWordingOnlyCountsWhenUnverified:
    """`consent=` is the whole difference between the two word lists."""

    def test_a_wall_is_refused_once_the_filter_has_been_bypassed(self):
        assert dom.is_challenge(CONSENT_WORDS, consent=True)

    def test_the_same_wall_clears_the_bare_test(self):
        assert not dom.is_challenge(CONSENT_WORDS)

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


def raw_words(texts, chrome=False, tag="P", line_height=None, pitch=20):
    """Words in the shape `EXTRACT` hands back from the page.

    `line_height` adds the line box the browser reports. Left off, the
    dicts carry no `ly`/`lh` and `read` records a line height of zero,
    which is the shape a reader with no browser to ask produces.
    """
    out = []
    for i, t in enumerate(texts):
        w = {"t": t, "x": 10, "y": i * pitch, "w": 40, "h": 12,
             "chrome": chrome, "tag": tag, "sec": 0}
        if line_height is not None:
            w["ly"], w["lh"] = i * pitch, line_height
        out.append(w)
    return out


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

    def _read(self, monkeypatch, tmp_path, raw, title="A page", rng=None):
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
                       verdict=verdict, log=said.append, rng=rng)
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
        raw = raw_words(CONSENT_WORDS, chrome=True)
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
        assert dom.is_challenge(["lorem"] * 80 + CONSENT_WORDS, consent=True)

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
        dom.read_page("u", tmp_path / "p.png", least=120)
        assert asked == ["u"], "this is the case Steel exists for"


# Earnest prose that the consent list matches. The furniture filter is what
# keeps this safe, so the page has to reach `read` with its words verified.
EARNEST_TEXT = ("The court weighed the legitimate interest of the publisher "
                "against the reader's expectation of privacy and found for "
                "neither side without further argument")
EARNEST = EARNEST_TEXT.split()


class TestTheCaptureLosesWhatTheFilterDropped:
    """Furniture dropped from the words and kept in the screenshot reads
    through the finished erasure. Nothing has a box over a cookie bar, so
    nothing draws a stroke there.

    Measured on one Vice article, in the band where its banner sat: the
    darkest pixel went from 0 to 248, which is paper, and 18 of 30 sampled
    rows carried ink before against none after.
    """

    MARK = "data-redactor-furniture"

    def test_one_script_decides_and_the_other_obeys(self):
        """`EXTRACT` holds the whole rule, including `CONTROL` and
        `socialRow`. A second selector list in `HIDE` agreed about CHROME
        and knew nothing about those two, so a share row and a button label
        kept their pixels and lost their strokes."""
        assert f"setAttribute('{self.MARK}'" in dom.EXTRACT
        assert self.MARK in dom.HIDE
        assert ",".join(dom.FURNITURE) not in dom.HIDE, \
            "HIDE must not carry its own copy of the list"

    def test_hiding_leaves_the_layout_alone(self):
        """`display:none` takes an element out of the flow and moves every
        word below it, and the boxes were measured before this runs."""
        assert "visibility:hidden !important" in dom.HIDE
        # The property, not the word: the comment above it says `display`
        # for the reason it is avoided, and an earlier version of this
        # test failed on its own explanation.
        assert "display:none" not in dom.HIDE
        assert ".style.display" not in dom.HIDE

    def test_a_descendant_cannot_paint_through_the_hide(self):
        """`visibility` inherits, but inheritance only supplies a value
        where the child declares none. A descendant carrying
        `visibility: visible` wins, and `!important` on the ancestor
        cannot reach it."""
        assert f"[{self.MARK}] *" in dom.HIDE

    def test_a_transition_cannot_outlast_the_shutter(self):
        """A `transition` declaration outranks `!important`, so furniture
        with `transition: all .4s` stays painted for the whole screenshot
        while the count says it went."""
        assert "transition:none !important" in dom.HIDE
        assert "animation:none !important" in dom.HIDE

    def test_the_article_itself_is_never_hidden(self):
        """`visibility` inherits, so hiding an ancestor takes the article
        with it."""
        assert "el.contains(marked)" in dom.HIDE
        assert "marked.contains(el)" in dom.HIDE

    def _watched(self, monkeypatch, tmp_path, raw, body_only=True):
        import sys
        import types

        seen = []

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
                if script is dom.EXTRACT:
                    seen.append("extract")
                    return raw
                if script is dom.HIDE:
                    seen.append("hide")
                    return 7
                return None

            def title(self):
                return "A page"

            def screenshot(self, path=None, **kw):
                seen.append("shot")
                Path(path).write_bytes(b"x")

        class B:
            def new_page(self, **kw):
                return Page()

            def close(self):
                pass

        class C:
            def launch(self, **kw):
                return B()

        class PW:
            chromium = C()

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        api = types.ModuleType("playwright.sync_api")
        api.sync_playwright = PW
        pkg = types.ModuleType("playwright")
        pkg.sync_api = api
        monkeypatch.setitem(sys.modules, "playwright", pkg)
        monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
        said = []
        dom.read("https://e.com/p", tmp_path / "p.png", log=said.append,
                 body_only=body_only)
        return seen, said

    def test_the_furniture_goes_before_the_shutter(self, monkeypatch,
                                                   tmp_path):
        """After `EXTRACT`, so the boxes are measured against the page as
        it was laid out, and before the screenshot, which is the point."""
        raw = raw_words(["word"] * 60)
        seen, _ = self._watched(monkeypatch, tmp_path, raw)
        assert seen == ["extract", "hide", "shot"]

    def test_how_much_went_is_logged(self, monkeypatch, tmp_path):
        raw = raw_words(["word"] * 60)
        _, said = self._watched(monkeypatch, tmp_path, raw)
        assert any("hid 7 elements" in line for line in said)

    def test_a_rescued_page_keeps_every_pixel(self, monkeypatch, tmp_path):
        """The rescue keeps every word when the filter matched all of them,
        so hiding what the filter matched hides the poem itself.

        Measured on a page whose whole body sits in one `<form>`: 53 words
        kept, one element hidden, and an 1100x800 capture at minima 255,
        which is blank paper with 53 strokes about to go onto it.
        """
        raw = raw_words(["word"] * 60, chrome=True)
        seen, said = self._watched(monkeypatch, tmp_path, raw)
        assert "hide" not in seen
        assert any("every word matched" in line for line in said), \
            "a skipped hide has to say so, or it reads as a hide of nothing"

    def test_the_container_is_marked_and_not_the_words_own_parent(self):
        """Marking the `<p>` inside a cookie bar hides its words and leaves
        the bar's background standing. Measured: a hidden `P.blurb` under a
        visible `DIV.cookie-bar` still painted a full-width grey band."""
        assert ("parent.closest(CHROME) || parent.closest(CONTROL) || parent"
                in dom.EXTRACT)

    def test_an_ancestor_of_the_article_loses_its_mark(self):
        """`EXTRACT` calls an ancestor furniture by `outside`, and hiding
        one takes the article down with it, because `visibility` inherits
        and the stylesheet reaches descendants on purpose."""
        assert "if (el.contains(marked)) el.removeAttribute(" in dom.HIDE

    def test_the_count_is_taken_after_the_marking(self):
        """Counting before the second loop reports fewer than it hid, and
        the log is the only thing that would surface a hide going wrong."""
        tail = dom.HIDE[dom.HIDE.index("querySelectorAll('*')"):]
        assert "querySelectorAll('[data-redactor-furniture]').length" in tail

    def test_an_unfiltered_read_hides_nothing(self, monkeypatch, tmp_path):
        """`body_only=False` keeps the furniture in the words, so covering
        it is the renderer's job and the capture has to hold it."""
        raw = raw_words(["word"] * 60)
        seen, _ = self._watched(monkeypatch, tmp_path, raw, body_only=False)
        assert "hide" not in seen


# What a reader of the finished capture can still see. Computed visibility
# rather than the inline style, because the whole class of bug here is a
# style that was set and did not take.
PAINTED = r"""() => {
  const out = [];
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let n;
  while ((n = walk.nextNode())) {
    const p = n.parentElement;
    if (!p || !n.data.trim()) continue;
    const s = getComputedStyle(p);
    if (s.visibility === 'visible' && s.display !== 'none') {
      out.push(n.data.trim());
    }
  }
  return out.join(' ');
}"""

# Every box on the page, so a hide that moves the layout is visible as a
# difference. The word boxes were measured before `HIDE` runs.
BOXES = r"""() => [...document.body.querySelectorAll('*')].map((e) => {
  const r = e.getBoundingClientRect();
  return [Math.round(r.x), Math.round(r.y),
          Math.round(r.width), Math.round(r.height)];
})"""


@pytest.mark.allow_subprocess
class TestHideRunsInABrowser:
    """`HIDE` executed, not grepped.

    Every other test of it searches its source text, which cannot see a
    style that is set and does not take. Three shipped bugs had exactly
    that shape: a descendant declaring `visibility: visible`, a `transition`
    outranking `!important`, and a guard whose inversion left both of the
    substrings a test looked for.
    """

    def _after(self, html, hide=True):
        pytest.importorskip("playwright")
        from playwright.sync_api import sync_playwright

        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 900, "height": 600})
                page.set_content(html)
                raw = page.evaluate(dom.EXTRACT)
                before = page.evaluate(BOXES)
                count = page.evaluate(dom.HIDE) if hide else 0
                return {
                    "raw": raw,
                    "count": count,
                    "moved": page.evaluate(BOXES) != before,
                    "painted": page.evaluate(PAINTED),
                }
            finally:
                browser.close()

    BANNER = ("<div class='cookie-bar'><p class='blurb'>"
              "We value your privacy deeply today</p></div>")
    ARTICLE = ("<article data-redactor-article><p>The designers had spent "
               "three years on a game about settlement and the map.</p>"
               "</article>")

    def test_the_article_is_still_painted_afterwards(self):
        """The guard that spares the article's ancestors. Inverting it
        leaves both substrings a grep looks for and blanks the page."""
        got = self._after(f"<body><aside>Sidebar junk</aside>"
                          f"{self.ARTICLE}</body>")
        assert "The designers had spent" in got["painted"]

    def test_the_furniture_is_gone_afterwards(self):
        """A count of what was touched proves nothing. This reads what a
        screenshot would show."""
        got = self._after(f"<body>{self.BANNER}{self.ARTICLE}</body>")
        assert "We value your privacy" not in got["painted"]
        assert "The designers had spent" in got["painted"]

    def test_a_descendant_declaring_visible_still_goes(self):
        """`visibility` inherits, but inheritance only supplies a value
        where the child declares none."""
        got = self._after(
            "<style>.cookie-bar .blurb{visibility:visible}</style>"
            f"<body>{self.BANNER}{self.ARTICLE}</body>")
        assert "We value your privacy" not in got["painted"]

    def test_a_transition_does_not_outlast_the_hide(self):
        """A `transition` declaration outranks `!important`, so the old
        value holds for its duration and the shutter fires inside it."""
        got = self._after(
            "<style>.consent-box{transition:all .4s ease}</style>"
            "<body><div class='consent-box'>Accept all cookies to continue"
            f"</div>{self.ARTICLE}</body>")
        assert "Accept all cookies" not in got["painted"]

    def test_the_layout_does_not_move(self):
        """`display:none` takes an element out of the flow and every word
        below it moves, while the boxes were measured before this ran."""
        got = self._after(f"<body>{self.BANNER}{self.ARTICLE}</body>")
        assert not got["moved"], "a hide that reflows invalidates every box"

    def test_a_control_goes_with_the_rest(self):
        """`EXTRACT` calls a button furniture through `CONTROL`. A second
        selector list knew only about CHROME."""
        got = self._after(
            f"<body>{self.ARTICLE}<button>Save this for later</button>"
            "</body>")
        assert "Save this for later" not in got["painted"]


class TestTheConsentGuardWatchesWhatGetsPublished:
    """CONSENT is asked of the drawn section, where CHALLENGE takes the
    document.

    A rescued page is one the furniture filter emptied, which is more often
    the filter over-reaching than a page with no body. Those pages are
    ordinary articles whose wrapper tripped a substring selector, and an
    ordinary ad-funded article carries a consent bar somewhere in its DOM.
    Asked of the document, the guard refuses every one of them.
    """

    BAR_TEXT = ("we and our 1438 partners store and access personal data "
                "on your device manage options")
    BODY_TEXT = ("i kept the receipt for a year because it felt like proof "
                 "that the afternoon had happened at all and not only in "
                 "the version i told afterwards")
    BAR = BAR_TEXT.split()
    BODY = BODY_TEXT.split()

    def _page(self, sections: int):
        """Every word furniture, so the filter empties and the rescue fires.

        `_a_section` draws one section with weight by length, and returns
        the whole pool when only one run clears its floor. So a one-section
        page cannot tell the two scopes apart: the drawn words and the
        document are then the same list.

        Each section is sized so the page clears `SECTION_CAP`, which is
        what makes it draw at all: under the cap the whole pool is read and
        the two scopes are again the same list.
        """
        from redactor import dom

        per = dom.SECTION_CAP // max(1, sections - 1) + 1
        raw, y = [], 0
        for sec in range(sections):
            words = (self.BODY * (per // len(self.BODY) + 2))[:per]
            if sec == sections - 1:
                words = words[:per - len(self.BAR)] + self.BAR
            for t in words:
                raw.append({"t": t, "x": 10, "y": y, "w": 40, "h": 12,
                            "chrome": True, "tag": "P", "sec": sec})
                y += 20
        return raw

    def test_a_bar_outside_the_drawn_section_does_not_refuse_the_page(
            self, monkeypatch, tmp_path):
        raw = self._page(3)
        assert dom.is_consent([w["t"] for w in raw]), \
            "the document must trip CONSENT, or this tests nothing"
        probe = TestReadReportsItsVerdict()
        read = sum(
            1 for seed in range(12)
            if probe._read(monkeypatch, tmp_path, raw,
                           rng=random.Random(seed))[0] is not None)
        assert read > 0, ("every draw was refused over a bar the drawn "
                          "section never held")

    def test_a_bar_inside_the_drawn_section_still_refuses(
            self, monkeypatch, tmp_path):
        """The other side, so "never refuse" cannot pass for a fix.

        One section, so the draw is the whole page and the bar is in it.
        """
        raw = self._page(1)
        probe = TestReadReportsItsVerdict()
        got, verdict, _ = probe._read(monkeypatch, tmp_path, raw,
                                      rng=random.Random(0))
        assert verdict.refused
        assert got is None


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

    A refusal from the local browser is a verdict on the page this browser
    rendered, so it stops everything. A refusal Steel collects is about
    Steel's own machines and its own fetch, so it costs Steel's read.

    With two readers it costs the page as well, because nothing runs after
    Steel. A third reader used to answer for the page neither of these
    could read. What still separates a refusal from markup that would not
    parse is the log, and both now end in no words at all.
    """

    def _run(self, monkeypatch, tmp_path, steel_refuses, dom_words,
             steel_walled=False):
        def fake_read(url, png, **kw):
            verdict = kw.get("verdict")
            if kw.get("html") is not None:
                if verdict is not None:
                    verdict.refused = steel_refuses
                    verdict.walled = steel_walled
                return None
            return (dom.Read(dom_words, str(png), "DOM title", [])
                    if dom_words else None)

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: "<html>x")
        said = []
        got = dom.read_page("u", tmp_path / "p.png", least=120,
                            log=said.append)
        return got, said

    def test_a_steel_refusal_is_logged_as_steels_own(
            self, monkeypatch, tmp_path):
        got, said = self._run(monkeypatch, tmp_path, steel_refuses=True,
                              dom_words=words(50, "d"))
        assert got is None
        assert any("its read is dropped" in m for m in said)

    def test_a_wall_steel_met_is_not_called_unparseable_markup(
            self, monkeypatch, tmp_path):
        # Three causes reach the same `again is None`, and they send a
        # reader somewhere different. A wall logged as broken markup sends
        # whoever is triaging to Steel instead of to the paywall.
        got, said = self._run(monkeypatch, tmp_path, steel_refuses=False,
                              dom_words=words(50, "d"), steel_walled=True)
        assert got is None
        assert any("steel met the wall" in m for m in said)
        assert not any("would not read" in m for m in said)

    def test_markup_that_would_not_parse_says_so_instead(
            self, monkeypatch, tmp_path):
        # The two Steel failures read the same from here and mean different
        # things, so the log has to separate them.
        got, said = self._run(monkeypatch, tmp_path, steel_refuses=False,
                              dom_words=words(50, "d"))
        assert got is None
        assert any("would not read" in m for m in said)
        assert not any("its read is dropped" in m for m in said)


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
        # A page over SECTION_CAP draws one section, so the two numbers
        # differ and the line cannot report one of them twice. With both the
        # same, calling the matched pool the kept words was free to
        # reinstate, and under the cap the whole pool is read.
        #
        # Letters only, because `normalize_ok` refuses a token carrying a
        # digit and the read applies it. A synthetic `w0`-style fixture
        # empties the pool and the read comes back None.
        from redactor import dom
        n = dom.SECTION_CAP + 400
        raw = [{"t": f"w{chr(97 + i // 676 % 26)}"
                     f"{chr(97 + i // 26 % 26)}{chr(97 + i % 26)}",
                "x": 10, "y": i * 20, "w": 40, "h": 12,
                "chrome": True, "tag": "P", "sec": i // (n // 3)}
               for i in range(n)]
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

        def fake_read(url, png, **called):
            if called.get("html") is not None:
                return steel_read(png)
            return dom.Read(words(50, "d"), str(png), "DOM title", [])

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: "<html>x")
        # No `log=`, which is the default and what the crash needed.
        return dom.read_page("u", tmp_path / "p.png", least=120, **kw)

    def test_markup_that_will_not_read_does_not_raise(
            self, monkeypatch, tmp_path):
        got = self._run(monkeypatch, tmp_path, lambda png: None)
        assert got is None

    def test_a_refusal_from_steel_does_not_raise_either(
            self, monkeypatch, tmp_path):
        def steel(png):
            return None

        got = self._run(monkeypatch, tmp_path, steel)
        assert got is None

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

    def _run(self, monkeypatch, tmp_path, dom_walled):
        asked = []

        def fake_read(url, png, **kw):
            verdict = kw.get("verdict")
            if kw.get("html") is None and verdict is not None:
                verdict.walled = dom_walled

        monkeypatch.setattr(dom, "read", fake_read)
        monkeypatch.setattr(dom, "via_steel",
                            lambda url, log=None: asked.append(url))
        got = dom.read_page("u", tmp_path / "p.png", least=120)
        return got, asked

    def test_a_walled_dom_read_still_reaches_steel(
            self, monkeypatch, tmp_path):
        # The wall costs the read that met it. Steel fetches from its own
        # machines, so it may be able to pay its way in.
        _, asked = self._run(monkeypatch, tmp_path, dom_walled=True)
        assert asked == ["u"], "steel may be able to pay its way in"

    def test_a_challenge_still_stops_everything(self, readers, tmp_path,
                                                monkeypatch):
        asked = []
        monkeypatch.setattr(dom, "via_steel",
                            lambda url, log=None: asked.append(url))
        readers["dom"] = None
        readers["refused"] = True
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


class TestTheWallVerdictDoesNotDependOnTheDraw:
    """A wall stands in front of a document, so judge the document.

    `_choose` draws one section of a long page at random. Judged on the
    draw, a five-section article whose last section opens with a subscribe
    appeal was dropped on 5 seeds in 40 and kept on the other 35, and the
    reader after it then published the whole page, appeal included.
    """

    def _page(self, per_section=3200):
        # Five sections over SECTION_CAP between them, which is the size that
        # draws: under the cap the whole pool is read and the draw this test
        # is about does not happen.
        body = "the court weighed the argument at length and then moved on"
        parts = [body] * 4 + ["subscribe to continue reading " + body]
        raw = []
        for sec, text in enumerate(parts):
            words_ = text.split()
            for i in range(per_section):
                raw.append({"t": words_[i % len(words_)], "x": 10,
                            "y": 20 * len(raw), "w": 40, "h": 12,
                            "chrome": False, "tag": "P", "sec": sec})
        return raw

    def _draws(self, raw, seeds=range(12)):
        """What `_choose` actually hands back, once per seed."""
        import random
        out = []
        for seed in seeds:
            kept, _, _ = dom._choose(raw, True, "", random.Random(seed))
            out.append(tuple(w["sec"] for w in kept[:1]))
        return out

    def test_the_fixture_really_is_drawn_from(self):
        # Without this the sweep below proves nothing: a page too short to
        # draw from hands back every word every time, and the verdict is
        # trivially stable. The first vacuous version of this test passed
        # for exactly that reason.
        raw = self._page()
        assert len(set(self._draws(raw))) > 1, \
            "every seed drew the same section, so there is no draw to vary"

    def test_every_draw_asks_the_wall_the_same_question(self, monkeypatch,
                                                        tmp_path):
        """Deterministic, because the old version of this was neither.

        It monkeypatched `dom.rng_for_test`, which exists nowhere, with
        `raising=False` to keep the typo quiet, so twelve named seeds were
        twelve unseeded draws. Comparing verdicts across draws would only
        catch a draw-dependent guard when a draw happened to land on the
        appeal, which is a minority of them. Recording what the guard was
        asked catches it on the first seed instead.
        """
        import random

        probe = TestReadReportsItsVerdict()
        raw = self._page()
        asked, seen = [], set()
        real = dom.is_wall
        monkeypatch.setattr(
            dom, "is_wall", lambda ws: asked.append(tuple(ws)) or real(ws))
        for seed in range(12):
            _, verdict, _ = probe._read(monkeypatch, tmp_path, raw,
                                        rng=random.Random(seed))
            seen.add(verdict.walled)
        assert len(set(asked)) == 1, (
            "the wall guard was handed a different word list per draw, so "
            "the verdict can move with the draw")
        assert seen == {False}, f"the verdict moved with the draw: {seen}"

    def test_a_page_that_opens_on_the_appeal_is_still_a_wall(self):
        assert dom.is_wall(APPEAL + ["word"] * 200)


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


class TestASeedReachesEveryDraw:
    """`--seed` has to reach the candidate draw, not just the brush.

    README documented `--no-llm --seed 7` as deterministic while the
    candidates the climb draws ran off an unseeded `random.Random()`, and
    the section the read picked was drawn unseeded too. Three runs of that
    exact command on a local fixture gave two different poems. The climb is
    the one this wires up.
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
                            lambda *a, **k: (ws, tmp_path / "p.png"))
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


class TestALineIsARowOfInkAndTheGapsInIt:
    """What counts as one line of the page, asked of the ink.

    The id was the tag plus the y coordinate, which is wrong in both
    directions against a real layout engine. Measured on Chromium
    159.0.8154.6 with the fixtures below: an anchor inside a paragraph takes
    its own tag, so `its` and `little` four pixels apart came back as two
    lines, and both cells of a table row are TD on one baseline, so `boats`
    and `asleep` 263 pixels apart came back as one.

    The last test here is the one that says why the layout's own line box is
    not what replaced it.
    """

    def _ids(self, html):
        import pytest
        pytest.importorskip("playwright")
        from playwright.sync_api import sync_playwright

        from redactor import dom

        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                page = browser.new_page(viewport={"width": 1100,
                                                  "height": 900})
                page.set_content(html)
                raw = page.evaluate(dom.EXTRACT)
            finally:
                browser.close()
        return raw, dict(zip([w["t"] for w in raw], dom._line_ids(raw),
                             strict=True))

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
    def test_an_inline_element_does_not_start_a_line(self):
        raw, ids = self._ids(
            "<!doctype html><html><body><article><p>The harbour kept its "
            "<a href='/x'>little boats</a> asleep until morning.</p>"
            "</article></body></html>")
        tags = {w["t"]: w["tag"] for w in raw}
        assert tags["its"] != tags["little"], \
            "the fixture must straddle a tag boundary, or nothing is tested"
        assert ids["its"] == ids["little"], "an anchor split one line in two"
        assert len(set(ids.values())) == 1, ids

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
    def test_two_cells_of_one_row_are_two_lines(self):
        raw, ids = self._ids(
            "<!doctype html><html><body><article>"
            "<table><tr><td>boats</td>"
            "<td style='padding-left:260px'>asleep</td></tr></table>"
            "</article></body></html>")
        box = {w["t"]: w for w in raw}
        assert box["boats"]["y"] == box["asleep"]["y"], \
            "the fixture must put both cells on one baseline"
        gap = box["asleep"]["x"] - (box["boats"]["x"] + box["boats"]["w"])
        assert gap > 200, f"the fixture's column gap is only {gap}px"
        assert ids["boats"] != ids["asleep"], \
            "a run can cross a column, so a stroke paints over it"

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
    def test_a_wrapped_paragraph_breaks_at_every_line(self):
        """The case the line box answers on its own, and the one that would
        pass on a grouper keying off x alone."""
        raw, ids = self._ids(
            "<!doctype html><html><body><article>"
            "<p style='width:120px'>The harbour kept its little boats asleep "
            "until the morning came round again</p></article></body></html>")
        assert len({w.get("ly") for w in raw}) > 3, \
            "the fixture did not wrap, so nothing is tested"
        rows = {w.get("ly"): set() for w in raw}
        for w, i in zip(raw, [ids[w["t"]] for w in raw], strict=True):
            rows[w["ly"]].add(i)
        for ly, got in rows.items():
            assert len(got) == 1, f"line box {ly} came back as {got}"
        assert len(set(ids.values())) == len(rows)

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
    def test_an_inline_element_of_another_size_is_one_line(self):
        """The case that tells the line box from the word's own box.

        `getClientRects` answers per text node, so a 28px span inside 16px
        type reports its own rect: 16..48 against its neighbours' 27..45.
        Keying on the pair rather than on overlap split one line into three,
        and a grouper reading each word's own box passes every other fixture
        here, because elsewhere the two agree to the pixel.
        """
        raw, ids = self._ids(
            "<!doctype html><html><body><article><p>The harbour kept "
            "<span style='font-size:28px'>little</span> boats asleep.</p>"
            "</article></body></html>")
        own = {(w["y"], w["h"]) for w in raw}
        assert len(own) > 1, \
            "the fixture's words agree on their own box, so nothing is tested"
        assert len(set(ids.values())) == 1, ids

    def test_the_read_gives_every_word_the_grouped_id(self, monkeypatch,
                                                      tmp_path):
        """`read` has to use the grouping, and nothing else here checks that.

        Reverting the call site to the tag plus the y coordinate left every
        other test in this class green, because they all ask `_line_ids`
        directly.
        """
        probe = TestReadReportsItsVerdict()
        # Two words side by side on one line box, then one on the next.
        raw = [{"t": "alpha", "x": 10, "y": 0, "w": 40, "h": 12,
                "chrome": False, "tag": "P", "sec": 0, "ly": 0, "lh": 18},
               {"t": "beta", "x": 55, "y": 0, "w": 40, "h": 12,
                "chrome": False, "tag": "A", "sec": 0, "ly": 0, "lh": 18},
               {"t": "gamma", "x": 10, "y": 20, "w": 40, "h": 12,
                "chrome": False, "tag": "P", "sec": 0, "ly": 20, "lh": 18}]
        got, _, _ = probe._read(monkeypatch, tmp_path, raw)
        assert got is not None
        a, b, c = got.words
        assert a.line == b.line, \
            "two words of one row were split, so no run can span them"
        assert b.line != c.line, "two rows share an id, so a run can join them"

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
    def test_a_narrow_column_breaks_at_every_line(self):
        """Why the row test is there at all, and not the gap alone.

        A wrapped line normally restarts far to the left, so the horizontal
        gap goes strongly negative and catches the break on its own. In a
        column narrow enough to hold one short word per line it does not: at
        26px, `a` ends at x=15 and `bb` on the next line starts at x=8, a gap
        of -7 against an allowance of -9, so the two lines read as one row.
        Dropping the row test passed every other fixture in this class.
        """
        raw, ids = self._ids(
            "<!doctype html><html><body><article>"
            "<p style='width:26px'>a bb c dd</p></article></body></html>")
        assert len({w["y"] for w in raw}) == 4, \
            "the fixture must put each word on its own line"
        box = {w["t"]: w for w in raw}
        gap = box["bb"]["x"] - (box["a"]["x"] + box["a"]["w"])
        assert -9 <= gap <= 0, \
            f"the fixture's line start is {gap}px away, so the gap alone catches it"
        assert len(set(ids.values())) == 4, f"four lines came back as {ids}"

    def test_a_box_with_no_line_box_groups_the_same(self):
        """Nothing here reads `ly` or `lh`, so a producer with no browser to
        ask gets the same grouping as one with it. Two words of a row, then
        a row 20px down."""
        from redactor import dom

        boxes = [{"t": "a", "x": 10, "y": 0, "w": 40, "h": 12},
                 {"t": "b", "x": 55, "y": 0, "w": 40, "h": 12},
                 {"t": "c", "x": 10, "y": 20, "w": 40, "h": 12}]
        assert dom._line_ids(boxes) == ["r0", "r0", "r1"]

    @pytest.mark.allow_subprocess   # a real layout engine is the subject here
    def test_the_layout_line_box_would_change_no_fixture_here(self):
        """Why the grouping measures the word and not the line.

        `getClientRects` is the engine's own answer to which row a word sits
        on, and I expected to key on it. Over every fixture in this class
        plus a superscript, a 7px inline and a 48px drop cap it agrees with
        an overlap of the words' own boxes, and it is per text node rather
        than per visual line, so a 28px span reports 16..48 against its
        neighbours' 27..45. A failure here means a page has been found where
        the two disagree, which is a reason to use the line box.
        """
        import pytest
        pytest.importorskip("playwright")
        from playwright.sync_api import sync_playwright

        from redactor import dom

        frags = [
            "<p>The harbour kept its <a href='/x'>little boats</a> asleep.</p>",
            ("<table><tr><td>boats</td>"
             "<td style='padding-left:260px'>asleep</td></tr></table>"),
            ("<p style='width:120px'>The harbour kept its little boats asleep "
             "until the morning came round again</p>"),
            ("<p>The harbour kept <span style='font-size:28px'>little</span> "
             "boats asleep.</p>"),
            "<p>The area was 12 m<sup>3</sup> before the harbour froze.</p>",
            ("<p>The harbour kept <span style='font-size:7px;"
             "vertical-align:super'>little</span> boats asleep.</p>"),
            ("<p><span style='font-size:48px;float:left'>T</span>he harbour "
             "kept its little boats asleep.</p>"),
        ]

        def by_line_box(boxes):
            out, n, prev = [], 0, None
            for b in boxes:
                top, tall = b.get("ly", b["y"]), b.get("lh") or b["h"]
                if prev is not None:
                    ptop, ptall, px, pw = prev
                    row = top < ptop + ptall and top + tall > ptop
                    reach = max(tall, ptall) or 1
                    gap = b["x"] - (px + pw)
                    if not (row and -reach / 2 <= gap <= reach * dom.LINE_GAP):
                        n += 1
                out.append(f"r{n}")
                prev = (top, tall, b["x"], b["w"])
            return out

        with sync_playwright() as p:
            browser = p.chromium.launch()
            try:
                for frag in frags:
                    page = browser.new_page(viewport={"width": 1100,
                                                      "height": 900})
                    page.set_content("<!doctype html><html><body><article>"
                                     f"{frag}</article></body></html>")
                    raw = page.evaluate(dom.EXTRACT)
                    page.close()
                    assert raw, frag
                    assert any(w.get("lh") for w in raw), \
                        f"no line box came back, so nothing is compared: {frag}"
                    assert dom._line_ids(raw) == by_line_box(raw), frag
            finally:
                browser.close()


class TestFurnitureInsideTheMarkedArticle:
    """Two things the article marker cannot refuse.

    `MARK_ARTICLE` finds the container holding the article and the extractor
    keeps what is inside it, which is a question about node identity and the
    right one for anything outside. A control and a follow trailer are both
    inside: the button sits in the article's own markup, and the trailer is
    an ordinary paragraph an extractor run over the rendered DOM keeps. Both
    reached a pool on a live BBC article.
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

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_a_button_label_is_not_prose(self):
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<button aria-label='Save'><span>Save</span></button>"
            "<p>Daphne saved the pudding for the winter.</p>"
            "</article></body></html>")
        assert "Save" in got, "the fixture never produced the button label"
        assert got["Save"], "a button label reached the pool"
        assert not got["pudding"], "the article prose was called furniture"

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_a_follow_trailer_is_furniture(self):
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<p>Daphne steamed the pudding every autumn.</p>"
            "<p>Follow us on "
            "<a href='https://www.facebook.com/x'>Facebook</a> and "
            "<a href='https://x.com/y'>X</a>.</p>"
            "</article></body></html>")
        for word in ("Follow", "Facebook", "X"):
            assert got.get(word), f"{word!r} reached the pool"
        assert not got["steamed"], "the article prose was called furniture"

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_a_list_built_share_row_is_furniture(self):
        """The commonest share-row markup. Judged at the innermost block each
        `li` holds one platform, so the count never reaches two."""
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<p>Daphne steamed the pudding every autumn.</p>"
            "<ul class='share'>"
            "<li><a href='https://www.facebook.com/x'>Facebook</a></li>"
            "<li><a href='https://x.com/y'>X</a></li>"
            "</ul></article></body></html>")
        for word in ("Facebook", "X"):
            assert got.get(word), f"{word!r} reached the pool as prose"
        assert not got["pudding"], "the article prose was called furniture"

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_a_div_per_icon_share_row_is_furniture(self):
        """The same hole one tag down, a row of nested divs."""
        got = self._chrome(
            "<!doctype html><html><body><article>"
            "<p>Daphne steamed the pudding every autumn.</p>"
            "<div class='share'>"
            "<div><a href='https://www.facebook.com/x'>Facebook</a></div>"
            "<div><a href='https://www.instagram.com/y'>Instagram</a></div>"
            "</div></article></body></html>")
        for word in ("Facebook", "Instagram"):
            assert got.get(word), f"{word!r} reached the pool as prose"
        assert not got["pudding"], "the article prose was called furniture"

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_a_wrapper_holding_a_share_row_keeps_its_article(self):
        """`closest` climbs, so the question has to be asked of the row.

        A heading has no `p` or `li` ancestor and bare prose has none
        either, so both resolve to the wrapper div, and a wrapper on a news
        page holds the share row as well as the body. Measured before the
        guard: 23 of 23 words came back furniture, headline included.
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
        assert got.get("Facebook"), "the follow row escaped"

    @pytest.mark.allow_subprocess   # a real CSS selector engine is the subject
    def test_one_social_link_in_a_sentence_is_not_a_row(self):
        """A paragraph may name a website without being a share bar. The rule
        wants two distinct platforms, so prose survives."""
        got = self._chrome(
            "<!doctype html><html><body><article><p>"
            "She posted the recipe to "
            "<a href='https://www.facebook.com/groups/puddings'>a group</a> "
            "and forgot about it until the winter came round again."
            "</p></article></body></html>")
        assert "recipe" in got, "the fixture never produced the prose"
        assert not got["recipe"]
        assert not got["winter"]


class TestADigitCannotReachThePool:
    """The gate the OCR path applies and this one never did.

    `prosody` counts syllables from letters, so a token carrying a digit is
    worth none: "2026" counted zero and "52-year-old" counted two. One
    published tanka's second line read "grandmother's 52-year-old Christmas"
    at a counted seven against a spoken ten.
    """

    def test_a_numeral_is_dropped_from_the_pool(self, monkeypatch, tmp_path):
        probe = TestReadReportsItsVerdict()
        got, _, said = probe._read(monkeypatch, tmp_path, raw_words(
            ["Call", "me", "2026", "Ishmael", "52-year-old", "some", "years"]))
        assert got is not None
        assert [w.text for w in got.words] == [
            "Call", "me", "Ishmael", "some", "years"]
        assert any("carry a digit" in m for m in said), said

    def test_a_page_of_numerals_says_why_it_gave_nothing(self, monkeypatch,
                                                         tmp_path):
        """This exit returned None with nothing in the log. A page that is
        mostly numerals empties the pool here, and so does a Cyrillic, Greek
        or CJK page, which carries no letter `normalize_ok` counts."""
        probe = TestReadReportsItsVerdict()
        got, verdict, said = probe._read(monkeypatch, tmp_path,
                                         raw_words(["2026", "1965", "52"]))
        assert got is None
        assert verdict.refused is False, \
            "an uncountable page is not a refusal, so the fallbacks still run"
        assert any("carries a digit" in m for m in said), said

    def test_an_empty_read_still_says_that_instead(self, monkeypatch,
                                                   tmp_path):
        """The two emptinesses are different and the log has to tell them
        apart: one is a page the reader found and the gate refused."""
        probe = TestReadReportsItsVerdict()
        got, _, said = probe._read(monkeypatch, tmp_path, [])
        assert got is None
        assert any("no usable words" in m for m in said), said
        assert not any("carries a digit" in m for m in said), said


class TestTheCaptureHoldsEveryWordItKeeps:
    """A word outside the clip still has a box pointing at the page.

    Kept, it is erased around and rendered against pixels the image does not
    contain. `_clip` cuts on both axes: it caps the height at `MAX_CAPTURE`,
    which is where ImageMagick refuses an image, and it fixes x at 0 with
    the width at the viewport, so a horizontally overflowing page puts words
    past the right edge.
    """

    def test_a_word_below_the_capture_is_dropped(self, monkeypatch, tmp_path):
        from redactor import dom

        probe = TestReadReportsItsVerdict()
        raw = raw_words(["near", "far"])
        raw[1]["y"] = dom.MAX_CAPTURE + 5_000
        got, _, said = probe._read(monkeypatch, tmp_path, raw)
        assert got is not None
        assert [w.text for w in got.words] == ["near"]
        assert any("outside the capture" in m for m in said), said

    def test_a_word_past_the_right_edge_is_dropped(self, monkeypatch,
                                                   tmp_path):
        """The half that was never asked. A wide `pre` is the ordinary way to
        get one, and `render.column` has no x clamp to catch it."""
        probe = TestReadReportsItsVerdict()
        raw = raw_words(["inside", "beyond"])
        raw[1]["x"] = 4_000
        got, _, said = probe._read(monkeypatch, tmp_path, raw)
        assert got is not None
        assert [w.text for w in got.words] == ["inside"]
        assert any("outside the capture" in m for m in said), said

    def test_a_page_entirely_outside_the_capture_says_so(self, monkeypatch,
                                                         tmp_path):
        """Reachable on the x axis only, which is worth saying.

        `_clip` takes its top and bottom from the words themselves, so a
        page cannot fall below its own clip however tall it is: the clip
        follows it down and only the spread past `MAX_CAPTURE` is lost. The
        width is fixed at the viewport whatever the words do, so a page laid
        out entirely to the right of it loses everything.
        """
        probe = TestReadReportsItsVerdict()
        raw = raw_words(["alpha", "beta"])
        for w in raw:
            w["x"] = 4_000
        got, _, said = probe._read(monkeypatch, tmp_path, raw)
        assert got is None
        assert any("outside the capture" in m for m in said), said


class TestTheSectionCapMatchesTheEnumerator:
    """`SECTION_CAP` is the enumerator's own ceiling, copied.

    The reader does not otherwise know the enumerator exists, so the figure
    lives in `dom` rather than being imported across that line. Copied
    figures drift, and this one decides whether a page is read whole, so a
    change to either without the other fails here.
    """

    def test_the_two_caps_are_the_same_number(self):
        from redactor import dom
        from redactor.candidates import Space

        assert dom.SECTION_CAP == Space.MAX_WORDS


class TestAPageTheEnumeratorCanReadIsReadWhole:
    """Drawing a section below the cap threw away a choice for nothing.

    The candidate space is roughly exponential in the words available, so a
    956-word page cut to 186 lost most of the poems it could make. Below the
    cap the enumerator reads the whole pool anyway, so there is no maximum
    being implied and nothing to sample.
    """

    def test_a_page_under_the_cap_keeps_every_section(self):
        from redactor import dom

        pool = [{"t": "word", "chrome": False, "sec": i // 160}
                for i in range(960)]
        assert len(pool) < dom.SECTION_CAP, "the fixture must fit the cap"
        assert len(dom._a_section(pool)) == 960
        assert len({w["sec"] for w in dom._a_section(pool)}) == 6

    def test_a_page_over_the_cap_still_draws_one(self):
        """The case the draw was written for. Above the cap the words past it
        are rendered and then truncated, so drawing a section beats cutting
        at whatever word the truncation lands on."""
        import random

        from redactor import dom

        pool = []
        for sec in range(6):
            pool += [{"t": "word", "chrome": False, "sec": sec}
                     for _ in range(dom.SECTION_CAP // 2)]
        assert len(pool) >= dom.SECTION_CAP
        drawn = dom._a_section(pool, random.Random(1))
        assert len(drawn) < len(pool), "the page was not drawn from"
        assert len({w["sec"] for w in drawn}) == 1, "the draw took two sections"

    def test_the_boundary_falls_on_the_cap(self):
        """Nothing else pins which side of the comparison the cap sits on."""
        from redactor import dom

        under = [{"t": "w", "chrome": False, "sec": i % 6}
                 for i in range(dom.SECTION_CAP - 1)]
        at = [{"t": "w", "chrome": False, "sec": i % 6}
              for i in range(dom.SECTION_CAP)]
        assert len(dom._a_section(under)) == len(under), "read whole below"
        assert len(dom._a_section(at, __import__("random").Random(1))) < len(at)


class TestTheWallReachesTheAsker:
    """`Verdict.walled` recorded a paywall and nothing downstream could read it.

    A wall, a challenge, a short page and a page no form fits all came back
    from `read_page` as a bare None, and `why_not` took a url and nothing
    else. So an asker whose request died on a paywall was told their page
    was thin, and the one useful thing to tell them, that an archive mirror
    often holds the article, could not be said.
    """

    def _page(self, texts, **kw):
        return raw_words(texts, **kw)

    def _read(self, monkeypatch, tmp_path, raw, verdict):
        probe = TestReadReportsItsVerdict()
        import sys
        import types

        pw = probe._fake_playwright(raw, "A page", [])
        api = types.ModuleType("playwright.sync_api")
        api.sync_playwright = pw
        pkg = types.ModuleType("playwright")
        pkg.sync_api = api
        monkeypatch.setitem(sys.modules, "playwright", pkg)
        monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
        # Steel is the fallback and it is not the subject here. Left
        # unreachable, so a wall the DOM met is the wall that reaches the
        # caller rather than a network call deciding the test.
        monkeypatch.setattr(dom, "via_steel", lambda *a, **k: None)
        said = []
        got = dom.read_page("https://e.com/p", tmp_path / "p.png",
                            least=5, log=said.append, verdict=verdict)
        return got, said

    def test_a_wall_reaches_the_caller(self, monkeypatch, tmp_path):
        judged = dom.Verdict()
        wall = WALL_SAMPLES["subscribe to continue reading"].split()
        got, _ = self._read(monkeypatch, tmp_path, self._page(wall), judged)
        assert got is None
        assert judged.walled, "the wall stopped at read_page"
        assert not judged.thin, "a wall is not a short page"

    def test_a_challenge_reaches_the_caller(self, monkeypatch, tmp_path):
        judged = dom.Verdict()
        got, _ = self._read(monkeypatch, tmp_path,
                            self._page(INTERSTITIAL), judged)
        assert got is None
        assert judged.refused
        assert not judged.thin, "a challenge is not a short page"

    def test_a_short_page_is_called_short(self, monkeypatch, tmp_path):
        """The cause with no remedy, and the one the other three used to
        borrow. `least` is above the fixture, so the page reads and is thin."""
        judged = dom.Verdict()
        probe = TestReadReportsItsVerdict()
        import sys
        import types

        pw = probe._fake_playwright(raw_words(BODY), "A page", [])
        api = types.ModuleType("playwright.sync_api")
        api.sync_playwright = pw
        pkg = types.ModuleType("playwright")
        pkg.sync_api = api
        monkeypatch.setitem(sys.modules, "playwright", pkg)
        monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
        monkeypatch.setattr(dom, "via_steel", lambda *a, **k: None)
        got = dom.read_page("https://e.com/p", tmp_path / "p.png",
                            least=500, verdict=judged)
        assert got is None
        assert judged.thin
        assert not judged.walled and not judged.refused

    def test_a_read_that_answered_carries_no_cause(self, monkeypatch,
                                                   tmp_path):
        """Steel can answer a page the DOM found walled, and the asker has
        their poem either way. A stale flag would decline a request that
        succeeded."""
        judged = dom.Verdict()
        got, _ = self._read(monkeypatch, tmp_path, self._page(BODY), judged)
        assert got is not None
        assert not any((judged.walled, judged.refused, judged.thin))

    def test_why_not_names_each_cause(self):
        from redactor import agent

        url = "https://e.com/p"
        walled = dom.Verdict(walled=True)
        refused = dom.Verdict(refused=True)
        thin = dom.Verdict(thin=True)
        formless = dom.Verdict()
        assert "archive mirror" in agent.why_not(url, walled)
        assert "bot challenge" in agent.why_not(url, refused)
        assert "too little readable text" in agent.why_not(url, thin)
        assert "fits any form" in agent.why_not(url, formless)
        # Four distinct messages, or naming the cause bought nothing.
        assert len({agent.why_not(url, v)
                    for v in (walled, refused, thin, formless)}) == 4

    def test_why_not_without_a_verdict_says_what_it_always_said(self):
        """The signature stays usable from a caller that has no verdict."""
        from redactor import agent

        got = agent.why_not("https://e.com/p")
        assert "too little readable text" in got
        assert "fits any form" in got

    def test_the_decline_an_asker_gets_names_the_wall(self, monkeypatch,
                                                      tmp_path):
        """The end of the chain, which is the issue. Nothing else here runs
        `run.main`, so the wiring between the readers and the asker had no
        cover at all."""
        from redactor import agent, run

        sent = {}
        monkeypatch.setattr(run.rank, "discover", lambda *a, **k: "conn")
        monkeypatch.setattr(run.agent, "next_job", lambda *a, **k: (
            "request", [type("J", (), {"url": "https://e.com/p", "number": 9,
                                       "section": "", "asker": "someone"})()]))
        monkeypatch.setattr(run.agent, "gallery", lambda *a, **k: [])
        monkeypatch.setattr(run.agent, "forms_in", lambda g: [])
        monkeypatch.setattr(run.agent, "decline",
                            lambda c, r, n, why: sent.update(number=n, why=why))

        def walled(url, **kw):
            kw["verdict"].walled = True

        monkeypatch.setattr(agent, "erase_page", walled)
        run.main(["-o", str(tmp_path)])
        assert sent["number"] == 9
        assert "archive mirror" in sent["why"], sent["why"]
        assert "too little readable text" not in sent["why"], \
            "the asker was told their page was thin"
