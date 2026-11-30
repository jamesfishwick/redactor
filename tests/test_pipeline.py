import itertools
import shutil
import subprocess
from pathlib import Path

import pytest

from redactor import render
from redactor.candidates import Candidate, Enumerator, is_subsequence
from redactor.prosody import syllables
from redactor.source import Word

needs_magick = pytest.mark.skipif(
    shutil.which("magick") is None, reason="needs ImageMagick")
"""Applied to each class that shells ImageMagick, never to a helper.

Pytest reads marks from tests and the classes holding them, so one left
on a module-level helper is collected from nothing and reports no skip.
CI has no ImageMagick, where an unguarded render test errors.
"""

MOBY = ["Call", "me", "Ishmael", "Some", "years", "ago", "never", "mind", "how", "long", "precisely", "having", "little", "or", "no", "money", "in", "my", "purse", "and", "nothing", "particular", "to", "interest", "me", "on", "shore", "I", "thought", "I", "would", "sail", "about", "a", "little", "and", "see", "the", "watery", "part", "of", "the", "world"]


def words(tokens):
    return [Word(t) for t in tokens]


class TestSyllables:
    @pytest.mark.parametrize("word,n", [
        ("about", 2), ("ago", 2), ("money", 2), ("watery", 3),
        ("interest", 2), ("particular", 4), ("I", 1),
    ])
    def test_cmu_counts(self, word, n):
        assert syllables(word) == n

    def test_unknown_word_falls_back(self):
        assert syllables("zblorgenflap") >= 1

    def test_punctuation_only_is_zero(self):
        assert syllables("---") == 0


class TestSubsequence:
    def test_accepts_deletion(self):
        assert is_subsequence(["Call", "Ishmael", "world"], MOBY)

    def test_rejects_reordering(self):
        assert not is_subsequence(["Ishmael", "Call"], MOBY)

    def test_rejects_invented_words(self):
        assert not is_subsequence(["Call", "whale"], MOBY)

    def test_rejects_reuse(self):
        assert not is_subsequence(["world", "world"], MOBY)


class TestEnumerator:
    def test_every_candidate_matches_the_form(self):
        found = Enumerator(words(MOBY), (5, 7, 5), max_runs=2).all()
        assert found
        for c in found:
            counts = [sum(syllables(MOBY[i]) for i in line) for line in c.lines]
            assert counts == [5, 7, 5]

    def test_every_candidate_is_a_subsequence(self):
        for c in Enumerator(words(MOBY), (5, 7, 5), max_runs=2).all()[:50]:
            assert is_subsequence([MOBY[i] for i in c.indices()], MOBY)

    def test_contiguity_shrinks_the_space_hard(self):
        loose = Enumerator(words(MOBY), (5, 7, 5), max_runs=99).count()
        tight = Enumerator(words(MOBY), (5, 7, 5), max_runs=2).count()
        assert tight < loose / 1000

    def test_one_run_means_an_unbroken_span(self):
        for c in Enumerator(words(MOBY), (5, 7, 5), max_runs=1).all():
            idx = c.indices()
            assert idx == list(range(idx[0], idx[0] + len(idx)))

    def test_count_agrees_with_enumeration(self):
        e = Enumerator(words(MOBY), (5, 7, 5), max_runs=1)
        assert e.count() == len(e.all())

    def test_impossible_form_yields_nothing(self):
        assert Enumerator(words(["cat"]), (5, 7, 5), max_runs=2).all() == []

    @pytest.mark.parametrize("name,form", [("pentameter", (10,)),
                                           ("tetrameter", (8,))])
    def test_count_applies_the_meter_it_was_given(self, name, form):
        """`count` read `self.meter` nowhere and answered as if unmetered.

        It returned 2,801 pentameters on this fixture where `all` and
        `Space` both said 499, and no production path called it with a
        meter, so the wrong answer sat behind an API nobody used.
        """
        from redactor.prosody import METERS

        w = words(MOBY)
        metered = Enumerator(w, form, max_runs=2, meter=METERS[name])
        plain = Enumerator(w, form, max_runs=2)
        assert metered.count() < plain.count(), (
            "the meter removed nothing, so this fixture cannot tell "
            "whether it was applied")

    @pytest.mark.parametrize("name,form", [("pentameter", (10,)),
                                           ("tetrameter", (8,))])
    @pytest.mark.parametrize("runs", [2, 3])
    def test_the_two_counts_are_of_the_same_set(self, name, form, runs):
        """`Enumerator` earns its keep as the check on `Space`.

        That only works while both answer one question. They did not on
        metered forms: tetrameter at two runs gave 573 from `Space` and 556
        from `Enumerator.all`, because `all` post-filters with
        `prosody.scans` and the table tests the pattern alone.
        """
        from redactor.candidates import Space
        from redactor.prosody import METERS

        w = words(MOBY)
        meter = METERS[name]
        e = Enumerator(w, form, max_runs=runs, meter=meter)
        assert e.count() == Space(w, form, max_runs=runs, meter=meter).count()

    def test_all_is_the_smaller_set_and_the_gap_is_the_evidence_gate(self):
        """Not a disagreement about the form. `scans` wants evidence a line
        scans at all and refuses one holding a word CMU cannot say."""
        from redactor.prosody import METERS

        e = Enumerator(words(MOBY), (8,), max_runs=2,
                       meter=METERS["tetrameter"])
        assert len(e.all()) < e.count()


class TestCandidate:
    def test_render_joins_lines(self):
        c = Candidate(((0, 1), (2,)), runs=1)
        assert c.render(words(MOBY)) == "Call me\nIshmael"


class TestMeter:
    def test_scans_accepts_an_iambic_line(self):
        from redactor.prosody import scans
        line = ["I", "never", "learned", "the", "names", "of", "all", "the", "birds"]
        assert scans(line, "0101010101")

    def test_scans_rejects_a_trochaic_opening(self):
        from redactor.prosody import scans
        # "watery" is stressed-unstressed-unstressed, so it cannot start an iamb
        assert not scans(["watery", "part", "of", "the", "world"], "0101010101")

    def test_scans_rejects_wrong_length(self):
        from redactor.prosody import scans
        assert not scans(["cat"], "0101010101")

    def test_meter_filters_the_candidate_set(self):
        from redactor.candidates import Enumerator
        from redactor.prosody import METERS
        plain = Enumerator(words(MOBY), (10,), max_runs=2)
        metered = Enumerator(words(MOBY), (10,), max_runs=2,
                             meter=METERS["pentameter"])
        assert len(metered.all()) < len(plain.all())

    def test_every_metered_candidate_scans(self):
        from redactor.candidates import Enumerator
        from redactor.prosody import METERS, scans
        for c in Enumerator(words(MOBY), (10,), max_runs=2,
                            meter=METERS["pentameter"]).all():
            assert scans([MOBY[i] for i in c.indices()], "0101010101")


class TestShapes:
    def test_snowball_grows_by_one_letter(self):
        from redactor import shapes
        src = ["a", "it", "the", "week", "Start", "Ollama", "exactly", "partners", "connector"]
        keep = shapes.longest(words(src), shapes.snowball())
        lengths = [len(src[i]) for i in keep]
        assert lengths == list(range(1, len(lengths) + 1))

    def test_snowball_rejects_stray_single_glyphs(self):
        from redactor import shapes
        # 'v' is a chevron Tesseract read as a letter, not a word
        keep = shapes.longest(words(["v", "it", "the"]), shapes.snowball())
        assert "v" not in [["v", "it", "the"][i] for i in keep]

    def test_univocalic_admits_one_vowel_only(self):
        from redactor import shapes
        src = ["a", "an", "and", "plan", "start", "always", "money"]
        keep = shapes.longest(words(src), shapes.build("univocalic:a"))
        assert "money" not in [src[i] for i in keep]
        assert len(keep) >= 4

    def test_lipogram_excludes_its_letter(self):
        from redactor import shapes
        src = ["call", "me", "ishmael", "some", "years", "ago", "never"]
        keep = shapes.longest(words(src), shapes.build("lipogram:e"))
        assert all("e" not in src[i] for i in keep)

    def test_abecedarian_advances_the_alphabet(self):
        from redactor import shapes
        src = ["an", "build", "computer", "disposable", "elements"]
        keep = shapes.longest(words(src), shapes.abecedarian())
        initials = [src[i][0] for i in keep]
        assert initials == ["a", "b", "c", "d", "e"]

    def test_result_is_always_a_subsequence(self):
        from redactor import shapes
        keep = shapes.longest(words(MOBY), shapes.build("univocalic:o"))
        assert keep == sorted(keep)

    def test_unknown_shape_is_rejected(self):
        from redactor import shapes
        with pytest.raises(ValueError):
            shapes.build("sestina")


class TestLadder:
    def test_hardest_form_comes_first(self):
        from redactor.ladder import RUNGS
        # rhymed forms sit above metrical ones, metrical above syllabic
        assert RUNGS[0] == "quatrain"
        assert RUNGS.index("couplet") < RUNGS.index("ballad")
        assert RUNGS.index("ballad") < RUNGS.index("pentameter")
        # And a one-line form comes last whatever its metre, which is why
        # `haiku` now outranks `pentameter` where it used to sit below it.
        # `TestTheLadderPrefersLength` owns that contract and the measured
        # page behind it.
        assert RUNGS.index("haiku") < RUNGS.index("pentameter")

    def test_climb_prefers_a_metrical_form_when_one_fits(self):
        from redactor import ladder
        rung = ladder.climb(words(MOBY), max_runs=2)
        assert rung is not None
        assert rung.form in ladder.RUNGS

    def test_climb_returns_candidates_that_match_their_form(self):
        from redactor import ladder
        from redactor.prosody import FORMS, METERS, scans, syllables
        rung = ladder.climb(words(MOBY), max_runs=2)
        form = FORMS[rung.form]
        for c in rung.candidates[:20]:
            counts = [sum(syllables(MOBY[i]) for i in line) for line in c.lines]
            assert counts == list(form)
            meter = METERS.get(rung.form)
            if meter:
                for line, pattern in zip(c.lines, meter.split("/"), strict=False):
                    assert scans([MOBY[i] for i in line], pattern)

    def test_climb_gives_up_on_a_page_with_no_words(self):
        from redactor import ladder
        assert ladder.climb(words(["cat"]), max_runs=2) is None


class TestScansionEvidence:
    def test_accepts_shakespeare(self):
        from redactor.prosody import scans
        assert scans(["Shall", "I", "compare", "thee", "to", "a", "summer's", "day"],
                     "0101010101")

    def test_accepts_an_all_monosyllabic_pentameter(self):
        from redactor.prosody import scans
        # no polysyllable to offer stress evidence, but five content words
        assert scans(["When", "I", "do", "count", "the", "clock", "that", "tells", "the", "time"],
                     "0101010101")

    def test_rejects_a_line_of_one_repeated_word(self):
        from redactor.prosody import scans
        assert not scans(["the"] * 10, "0101010101")

    def test_rejects_a_line_of_only_function_words(self):
        from redactor.prosody import scans
        assert not scans(["of", "the", "and", "to", "in", "on", "at", "by", "for", "with"],
                         "0101010101")

    def test_content_words_ignores_function_words(self):
        from redactor.prosody import content_words
        assert content_words(["the", "clock", "that", "tells", "the", "time"]) == 3


class TestVisualRuns:
    def _laid_out(self, tokens, lines):
        """Words with explicit page-line ids, as OCR would report them."""
        from redactor.source import Word
        return [Word(t, left=0, top=0, width=10, height=10, line=ln)
                for t, ln in zip(tokens, lines, strict=False)]

    def test_a_run_cannot_cross_a_page_line(self):
        from redactor.candidates import Enumerator
        # adjacent in reading order, but the page puts them in different blocks
        src = ["I", "thought", "I", "would", "sail", "about", "a", "little", "and", "see"]
        same = self._laid_out(src, ["1-1-1"] * len(src))
        split = self._laid_out(src, ["1-1-1"] * 5 + ["9-9-9"] * 5)
        assert Enumerator(same, (10,), max_runs=1).count() >= \
               Enumerator(split, (10,), max_runs=1).count()

    def test_one_run_stays_on_one_line(self):
        from redactor.candidates import Enumerator
        src = ["I", "thought", "I", "would", "sail", "about", "a", "little", "and", "see", "the", "watery", "part"]
        w = self._laid_out(src, ["a"] * 6 + ["b"] * 7)
        for c in Enumerator(w, (10,), max_runs=1).all():
            idx = c.indices()
            assert len({w[i].line for i in idx}) == 1

    def test_count_still_agrees_with_enumeration(self):
        from redactor.candidates import Enumerator
        src = ["I", "thought", "I", "would", "sail", "about", "a", "little", "and", "see", "the", "watery", "part"]
        w = self._laid_out(src, ["a"] * 6 + ["b"] * 7)
        e = Enumerator(w, (10,), max_runs=2)
        assert e.count() == len(e.all())


class TestLongPages:
    def test_a_long_page_does_not_blow_the_stack(self):
        from redactor.candidates import Enumerator
        from redactor.source import Word
        # far past the default recursion limit, which the DOM reader reaches
        src = ("I thought I would sail about a little and see the watery "
               "part of the world ") * 400
        w = [Word(t, left=0, top=0, width=9, height=9, line="a")
             for t in src.split()]
        assert len(w) > 5000
        # capped below Python's frame limit rather than overflowing it
        assert Enumerator(w, (5, 7, 5), max_runs=1, limit=20).all()
        assert Enumerator(w, (5, 7, 5), max_runs=1).MAX_WORDS < 1000


class TestSpace:
    def _page(self, repeat=1):
        from redactor.source import Word
        src = (MOBY * repeat)
        return [Word(t, left=0, top=0, width=9, height=9, line=f"l{i // 12}")
                for i, t in enumerate(src)]

    def test_count_agrees_with_the_recursive_enumerator(self):
        from redactor.candidates import Enumerator, Space
        w = self._page()
        assert Space(w, (5, 7, 5), max_runs=2).count() == \
               Enumerator(w, (5, 7, 5), max_runs=2).count()

    def test_handles_a_page_that_overflows_recursion(self):
        from redactor.candidates import Space
        w = self._page(repeat=40)      # ~1700 words
        assert len(w) > 1500
        assert Space(w, (5, 7, 5), max_runs=2).count() > 0

    def test_samples_are_valid_poems(self):
        from redactor.candidates import Space, is_subsequence
        from redactor.prosody import syllables
        w = self._page(repeat=3)
        space = Space(w, (5, 7, 5), max_runs=2)
        for c in space.sample(25, __import__("random").Random(1)):
            counts = [sum(syllables(w[i].text) for i in line) for line in c.lines]
            assert counts == [5, 7, 5]
            assert is_subsequence([w[i].text for i in c.indices()],
                                  [x.text for x in w])

    def test_sampling_spreads_across_the_page(self):
        from redactor.candidates import Space
        w = self._page(repeat=6)
        got = Space(w, (5, 7, 5), max_runs=2).sample(40, __import__("random").Random(2))
        starts = [c.indices()[0] for c in got]
        # a slice of the enumeration would cluster; a sample should not
        assert max(starts) - min(starts) > len(w) // 4

    def test_empty_space_samples_nothing(self):
        from redactor.candidates import Space
        from redactor.source import Word
        assert Space([Word("cat")], (5, 7, 5), max_runs=2).sample(5) == []


class TestSectionSlice:
    def _words(self, text):
        from redactor.source import Word
        return [Word(t, left=0, top=0, width=9, height=9, line="l")
                for t in text.split()]

    def test_takes_the_named_section(self):
        from redactor.dom import slice_between
        w = self._words("preamble here § 106 exclusive rights blah "
                        "§ 107 fair use is a defense § 108 libraries may copy")
        got = [x.text for x in slice_between(w, "§ 107", "§ 108")]
        assert "fair" in got and "use" in got
        assert "libraries" not in got
        assert "exclusive" not in got

    def test_runs_to_the_end_without_an_end_marker(self):
        from redactor.dom import slice_between
        w = self._words("alpha beta § 107 gamma delta")
        got = [x.text for x in slice_between(w, "§ 107")]
        assert "gamma" in got and "alpha" not in got

    def test_missing_start_yields_nothing(self):
        from redactor.dom import slice_between
        assert slice_between(self._words("alpha beta"), "§ 999") == []

    def test_matches_across_whitespace_and_case(self):
        from redactor.dom import slice_between
        w = self._words("x § 107 Fair Use y")
        assert slice_between(w, "§ 107 fair use") != []


class TestLargestSection:
    def _read(self, groups):
        from redactor.dom import Read
        from redactor.source import Word
        words, secs = [], []
        for _n, (sec, count) in enumerate(groups):
            for i in range(count):
                words.append(Word(f"w{sec}_{i}", left=0, top=0,
                                  width=9, height=9, line=f"l{sec}"))
                secs.append(sec)
        return Read(words, "x.png", "t", secs)

    def test_picks_the_longest_run_under_one_heading(self):
        from redactor.dom import largest_section
        got = largest_section(self._read([(0, 50), (1, 400), (2, 60)]), floor=150)
        assert len(got) == 400
        assert all(w.text.startswith("w1_") for w in got)

    def test_keeps_the_whole_page_when_no_section_is_big_enough(self):
        from redactor.dom import largest_section
        r = self._read([(0, 100), (1, 120), (2, 110)])
        assert len(largest_section(r, floor=150)) == len(r.words)

    def test_short_pages_are_left_alone(self):
        from redactor.dom import largest_section
        r = self._read([(0, 40), (1, 60)])
        assert largest_section(r, floor=150) == r.words


class TestMeteredSpace:
    def _words(self, text):
        from redactor.source import Word
        return [Word(t, left=0, top=0, width=9, height=9, line="l")
                for t in text.split()]

    def test_every_sample_already_scans(self):
        from redactor.candidates import Space
        from redactor.prosody import METERS, scans
        w = self._words(" ".join(MOBY * 4))
        got = Space(w, (10,), max_runs=2,
                    meter=METERS["pentameter"]).sample(40, __import__("random").Random(3))
        assert got
        for c in got:
            assert scans([w[i].text for i in c.indices()], "0101010101",
                         min_fixed=0, min_content=0)

    def test_metered_space_is_a_subset_of_the_plain_one(self):
        from redactor.candidates import Space
        from redactor.prosody import METERS
        w = self._words(" ".join(MOBY * 2))
        plain = Space(w, (10,), max_runs=2).count()
        metered = Space(w, (10,), max_runs=2, meter=METERS["pentameter"]).count()
        assert 0 < metered < plain

    def test_an_unsatisfiable_meter_counts_zero(self):
        from redactor.candidates import Space
        # ten syllables of one trochee repeated cannot be iambic
        w = self._words("watery watery watery watery")
        assert Space(w, (10,), max_runs=4, meter="0101010101").count() == 0


class TestSectionRequests:
    def test_reads_a_named_section_from_the_title(self):
        from redactor.agent import SECTION_IN_TITLE, URL_IN_TITLE
        title = "erase: https://example.com/doc section: § 107 Fair use"
        assert URL_IN_TITLE.search(title).group(1) == "https://example.com/doc"
        assert SECTION_IN_TITLE.search(title).group(1) == "§ 107 Fair use"

    def test_a_plain_request_names_no_section(self):
        from redactor.agent import SECTION_IN_TITLE
        assert SECTION_IN_TITLE.search("erase: https://example.com") is None


class TestNamedSection:
    def _read(self, groups):
        from redactor.dom import Read
        from redactor.source import Word
        words, secs = [], []
        for sec, tokens in groups:
            for t in tokens.split():
                words.append(Word(t, left=0, top=0, width=9, height=9,
                                  line=f"l{sec}"))
                secs.append(sec)
        return Read(words, "x.png", "t", secs)

    def test_stops_at_the_next_heading(self):
        from redactor.dom import named_section
        r = self._read([(0, "intro words here"),
                        (1, "107. Fair use"),
                        (2, "is a defense to infringement of copyright"),
                        (3, "108. Libraries"),
                        (4, "may reproduce copies")])
        got = [w.text for w in named_section(r, "107. Fair use")]
        assert "defense" in got and "copyright" in got
        assert "Libraries" not in got and "reproduce" not in got
        assert "intro" not in got

    def test_unknown_heading_returns_nothing(self):
        from redactor.dom import named_section
        r = self._read([(0, "alpha beta gamma")])
        assert named_section(r, "999. Nope") == []

    def test_caps_a_runaway_section(self):
        from redactor.dom import named_section
        r = self._read([(0, "start " + "word " * 9000)])
        assert len(named_section(r, "start", cap=500)) == 500


class TestCoverageAndWindow:
    def _words(self, tops):
        from redactor.source import Word
        return [Word("w", left=10, top=t, width=20, height=10, line=f"P-{t}")
                for t in tops]

    def test_coverage_reaches_every_line_whatever_the_poem_keeps(self):
        """Narrowing coverage to the poem's own lines is how a render leaks.

        Measured on an essay page: a poem surviving in one line left 255 of
        the page's 292 words legible to OCR in the finished image.
        """
        from redactor.render import column
        _, top, _, bottom = column(self._words([0, 5000, 9000]), margin=5)
        assert top <= 0
        assert bottom >= 9010

    def test_width_still_spans_the_column(self):
        from redactor.render import column
        from redactor.source import Word
        w = [Word("a", left=10, top=0, width=20, height=10, line="P-0"),
             Word("b", left=500, top=0, width=20, height=10, line="P-0")]
        left, _, right, _ = column(w, margin=5)
        assert right - left > 500

    def test_the_box_stops_at_the_capture(self):
        from redactor.render import column
        _, _, _, bottom = column(self._words([0, 9000]), margin=5,
                                 page_height=4000)
        assert bottom <= 4000

    def test_a_one_line_poem_still_gets_a_page(self):
        """Smaller than `PAGE_LINES`, because `EMPTY_RUN` stops the growth
        before the floor is reached. Still a page rather than a strip."""
        from redactor import render
        ws = self._words([n * 20 for n in range(40)])
        shown = sum(hi - lo + 1 for lo, hi in render.window(ws, keep=[0]))
        assert shown >= render.EMPTY_RUN + 1

    def test_the_window_never_shows_a_long_empty_stretch(self):
        """What `PAGE_LINES` alone allowed: a poem of one line dragging ten
        empty lines either side, and a page of display type turning that into
        2,736 pixels holding sixty of poem."""
        from redactor import render
        for n in (40, 200, 660):
            ws = self._words([i * 20 for i in range(n)])
            lines = render._bands(ws)
            for keep in ([0], [n // 2], [0, n - 1], [n // 3, 2 * n // 3]):
                held = {m for i in keep for m, (t, b) in enumerate(lines)
                        if t <= ws[i].top <= b}
                worst = run = 0
                # Not reset between ranges: they abut in the stacked image, so
                # the reader sees one stretch across the seam.
                for lo, hi in render.window(ws, keep):
                    for m in range(lo, hi + 1):
                        run = 0 if m in held else run + 1
                        worst = max(worst, run)
                assert worst <= render.EMPTY_RUN, f"{n} lines, keep {keep}"

    def test_the_window_grows_to_a_page_on_any_arrangement(self):
        """The growth loop has no stop of its own; it relies on the union
        reaching the page. A poem it could not grow around would hang."""
        from redactor import render
        for n in (1, 2, 7, 19, 20, 21, 60):
            ws = self._words([i * 20 for i in range(n)])
            for keep in ([0], [n - 1], [0, n - 1], list(range(n))):
                shown = sum(hi - lo + 1 for lo, hi in render.window(ws, keep))
                assert shown >= min(render.EMPTY_RUN + 1, n)

    def test_the_window_centres_on_the_poem(self):
        from redactor import render
        ws = self._words([n * 20 for n in range(60)])
        (lo, hi), = render.window(ws, keep=[30])
        assert lo < 30 < hi

    def test_the_window_stops_at_a_page_shorter_than_the_floor(self):
        from redactor import render
        assert render.window(self._words([0, 20, 40]), keep=[1]) == [[0, 2]]

    def test_a_poem_spread_far_apart_stacks_rather_than_spanning(self):
        """The ballad whose halves sat 2,000 pixels apart."""
        from redactor import render
        ws = self._words([n * 20 for n in range(200)])
        ranges = render.window(ws, keep=[0, 199])
        assert len(ranges) == 2
        assert sum(hi - lo + 1 for lo, hi in ranges) < 200

    def test_the_covered_band_reaches_past_what_is_shown(self):
        """The fluid's torn edge has to land outside the visible crop.

        Covering exactly the window would draw the tear across the top and
        bottom of the image instead of off them.
        """
        from redactor import render
        ws = self._words([i * 20 for i in range(60)])
        lines, unit = render._bands(ws), render.text_unit(ws)
        ranges = render.window(ws, keep=[30])
        top, bottom = render.covered(lines, ranges, 1200, unit)
        shown = round(render.FRAME_PAD * unit)
        assert top < lines[ranges[0][0]][0] - shown
        assert bottom > lines[ranges[-1][1]][1] + shown

    def test_a_page_with_nothing_to_show_is_covered_whole(self):
        """`_frame` returns that page uncropped, so all of it stays visible."""
        from redactor import render
        assert render.covered(render._bands(self._words([0, 20])), [], 900,
                              1.0) == (0, 900)

    def test_what_is_covered_always_holds_what_is_shown(self):
        """The band and the crop read the same `_spans`, so the band can
        never fall short of what `_frame` goes on to cut out."""
        from redactor import render
        for n in (1, 3, 21, 60):
            ws = self._words([i * 20 for i in range(n)])
            lines, unit = render._bands(ws), render.text_unit(ws)
            limit = n * 20 + 40
            for keep in ([0], [n - 1], [0, n - 1]):
                ranges = render.window(ws, keep)
                top, bottom = render.covered(lines, ranges, limit, unit)
                for t, h in render._spans(lines, ranges,
                                          round(render.FRAME_PAD * unit),
                                          limit):
                    assert top <= t, f"{n} lines, keep {keep}: band starts late"
                    assert t + h <= bottom, f"{n} lines, keep {keep}: band ends early"

    def test_a_poem_the_page_never_placed_frames_nothing(self):
        from redactor import render
        from redactor.source import Word
        ws = [*self._words([0, 20]), Word("ghost")]
        assert render.window(ws, keep=[2]) == []


class TestTwoLinesStayTwoLines:
    """`_bands` collapsed the page at ordinary DOM leading.

    A word's height from `getBoundingClientRect` is its line box, so a
    19px box on a 20px pitch leaves a 1px gap. Rows merged within a slack
    of 2, which made every line on such a page one band. `window`,
    `covered` and `_frame` all read `_bands`, so the window stopped being
    a window and showed the whole document.
    """

    def _page(self, h, pitch, n=20, boxes=True):
        return [Word(f"w{i}", left=40, top=20 + i * pitch, width=380,
                     height=h, line=f"L{i}",
                     line_top=(20 + i * pitch) if boxes else 0,
                     line_height=h if boxes else 0)
                for i in range(n)]

    # 20 and 21 leave the 1px and 2px gaps the old slack of 2 swallowed.
    # 22 and 24 cleared it before and must keep working.
    @pytest.mark.parametrize("pitch", [20, 21, 22, 24])
    def test_a_line_box_keeps_the_lines_apart(self, pitch):
        ws = self._page(19, pitch)
        assert len(render._bands(ws)) == 20, (
            f"a {pitch - 19}px gap collapsed the page")

    def test_the_window_stays_a_window_at_tight_leading(self):
        ws = self._page(19, 20)
        spans = render.window(ws, [7])
        shown = sum(hi - lo + 1 for lo, hi in spans)
        # Bounded both ways. `shown < 20` alone passes when the page has
        # collapsed to a single band, because one band is also under 20.
        assert 1 < shown < 20, (
            f"the window showed {shown} of 20 bands, so either it is the "
            f"whole document or the page collapsed into one")

    def test_an_inline_span_at_another_size_is_one_line(self):
        # Two fragments that overlap are one visual line. Merging on
        # overlap keeps them together without tolerating a gap.
        big = Word("big", left=40, top=20, width=40, height=24,
                   line="L0", line_top=18, line_height=24)
        small = Word("small", left=90, top=24, width=40, height=12,
                     line="L0", line_top=24, line_height=12)
        assert len(render._bands([big, small])) == 1

    def test_without_a_line_box_the_old_clustering_still_runs(self):
        # A producer with no browser to ask reports zero, and the tops are
        # all there is to go on.
        ws = self._page(12, 18, boxes=False)
        assert len(render._bands(ws)) == 20


class TestChallengePages:
    def test_spots_a_bot_wall(self):
        from redactor.dom import is_challenge
        assert is_challenge(
            ["Performing", "security", "verification", "This", "website", "uses", "a", "security", "service", "to", "protect", "against", "malicious", "bots"])

    def test_spots_a_cloudflare_interstitial(self):
        from redactor.dom import is_challenge
        assert is_challenge(["Just", "a", "moment", "...", "Enable", "JavaScript", "and", "cookies", "to", "continue"])

    def test_leaves_an_ordinary_page_alone(self):
        from redactor.dom import is_challenge
        assert not is_challenge(MOBY)

    def test_only_looks_at_the_opening(self):
        from redactor.dom import is_challenge
        # the phrase appearing deep in a long article is not a challenge
        assert not is_challenge(MOBY * 3 + ["just", "a", "moment"])


class TestSectionReachesTheReader:
    def test_erase_page_passes_the_section_to_the_reader(
            self, monkeypatch, tmp_path):
        from redactor import agent, dom
        seen = {}

        def fake_read(url, png, **kw):
            seen.update(kw)
            return

        monkeypatch.setattr(dom, "read", fake_read)
        # Steel has to be stubbed too, or the stub above only moves where
        # the test goes out to the network. Measured unstubbed, from a test
        # about an argument being passed: a second Chromium launch against
        # example.com.
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: None)
        monkeypatch.setattr(agent, "MIN_WORDS", 1)
        agent.erase_page("https://example.com", out=tmp_path, section="§ 107")
        assert seen.get("section") == "§ 107"


class TestBudgetFallthrough:
    def _page(self):
        from redactor.source import Word
        src = ("I thought I would sail about a little and see the watery "
               "part of the world ") * 12
        return [Word(t, left=0, top=0, width=9, height=9, line=f"P-{i // 11}")
                for i, t in enumerate(src.split())]

    def test_a_spent_budget_still_reaches_an_easier_form(self):
        from redactor import ladder
        w = self._page()
        assert ladder.climb(w, max_runs=2) is not None
        # metered rungs get nothing, but a syllabic one needs no sampling budget
        fallen = ladder.climb(w, max_runs=2, budget_s=0.0)
        assert fallen is not None
        assert fallen.metered is False

    def test_the_budget_is_per_rung(self):
        import inspect

        from redactor import ladder
        body = inspect.getsource(ladder.climb)
        # the deadline is set inside the loop over rungs, not before it
        assert body.index("for name in rungs") < body.index("deadline =")


class TestFormVariety:
    """The gallery held two forms out of ten, and eight were unreachable."""

    def test_an_unseen_form_is_tried_before_a_seen_one(self):
        from redactor import ladder
        got = ladder.order(["pentameter", "ballad"])
        assert got.index("haiku") < got.index("pentameter")
        assert got.index("quatrain") < got.index("ballad")

    def test_the_unseen_forms_keep_ladder_order_among_themselves(self):
        """Hardest first still, so variety does not cost difficulty."""
        from redactor import ladder
        got = ladder.order(["pentameter"])
        unseen = [r for r in ladder.RUNGS if r != "pentameter"]
        assert list(got[:len(unseen)]) == unseen

    def test_an_empty_gallery_climbs_the_ordinary_ladder(self):
        from redactor import ladder
        assert ladder.order([]) == ladder.RUNGS

    def test_a_gallery_holding_everything_climbs_the_ordinary_ladder(self):
        from redactor import ladder
        assert ladder.order(ladder.RUNGS) == ladder.RUNGS

    def test_the_form_is_read_off_the_gallery(self):
        from redactor import agent
        body = ('## 2026-11-28-003026\n\n```\nand shake it\n```\n\n'
                'ballad, from <https://example.com/a>. [Full entry](x)\n\n---\n'
                '## 2026-11-27-204249\n\n'
                'pentameter, from <https://example.com/b>. [Full entry](y)\n')
        assert agent.forms_in(body) == ["ballad", "pentameter"]
        assert agent.erased_in(body) == {"https://example.com/a",
                                         "https://example.com/b"}

    def test_climb_honours_the_order_it_is_given(self):
        """A page admitting several forms returns the one asked for first."""
        from redactor import ladder
        from redactor.source import Word
        text = ("the quick brown fox jumps over a lazy dog and then the dog "
                "wakes up to chase the cat around a tree in the yard today "
                "before the sun goes down behind a hill of grass and stone")
        ws = [Word(t, left=10 + 40 * i, top=0, width=30, height=12, line="L0")
              for i, t in enumerate(text.split())]
        hardest = ladder.climb(ws, budget_s=5.0)
        asked = ladder.climb(ws, budget_s=5.0,
                             rungs=("haiku", *ladder.RUNGS))
        # Unconditional: a guard here would let the test pass on a day the
        # fixture stopped admitting either form, which is the day it matters.
        assert hardest is not None and asked is not None
        assert hardest.form == "ballad", hardest.form
        assert asked.form == "haiku", asked.form


class TestFluidColor:
    """The whiteout tone is mixed from the page rather than fixed.

    The numbers come from the work the look is taken from: a scan of Mary
    Ruefle's *A Little White Shadow*, where the paper reads (237,212,188) and
    the correction fluid over it (244,240,242).
    """

    RUEFLE_PAPER = (237, 212, 188)
    RUEFLE_FLUID = (244, 240, 242)

    def test_reproduces_the_reference(self):
        mixed = render.fluid_color(self.RUEFLE_PAPER)
        got = tuple(int(mixed[i:i + 2], 16) for i in (1, 3, 5))
        assert all(abs(a - b) <= 4 for a, b in zip(got, self.RUEFLE_FLUID, strict=False)), got

    def test_takes_the_color_out(self):
        r, g, b = (int(render.fluid_color(self.RUEFLE_PAPER)[i:i + 2], 16)
                   for i in (1, 3, 5))
        assert max(r, g, b) - min(r, g, b) < 10

    def test_lightens_ordinary_paper(self):
        paper = (200, 190, 180)
        fluid = int(render.fluid_color(paper)[1:3], 16)
        assert fluid > paper[0]

    @pytest.mark.parametrize("paper", [
        (255, 255, 255), (250, 250, 240), (237, 212, 188), (200, 190, 180),
        (128, 128, 128), (26, 26, 30), (0, 0, 0), (255, 0, 0), (10, 40, 90),
    ])
    def test_is_never_darker_than_the_paper(self, paper):
        """The invariant the look depends on.

        Fluid sits on top of a page and catches more light than the page. Mix
        it darker and the eye reads the result backwards: the covered column
        becomes a wash and the paper around each surviving word becomes the
        brightest thing on the page, so the erasure looks applied to the words
        that were kept.
        """
        fluid = tuple(int(render.fluid_color(paper)[i:i + 2], 16)
                      for i in (1, 3, 5))
        assert sum(fluid) >= sum(paper), f"{paper} -> {fluid} is darker"

    def test_white_paper_gets_white_fluid(self):
        """Nowhere lighter to go, so the stroke reads by its edges and its
        texture. Blank where words went is right; painted over the words that
        stayed is not."""
        assert render.fluid_color((255, 255, 255)) == "#ffffff"

    def test_handles_a_dark_page(self):
        fluid = int(render.fluid_color((20, 20, 24))[1:3], 16)
        assert fluid > 20


class TestTheEdgeShadowComesFromThePaper:
    """`test_white_paper_gets_white_fluid` says a stroke on a white page has
    to read by its edges. This is that edge.

    Measured on a 17px fixture before it existed: paper ran 242 to 250 and
    the fluid over it 242 to 255, so the stroke's whole range sat inside the
    paper's and the mark read as a slightly cleaner rectangle.
    """

    PAPER = (250, 248, 242)

    def rgb(self, bg):
        return tuple(int(render.shadow_color(bg)[i:i + 2], 16)
                     for i in (1, 3, 5))

    def test_the_shadow_is_darker_than_the_paper(self):
        assert all(a < b for a, b in zip(self.rgb(self.PAPER), self.PAPER,
                                         strict=True))

    def test_a_near_white_paper_does_not_turn_to_gold(self):
        """HLS saturation of a near-white colour is high, and it reads
        neutral only by being light. Darkened at its own saturation,
        (250, 248, 242) comes out #b99d49."""
        r, g, b = self.rgb(self.PAPER)
        assert max(r, g, b) - min(r, g, b) < 40, "shadow is too colourful"

    def test_it_keeps_the_paper_in_the_family(self):
        """A warm page gets a warm shadow and a cool page a cool one, the
        way `fluid_color` keeps the fluid in the paper's family."""
        warm = self.rgb((237, 212, 188))
        cool = self.rgb((240, 240, 250))
        assert warm[0] > warm[2], "warm paper, warm shadow"
        assert cool[2] > cool[0], "cool paper, cool shadow"

    def test_a_dark_page_keeps_a_shadow(self):
        """Scaled lightness rather than subtracted, or a dark page clamps
        to black and the edge disappears where it is needed most."""
        assert self.rgb((32, 32, 36)) > (0, 0, 0)

    def test_white_paper_gets_a_neutral_shadow(self):
        r, g, b = self.rgb((255, 255, 255))
        assert r == g == b
        assert 0 < r < 255


def laid_out(tokens, per_line: int = 8, pitch: int = 20):
    """Words with boxes, which is what every renderer entry point needs."""
    out = []
    for i, t in enumerate(tokens):
        row, col = divmod(i, per_line)
        out.append(Word(t, left=10 + col * 60, top=20 + row * pitch,
                        width=50, height=12, line=f"l{row}",
                        line_top=20 + row * pitch, line_height=pitch - 2))
    return out


class TestFindChrome:
    def test_a_pinned_binary_wins(self, tmp_path):
        exe = tmp_path / "chrome"
        exe.write_text("")
        assert render.find_chrome({"REDACTOR_CHROME": str(exe)}) == str(exe)

    def test_a_pinned_binary_that_is_not_there_says_so(self, tmp_path):
        """Falling through to a found browser would render with a build the
        caller did not ask for, and the seed names a build."""
        with pytest.raises(RuntimeError, match="REDACTOR_CHROME"):
            render.find_chrome({"REDACTOR_CHROME": str(tmp_path / "nope")})

    def test_nothing_found_names_where_it_looked(self, monkeypatch):
        monkeypatch.setattr(render.shutil, "which", lambda name: None)
        monkeypatch.setattr(render, "CHROME_APPS", ())
        with pytest.raises(RuntimeError, match="REDACTOR_CHROME"):
            render.find_chrome({})


class TestTheTwoEnginesAgreeOnWhereTheMarksGo:
    """One geometry, computed once in `_stroke_boxes`.

    A copy in each engine is a copy that drifts, and then a seed names two
    different pages depending on who drew it.
    """

    def test_an_unknown_engine_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="unknown engine"):
            render.erase(tmp_path / "p.png", laid_out(MOBY), [0],
                         tmp_path / "out.png", engine="watercolour")

    def test_both_engines_ask_the_same_function_for_the_boxes(self):
        """A regression guard on the split: if either engine grows its own
        box arithmetic this stops being true and nothing else would say so."""
        import inspect
        for fn in (render._whiteout, render._black, render._browser):
            src = inspect.getsource(fn)
            assert "_stroke_boxes" in src or "_strokes" in src, \
                f"{fn.__name__} draws marks without the shared geometry"


class TestTheBrowserEngineRefusesToCopyThePageThrough:
    """`page_size` answering (0, 0) and `_whiteout` falling back to
    `shutil.copyfile` are both bugs this project has already shipped, and
    both looked like a clean exit."""

    def _page(self, tmp_path):
        png = tmp_path / "p.png"
        png.write_bytes(b"x")
        return png

    def test_an_empty_screenshot_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(render, "page_size", lambda *a, **k: (600, 400))
        monkeypatch.setattr(render, "page_background",
                            lambda *a, **k: (250, 250, 240))
        monkeypatch.setattr(render.subprocess, "run",
                            lambda *a, **k: _Ran(""))
        png = self._page(tmp_path)
        with pytest.raises(RuntimeError, match="drew nothing"):
            render.erase(png, laid_out(MOBY), [0], tmp_path / "out.png",
                         engine="browser", chrome="/bin/true")

    def test_the_generated_document_does_not_stay_behind(
            self, tmp_path, monkeypatch):
        monkeypatch.setattr(render, "page_size", lambda *a, **k: (600, 400))
        monkeypatch.setattr(render, "page_background",
                            lambda *a, **k: (250, 250, 240))

        def draw(args, **kw):
            Path(str(args[-2]).removeprefix("--screenshot=")).write_bytes(b"i")
            return _Ran("")

        monkeypatch.setattr(render.subprocess, "run", draw)
        png = self._page(tmp_path)
        render.erase(png, laid_out(MOBY), [0], tmp_path / "out.png",
                     engine="browser", chrome="/bin/true")
        assert not list(tmp_path.glob("_overlay*.html")), \
            "the document is scaffolding, not output"


class _Ran:
    def __init__(self, stderr):
        self.stderr, self.stdout, self.returncode = stderr, "", 0


class TestErase:
    def test_rejects_an_unknown_style(self):
        with pytest.raises(ValueError, match="unknown style"):
            render.erase(Path("x.png"), [], [], Path("y.png"), style="scribble")

    def test_needs_positioned_words(self):
        with pytest.raises(ValueError, match="positioned"):
            render.column([Word("unplaced")])


def glyph_marks(left: int, top: int, width: int, height: int,
                stem: int = 3, gap: int = 3) -> list[str]:
    """Draw arguments for something word-shaped rather than a solid bar.

    A fixture word used to be one filled rectangle the size of its own box,
    and a solid region has a standard deviation of zero. Every measurement
    taken inside such a box therefore read the same covered as uncovered,
    and the suite could not tell this renderer from one that copies the
    page: replacing the whole of `erase` with `shutil.copyfile` passed all
    291 tests. Strokes of ink with paper between them give a box real
    variance to lose.
    """
    out, x = [], left
    while x + stem <= left + width:
        out += ["-draw", f"rectangle {x},{top} {x + stem - 1},{top + height}"]
        x += stem + gap
    return out


@needs_magick
class TestErasePixels:
    """Whatever the style, a word the poem does not keep must not survive."""

    def page(self, tmp_path):
        """Two dark bars on tan paper, standing in for two words."""
        png = tmp_path / "page.png"
        subprocess.run(
            ["magick", "-size", "400x120", "xc:#edd4bc", "-fill", "#2a2018",
             *glyph_marks(40, 40, 100, 24),
             *glyph_marks(240, 40, 100, 24), str(png)], check=True)
        return png, [Word("kept", left=40, top=40, width=100, height=24, line="1"),
                     Word("gone", left=240, top=40, width=100, height=24, line="1")]

    def contrast(self, png, box, around=10):
        """Spread of tone over a word and the paper around it.

        Not darkness: a black bar laid over a word is as dark as the word was,
        so darkness cannot tell a covered word from an uncovered one. What
        covering a word destroys is the difference between its ink and the page
        it sits on, whatever color it was covered with.
        """
        x0, y0, x1, y1 = (box[0] - around, box[1] - around,
                          box[2] + around, box[3] + around)
        out = subprocess.run(
            ["magick", str(png), "-crop", f"{x1 - x0}x{y1 - y0}+{x0}+{y0}",
             "+repage", "-colorspace", "Gray",
             "-format", "%[fx:standard_deviation]", "info:"],
            capture_output=True, text=True, check=True).stdout
        return float(out)

    def lines_page(self, tmp_path, n=20, pitch=18, h=12):
        """A page of type, so keeping one line leaves nineteen to cover.

        The two-word fixture cannot catch coverage narrowed to the poem's own
        lines, because both its words sit on the one line and there is nothing
        else to narrow away.
        """
        png = tmp_path / "lines.png"
        draw = []
        for i in range(n):
            y = 20 + i * pitch
            draw += glyph_marks(40, y, 200, h)
        subprocess.run(["magick", "-size", f"400x{20 + n * pitch + 20}",
                        "xc:#edd4bc", "-fill", "#2a2018", *draw, str(png)],
                       check=True)
        return (png,
                [Word(f"w{i}", left=40, top=20 + i * pitch, width=200,
                      height=h, line=f"L{i}") for i in range(n)],
                20 + n * pitch + 20)

    def live_rows(self, png, h=12):
        """Row bands whose spread still reads as ink on paper.

        Only good for showing that a fixture is a page of type. It cannot
        judge a finished render any more: the fluid goes on in strokes now,
        and a stroke has two edges against bare paper, so a band carrying
        nothing but correction fluid reads as high-spread. A render is
        judged by `survivors`, which asks the question directly.

        Cropped to tiles in one call, because `-format` over the resulting
        sequence prints a line per tile. A call per band put four minutes on
        the suite.
        """
        w = subprocess.run(["magick", "identify", "-format", "%w", str(png)],
                           capture_output=True, text=True, check=True).stdout
        spread = subprocess.run(
            ["magick", str(png), "-crop", f"{w}x{h}", "+repage",
             "-colorspace", "Gray", "-format", "%[fx:standard_deviation]\n",
             "info:"], capture_output=True, text=True, check=True).stdout
        return sum(1 for line in spread.split() if float(line) > 0.15)

    def survivors(self, monkeypatch, png, ws, keep, dest, style):
        """Erased words still legible in the render, by their own boxes.

        Framing is turned off so the words keep the coordinates they were
        measured at. Asking per box rather than per row is what makes one
        question answerable for both styles: an opaque bar and a stroke of
        fluid destroy the same thing, the difference between a word's ink
        and the paper under it.
        """
        monkeypatch.setattr(render, "_frame",
                            lambda rendered, *a, **k: rendered)
        out = render.erase(png, ws, keep, dest, style=style, seed=1)
        left = []
        for i, word in enumerate(ws):
            if i in keep:
                continue
            box = (word.left, word.top,
                   word.left + word.width, word.top + word.height)
            if self.contrast(out, box, around=0) > 0.06:
                left.append(word.text)
        return out, left

    def type_pixels(self, png, lo=20, hi=60):
        """Pixels at the fixture's own ink value.

        Narrow on purpose. `ink` counts everything darker than 120, which
        cannot tell a black bar from the type beneath it. This fixture
        draws type at #2a2018, grey 34, against paper at 217, a bar at 0
        and fluid near 250, so a window around 34 reads surviving type in
        either style.
        """
        hist = subprocess.run(
            ["magick", str(png), "-colorspace", "Gray", "-depth", "8",
             "-format", "%c", "histogram:info:"], capture_output=True,
            text=True, check=True).stdout
        total = 0
        for line in hist.splitlines():
            if "gray(" not in line:
                continue
            count = int(line.strip().split(":")[0])
            value = int(line.split("gray(")[1].split(")")[0])
            if lo <= value <= hi:
                total += count
        return total

    @pytest.mark.parametrize("style", ["black", "whiteout"])
    def test_a_poem_on_one_line_leaves_nothing_else_readable(self, tmp_path,
                                                             style):
        """Judged on the framed image, which is what a reader is handed.

        The window decides how much page gets covered, and it stops
        growing once it would show a long empty stretch. Lines outside it
        take no stroke, and the crop then removes them. An earlier version
        of this test turned framing off and asked for coverage at the
        original coordinates, which asserts the opposite and started
        failing the day that cap arrived.

        Counting ink at the fixture's own value rather than below a
        threshold, because a black bar is darker than the type it covers.
        """
        png, ws, _ = self.lines_page(tmp_path)
        assert self.live_rows(png) > 20, "fixture is not a page of type"
        kept = ws[1]
        alone = tmp_path / "alone.png"
        subprocess.run(["magick", str(png), "-crop",
                        f"{kept.width}x{kept.height}+{kept.left}+{kept.top}",
                        "+repage", str(alone)], check=True)
        whole, keptink = self.type_pixels(png), self.type_pixels(alone)
        assert whole > keptink * 5, "fixture has too little to cover"

        out = render.erase(png, ws, [1], tmp_path / f"lines_{style}.png",
                           style=style, seed=1)
        survived = self.type_pixels(out)
        assert survived <= keptink * 1.2, (
            f"{style} left {survived} pixels of type where the kept line "
            f"holds {keptink}")

    def illustrated(self, tmp_path):
        """A page of type with a picture set into the text column.

        The picture carries no word box, which is what makes it a picture
        as far as this module is concerned. It has to sit inside the
        column, with type on the lines above and below it and on either
        side of it on its own lines. Beside the column it proved nothing:
        the wash this test is named against covered the column only, so a
        plate outside it came through untouched and the test passed
        against the bug. Measured, the drift against the old renderer was
        exactly 0.0.
        """
        png = tmp_path / "illustrated.png"
        pitch, h = 18, 12
        art = (150, 92, 270, 184)
        draw, words = [], []
        for i in range(16):
            y = 20 + i * pitch
            if art[1] - h <= y <= art[3]:
                for left, width in ((40, 100), (280, 100)):
                    draw += glyph_marks(left, y, width, h)
                    words.append(Word(f"w{i}x{left}", left=left, top=y,
                                      width=width, height=h, line=f"L{i}"))
            else:
                draw += glyph_marks(40, y, 340, h)
                words.append(Word(f"w{i}", left=40, top=y, width=340,
                                  height=h, line=f"L{i}"))
        subprocess.run(["magick", "-size", f"420x{20 + 16 * pitch + 20}",
                        "xc:#edd4bc", "-fill", "#2a2018", *draw,
                        "-fill", "#8c2f39",
                        "-draw", "rectangle {},{} {},{}".format(*art),
                        str(png)], check=True)
        return png, words, art

    def test_a_picture_is_not_painted_over(self, tmp_path, monkeypatch):
        """Fluid goes where a word was, and nowhere else.

        The column used to be covered in one pass, so anything sharing it
        came out white: figures, rules, interface. In the book the fluid
        goes around the pasted plates. Measured here on the picture's own
        pixels, which must come through the render untouched.
        """
        png, ws, art = self.illustrated(tmp_path)
        # Without this the plate can sit clear of every stroke the renderer
        # could possibly draw, and the assertion below holds for a renderer
        # that washes the whole column.
        assert min(w.left for w in ws) < art[0] and \
            art[2] < max(w.left + w.width for w in ws), (
                "the plate has to be inside the text column to prove "
                "anything")
        assert any(w.top < art[1] for w in ws) and \
            any(w.top > art[3] for w in ws), (
                "the plate needs type above and below it")
        monkeypatch.setattr(render, "_frame",
                            lambda rendered, *a, **k: rendered)
        out = render.erase(png, ws, [3], tmp_path / "art.png",
                           style="whiteout", seed=1)
        inside = (f"{art[2] - art[0] - 8}x{art[3] - art[1] - 8}"
                  f"+{art[0] + 4}+{art[1] + 4}")
        before, after = (subprocess.run(
            ["magick", str(f), "-crop", inside, "+repage",
             "-format", "%[fx:mean.r] %[fx:mean.g] %[fx:mean.b]", "info:"],
            capture_output=True, text=True, check=True).stdout.split()
            for f in (png, out))
        drift = max(abs(float(a) - float(b)) for a, b in zip(before, after, strict=True))
        assert drift < 0.01, f"the picture was painted over: {before} -> {after}"

    def test_two_covered_lines_keep_the_paper_between_them(self, tmp_path,
                                                           monkeypatch):
        """Strokes, not a slab. The gap between two lines stays paper.

        This is the whole difference between brushing a page and filling a
        rectangle. With the column covered in one pass there was no gap to
        measure, and the page read as a blank panel.
        """
        png, ws, _ = self.lines_page(tmp_path, n=6, pitch=18, h=12)
        monkeypatch.setattr(render, "_frame",
                            lambda rendered, *a, **k: rendered)
        out = render.erase(png, ws, [0], tmp_path / "gap.png",
                           style="whiteout", seed=1)
        # The middle row of the leading between the covered words on lines 2
        # and 3. One row, because that is what a tight page leaves: the
        # fixture sets 12px type on an 18px pitch, and the stroke is allowed
        # a quarter of the remainder at each end.
        gap = subprocess.run(
            ["magick", str(out), "-crop", "200x1+40+53", "+repage",
             "-format", "%[fx:mean.r] %[fx:mean.g] %[fx:mean.b]", "info:"],
            capture_output=True, text=True, check=True).stdout.split()
        paper = subprocess.run(
            ["magick", str(out), "-crop", "20x1+300+53", "+repage",
             "-format", "%[fx:mean.r] %[fx:mean.g] %[fx:mean.b]", "info:"],
            capture_output=True, text=True, check=True).stdout.split()
        drift = max(abs(float(a) - float(b))
                    for a, b in zip(gap, paper, strict=True))
        assert drift < 0.05, \
            f"the gap between two strokes was painted: {gap} vs paper {paper}"

    def ink(self, png, darker_than=120):
        """Pixels still as dark as the fixture's type."""
        hist = subprocess.run(
            ["magick", str(png), "-colorspace", "Gray", "-depth", "8",
             "-format", "%c", "histogram:info:"], capture_output=True,
            text=True, check=True).stdout
        total = 0
        for line in hist.splitlines():
            if "gray(" not in line:
                continue
            count = int(line.strip().split(":")[0])
            value = int(line.split("gray(")[1].split(")")[0])
            if value < darker_than:
                total += count
        return total

    def test_the_band_covers_everything_the_crop_shows(self, tmp_path):
        """A page longer than the window, so the covered band is a strip.

        Judged on the framed image, which is the thing a reader sees.
        Restricting the sweep to the band instead would ask the band
        whether the band was right: a short one could then never fail.
        Counting ink across the whole crop needs no coordinates and no
        help from the code under test. Whiteout only, because a black bar
        is as dark as the type it covers and darkness cannot tell them
        apart.
        """
        png, ws, height = self.lines_page(tmp_path, n=32)
        band = render.covered(render._bands(ws), render.window(ws, [16]),
                              height, render.text_unit(ws))
        assert band != (0, height), "fixture stopped clamping the band"
        out = render.erase(png, ws, [16], tmp_path / "band.png",
                           style="whiteout", seed=1)
        kept = ws[16]
        alone = tmp_path / "alone.png"
        subprocess.run(["magick", str(png), "-crop",
                        f"{kept.width}x{kept.height}+{kept.left}+{kept.top}",
                        "+repage", str(alone)], check=True)
        assert self.ink(out) <= self.ink(alone) * 1.2, (
            "the crop shows ink the poem does not keep: "
            f"{self.ink(out)} dark pixels against the kept word's "
            f"{self.ink(alone)}")

    @pytest.mark.parametrize("style", ["black", "whiteout"])
    def test_the_erased_word_goes_and_the_kept_word_stays(self, tmp_path, style,
                                                          monkeypatch):
        png, ws = self.page(tmp_path)
        # Framing off, so the two words keep the coordinates they were
        # measured at. Before both styles marked one run at a time, a style
        # covered the whole column and any crop of it was covered too, so
        # reading post-frame coordinates as if they were page coordinates
        # happened to give the right answer.
        monkeypatch.setattr(render, "_frame",
                            lambda rendered, *a, **k: rendered)
        dest = render.erase(png, ws, [0], tmp_path / "out.png", style=style,
                            seed=1)
        assert self.contrast(dest, (40, 40, 140, 64)) > 0.15, "kept word lost"
        # The erased word is judged on its own box. Sampling the paper
        # around it was fine when a style filled the whole column, and says
        # nothing now that both styles mark one run at a time: what the
        # padding picks up is the edge of the mark against bare paper, which
        # is the look rather than a word that got away.
        assert self.contrast(dest, (240, 40, 340, 64), around=0) < 0.06, \
            "erased word survived"

    def test_whiteout_is_mixed_from_the_page(self, tmp_path):
        png, ws = self.page(tmp_path)
        box = render.column(ws)
        assert render.page_background(png, box) == (237, 212, 188)

    def test_the_same_seed_renders_the_same_page(self, tmp_path):
        png, ws = self.page(tmp_path)
        a = render.erase(png, ws, [0], tmp_path / "a.png", style="whiteout", seed=3)
        b = render.erase(png, ws, [0], tmp_path / "b.png", style="whiteout", seed=3)
        # `compare -metric AE` reports "N (normalised)"; the count is the first
        # field.
        differing = subprocess.run(
            ["magick", "compare", "-metric", "AE", str(a), str(b), "null:"],
            capture_output=True, text=True,
            # `compare` exits non-zero precisely when the images differ, which
            # is the result being read rather than a failure to run.
            check=False).stderr.strip().split()[0]
        assert differing == "0", f"{differing} pixels differ between seeds"


class TestFraming:
    def _spread(self, tops):
        from redactor.source import Word
        return [Word("w", left=10, top=t, width=40, height=12, line=f"P-{t}")
                for t in tops]

    def _calls(self, monkeypatch, tmp_path, tops, keep, height):
        from redactor import render
        calls = []
        monkeypatch.setattr(render, "_run", calls.append)
        monkeypatch.setattr(render, "page_height", lambda *a, **k: height)
        render._frame(tmp_path / "r.png", self._spread(tops), keep,
                      (0, 0, 500, height), "magick")
        return calls

    def test_a_poem_in_the_middle_of_a_page_is_one_crop(self, monkeypatch,
                                                        tmp_path):
        calls = self._calls(monkeypatch, tmp_path,
                            [n * 30 for n in range(40)], [20], 9000)
        assert len([c for c in calls if "-crop" in c]) == 1
        assert not any("-append" in c for c in calls)

    def test_a_poem_spread_down_a_long_page_is_stacked(self, monkeypatch,
                                                       tmp_path):
        """The ballad whose halves sat 2,000 pixels apart."""
        calls = self._calls(monkeypatch, tmp_path,
                            [n * 30 for n in range(200)], [0, 199], 9000)
        assert len([c for c in calls if "-crop" in c]) == 2
        assert any("-append" in c for c in calls)

    def test_each_band_carries_the_page_around_the_poem(self, monkeypatch,
                                                        tmp_path):
        """What the old framing got wrong: a band cut to the glyphs.

        Three line pitches is the floor here: the window gives each band
        `EMPTY_RUN // 2` lines on the end that faces the other, because the
        two meet in the stacked image.
        """
        calls = self._calls(monkeypatch, tmp_path,
                            [n * 30 for n in range(200)], [0, 199], 9000)
        for c in calls:
            if "-crop" not in c:
                continue
            geom = c[c.index("-crop") + 1]
            assert int(geom.split("x")[1].split("+")[0]) >= 3 * 30

    def test_the_bands_stay_in_page_coordinates(self, monkeypatch, tmp_path):
        """Both styles composite onto the page, so a band needs no shift."""
        calls = self._calls(monkeypatch, tmp_path,
                            [n * 30 for n in range(200)], [0, 199], 9000)
        origins = [int(c[c.index("-crop") + 1].split("+")[2])
                   for c in calls if "-crop" in c]
        assert origins[0] == 0
        assert origins[1] > 5000



@needs_magick
class TestTheMarksLeaveTheRestAlone:
    """What a stroke must not touch: a kept word, or the line below."""

    def dom_page(self, tmp_path, h=19, pitch=22, n=12):
        """Line boxes, the shape the DOM reader reports.

        `getBoundingClientRect` returns the inline line box, about 1.15em,
        so a word's height already holds most of the leading. Sizing the
        overshoot from that height left nothing between two lines, and ten
        covered lines drew as one stroke.
        """
        png = tmp_path / "dom.png"
        draw = []
        for i in range(n):
            y = 20 + i * pitch
            draw += glyph_marks(40, y + 4, 380, h - 8)
        subprocess.run(["magick", "-size", f"520x{20 + n * pitch + 20}",
                        "xc:#f6f6ef", "-fill", "#222018", *draw, str(png)],
                       check=True)
        return png, [Word(f"w{i}", left=40, top=20 + i * pitch, width=380,
                          height=h, line=f"L{i}") for i in range(n)]

    def rows_of_paper(self, png, x=430):
        """Rows at `x` that still look like bare paper.

        Read to the right of the type, where only a stroke's overshoot can
        reach, so a run of paper rows means the strokes are separate.
        """
        out = subprocess.run(
            ["magick", str(png), "-crop", f"1x{10_000}+{x}+0", "+repage",
             "-colorspace", "Gray", "-depth", "8", "txt:-"],
            capture_output=True, text=True, check=True).stdout
        return [int(ln.split("gray(")[1].split(")")[0])
                for ln in out.splitlines() if "gray(" in ln]

    @pytest.mark.parametrize("pitch", [20, 21, 22, 24, 28])
    def test_strokes_stay_separate_at_dom_leading(self, tmp_path, monkeypatch,
                                                  pitch):
        png, ws = self.dom_page(tmp_path, h=19, pitch=pitch)
        monkeypatch.setattr(render, "_frame",
                            lambda rendered, *a, **k: rendered)
        out = render.erase(png, ws, [4], tmp_path / f"s{pitch}.png",
                           style="black", seed=1)
        # Count the separate dark runs down one column inside the strokes.
        col = self.rows_of_paper(out, x=200)
        runs = sum(1 for a, b in itertools.pairwise(col)
                   if a >= 128 > b)
        assert runs >= 10, \
            f"ten covered lines drew as {runs} strokes at pitch {pitch}"

    @pytest.mark.parametrize("style", ["black", "whiteout"])
    def test_a_kept_word_is_not_touched_at_all(self, tmp_path, monkeypatch,
                                               style):
        """Measured before the mask subtracted them: a kept word came back
        as `orush`, its stem taken by the stroke on the word before it."""
        png = tmp_path / "tight.png"
        texts = ["the", "white", "shadow", "shall", "fall", "on", "brush"]
        words, x, draw = [], 40, []
        for t in texts:
            w = 11 * len(t)
            draw += glyph_marks(x, 24, w, 14)
            words.append(Word(t, left=x, top=20, width=w, height=20,
                              line="L0"))
            x += w + 1          # one pixel of gap, the measured worst case
        subprocess.run(["magick", "-size", f"{x + 40}x80", "xc:#f6f6ef",
                        "-fill", "#222018", *draw, str(png)], check=True)
        keep = [1, 6]
        monkeypatch.setattr(render, "_frame",
                            lambda rendered, *a, **k: rendered)
        out = render.erase(png, words, keep, tmp_path / f"k_{style}.png",
                           style=style, seed=1)
        for i in keep:
            w = words[i]
            box = f"{w.width}x{w.height}+{w.left}+{w.top}"
            differing = subprocess.run(
                ["magick", "compare", "-metric", "AE",
                 f"{png}[{box}]", f"{out}[{box}]", "null:"],
                capture_output=True, text=True, check=False).stderr.strip()
            assert differing.split()[0] in ("0", "0.0"), \
                f"{style} changed {differing} pixels of the kept word {w.text!r}"


class TestAnUnreadablePageIsNotAnEmptyOne:
    """Failing to measure the page must not look like a page with nothing
    to cover.

    It answered (0, 0), which reads downstream as a band of no rows: no
    word fell inside it, no stroke was drawn, and the caller copied the
    original page out as the finished erasure. Measured byte-identical to
    the input in both styles, exit status zero, nothing logged, and the
    agent publishes whatever `erase` hands back.

    Ungated at the class, because the two measurement tests now read a
    header instead of shelling a binary and they are the ones guarding
    the (0, 0) regression. The third still draws its fixture with
    ImageMagick and carries the mark itself.
    """

    def test_page_size_raises_on_something_that_is_not_an_image(self,
                                                                tmp_path):
        junk = tmp_path / "truncated.png"
        junk.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
        with pytest.raises(RuntimeError):
            render.page_size(junk)

    def test_page_height_raises_too(self, tmp_path):
        junk = tmp_path / "junk.png"
        junk.write_text("not a png")
        with pytest.raises(RuntimeError):
            render.page_height(junk)

    @needs_magick
    def test_erase_refuses_rather_than_copying_the_page(self, tmp_path,
                                                        monkeypatch):
        png = tmp_path / "page.png"
        subprocess.run(["magick", "-size", "300x80", "xc:#edd4bc", "-fill",
                        "#2a2018", "-draw", "rectangle 20,30 120,50",
                        "-draw", "rectangle 150,30 260,50", str(png)],
                       check=True)
        ws = [Word("kept", left=20, top=30, width=100, height=20, line="1"),
              Word("gone", left=150, top=30, width=110, height=20, line="1")]
        monkeypatch.setattr(render, "page_size",
                            lambda *a, **k: (_ for _ in ()).throw(
                                RuntimeError("identify failed")))
        with pytest.raises(RuntimeError):
            render.erase(png, ws, [0], tmp_path / "out.png", style="whiteout")


class TestThePaperColorSurvivesTheEdgeOfThePage:
    """A sample box reaching past the capture must read paper, not pad.

    The shell-out clamped the crop to the image and got this for free.
    `Image.crop` instead pads the missing region with zeroes, and on a
    light page that pad takes the mode outright, so the answer flips from
    the paper's colour to black. `fluid_color` mixes the stroke from this
    one value, so the whole render would have come back painted in
    black-derived fluid with nothing raised and every other test green.

    Measured across the five sample pages in `docs/`: seven of ten boxes
    straddling an edge answered (0, 0, 0) unclamped.
    """

    def _page(self, tmp_path, color=(237, 212, 188)):
        from PIL import Image

        png = tmp_path / "page.png"
        Image.new("RGB", (60, 40), color).save(png)
        return png

    def test_a_box_past_the_right_and_bottom_reads_the_paper(self, tmp_path):
        from redactor import render

        png = self._page(tmp_path)
        # Starts inside the page and runs well past two of its edges. A
        # failure here is the pad winning the mode, which shows up as a
        # colour the page does not contain.
        got = render.page_background(png, (50, 30, 400, 300))
        assert got == (237, 212, 188), got

    def test_a_box_wholly_outside_the_page_does_not_invent_a_color(self,
                                                                  tmp_path):
        from redactor import render

        png = self._page(tmp_path)
        # Clamps to an empty crop. White is the documented answer for
        # having nothing to sample, and it must not be black, which would
        # be read as a dark page and mix a dark fluid.
        assert render.page_background(png, (200, 200, 300, 300)) \
            == (255, 255, 255)

    def test_a_negative_origin_is_clamped_rather_than_wrapped(self, tmp_path):
        from redactor import render

        png = self._page(tmp_path)
        assert render.page_background(png, (-50, -50, 30, 20)) \
            == (237, 212, 188)


class TestTheModeBreaksTiesTheWayTheHistogramDid:
    """Two colours tied at the mode must resolve to the lower RGB triple.

    The histogram this replaced sorted by colour ascending and the reader
    kept the first row holding the maximum, so the lowest triple won. The
    ordering is lexicographic on (r, g, b) and not by luminance, measured
    by handing ImageMagick a tie between (10,250,250) and the darker
    (200,0,0): it listed the brighter one first.

    Without a test the convention lives only in a comment, and a tie is
    the one case where two correct-looking implementations disagree.
    """

    def _tie(self, tmp_path, a, b):
        from PIL import Image

        png = tmp_path / "tie.png"
        im = Image.new("RGB", (2, 2))
        im.putpixel((0, 0), a)
        im.putpixel((1, 0), a)
        im.putpixel((0, 1), b)
        im.putpixel((1, 1), b)
        im.save(png)
        return png

    def test_the_lower_triple_wins_whichever_order_the_pixels_sit_in(
            self, tmp_path):
        from redactor import render

        lo, hi = (10, 20, 30), (200, 210, 220)
        # Both orderings, because pixel order is what a scan-order
        # implementation would break the tie on.
        first = render.page_background(self._tie(tmp_path, lo, hi),
                                       (0, 0, 2, 2))
        second = render.page_background(self._tie(tmp_path, hi, lo),
                                        (0, 0, 2, 2))
        assert first == second == lo, (first, second)

    def test_the_order_is_lexicographic_and_not_by_luminance(self, tmp_path):
        from redactor import render

        bright_but_low = (10, 250, 250)
        dark_but_high = (200, 0, 0)
        png = self._tie(tmp_path, dark_but_high, bright_but_low)
        # Luminance would pick the dark red. A failure here means the tie
        # is being broken on brightness, which is not what the histogram
        # did.
        assert render.page_background(png, (0, 0, 2, 2)) == bright_but_low


@needs_magick
class TestTheStrokeReachesPastItsOwnWord:
    """A stroke end must clear the displacement applied after it.

    `Displace` runs on the finished mask and can pull an end inwards by up
    to its amplitude. With a pad drawn from zero, an end retreated inside
    the word it was drawn for and left a sliver of that word's ink on the
    page. Whole-box spread cannot see it: a few exposed pixels of a forty
    pixel box stay under any sane threshold, which is why this reads
    columns.
    """

    def test_no_erased_word_keeps_a_column_of_its_ink(self, tmp_path,
                                                      monkeypatch):
        png = tmp_path / "row.png"
        texts = ["which", "is", "the", "white", "shadow", "that", "shall"]
        words, x, draw = [], 40, []
        for t in texts:
            w = 13 * len(t)
            draw += glyph_marks(x, 26, w, 18)
            words.append(Word(t, left=x, top=22, width=w, height=26,
                              line="L0"))
            x += w + 6
        subprocess.run(["magick", "-size", f"{x + 40}x90", "xc:#f6f6ef",
                        "-fill", "#1a1a16", *draw, str(png)], check=True)
        monkeypatch.setattr(render, "_frame",
                            lambda rendered, *a, **k: rendered)

        def darkest_column(image, word):
            out = subprocess.run(
                ["magick", str(image), "-crop",
                 f"{word.width}x{word.height}+{word.left}+{word.top}",
                 "+repage", "-colorspace", "Gray",
                 "-resize", f"{word.width}x1!", "-depth", "8", "txt:-"],
                capture_output=True, text=True, check=True).stdout
            return min(int(ln.split("gray(")[1].split(")")[0])
                       for ln in out.splitlines() if "gray(" in ln)

        keep = [3]
        for seed in range(6):
            out = render.erase(png, words, keep, tmp_path / f"r{seed}.png",
                               style="whiteout", seed=seed)
            for i, word in enumerate(words):
                if i in keep:
                    continue
                # Baseline is 254 on a covered word. The defect this test
                # exists for, a pad of zero letting Displace pull an end
                # inside its own word, measured 184 at the worst seed, so a
                # bar of 120 sat below it and the guard was dead.
                assert darkest_column(out, word) > 250, (
                    f"seed {seed} left a column of {word.text!r} uncovered")


@needs_magick
class TestARunTallerThanTheMedianLineIsStillCovered:
    """A stroke was sized from the page's median leading, not from its own run.

    `tall` came from `pitch` with no floor, so a run whose type is taller
    than the median line got a stroke sized for the body. Measured on one
    40px heading over 12px body at a pitch of 20: the stroke drew 16px and
    left 17 of the heading's 40 rows at full ink, one band above the mark
    and another below. It reads as deliberate, which is why looking at the
    gallery never caught it.

    Rows rather than columns, because `darkest_column` collapses a box
    down its length and a heading covered only through the middle still
    averages light enough to pass that.
    """

    def _page(self, tmp_path, head=40, body=12, pitch=20, lines=16):
        png = tmp_path / "mixed.png"
        words, draw, y = [], [], 0
        draw += glyph_marks(40, 24, 420, head - 8)
        words.append(Word("HEADLINE", left=40, top=20, width=420,
                          height=head, line="H"))
        for i in range(lines):
            y = 20 + head + 30 + i * pitch
            draw += glyph_marks(40, y + 3, 420, body - 4)
            words.append(Word(f"w{i}", left=40, top=y, width=420,
                              height=body, line=f"L{i}"))
        subprocess.run(["magick", "-size", f"520x{y + pitch + 40}",
                        "xc:#f6f6ef", "-fill", "#222018", *draw, str(png)],
                       check=True)
        return png, words

    def _rows(self, image, word):
        out = subprocess.run(
            ["magick", str(image), "-crop",
             f"{word.width}x{word.height}+{word.left}+{word.top}",
             "+repage", "-colorspace", "Gray",
             "-resize", f"1x{word.height}!", "-depth", "8", "txt:-"],
            capture_output=True, text=True, check=True).stdout
        return [int(ln.split("gray(")[1].split(")")[0])
                for ln in out.splitlines() if "gray(" in ln]

    @pytest.mark.parametrize("style", ["whiteout", "black"])
    def test_a_heading_keeps_no_row_of_its_ink(self, tmp_path, monkeypatch,
                                               style):
        # Page coordinates have to survive, and `_frame` moves everything.
        monkeypatch.setattr(render, "_frame",
                            lambda rendered, *a, **k: rendered)
        png, words = self._page(tmp_path)
        heading = words[0]
        pitch = words[2].top - words[1].top
        # Without this the fixture never reaches the clamp and the test
        # passes for the wrong reason.
        assert pitch < heading.height, (
            f"fixture misses the clamp: heading {heading.height}px must be "
            f"taller than the {pitch}px line pitch")
        assert min(self._rows(png, heading)) < 200, (
            "fixture heading carries no ink to cover")

        out = render.erase(png, words, [3], tmp_path / f"{style}.png",
                           style=style, seed=1)
        rows = self._rows(out, heading)
        # Ink reads near 139 where a glyph row is half stem and half paper.
        # Fluid reads near 254 and a bar near 0, so the surviving band sits
        # between them whichever style drew it.
        left = [i for i, v in enumerate(rows) if 60 < v < 200]
        assert not left, (
            f"{style} left {len(left)} of {len(rows)} heading rows carrying "
            f"ink, at {left}")


@needs_magick
class TestTheFluidStaysNearlyOpaque:
    """`GHOST_FLOOR` is what bounds how far the fluid thins, and was loose.

    The erased-word checks ask whether a word's ink survives, and the
    blurred ground under the fluid lightens it enough to pass them on its
    own. Swept, every floor down to fully transparent passed all 19 render
    tests, so the one constant standing between the renderer and legible
    erased text had no guard and its docstring said the checks held from
    roughly 0.4 upwards.

    Measured on this fixture, the darkest pixel inside an erased word's
    box: 254 at 0.96, 252 at 0.90, 249 at 0.80, 243 at 0.60, 225 at 0.00.
    """

    def test_an_erased_word_keeps_no_dark_pixel(self, tmp_path, monkeypatch):
        monkeypatch.setattr(render, "_frame",
                            lambda rendered, *a, **k: rendered)
        png = tmp_path / "lines.png"
        words, draw = [], []
        for i in range(12):
            y = 20 + i * 20
            draw += glyph_marks(40, y + 2, 420, 8)
            words.append(Word(f"w{i}", left=40, top=y, width=420, height=12,
                              line=f"L{i}"))
        subprocess.run(["magick", "-size", "520x300", "xc:#f6f6ef",
                        "-fill", "#222018", *draw, str(png)], check=True)
        assert render.GHOST_FLOOR <= 1.0
        out = render.erase(png, words, [3], tmp_path / "out.png",
                           style="whiteout", seed=1)
        for i, word in enumerate(words):
            if i == 3:
                continue
            darkest = float(subprocess.run(
                ["magick", str(out), "-crop",
                 f"{word.width}x{word.height}+{word.left}+{word.top}",
                 "+repage", "-colorspace", "Gray",
                 "-format", "%[fx:minima*255]", "info:"],
                capture_output=True, text=True, check=True).stdout)
            assert darkest > 250, (
                f"the fluid over {word.text!r} thinned to {darkest:.1f}, "
                f"so GHOST_FLOOR={render.GHOST_FLOOR} is too low")


class TestPageHeightIsTheHeight:
    """`page_height` feeds `limit`, which sizes both the window and the band.

    Returning the width is the mutation this repo has been bitten by
    before, and it is silent on any capture that is not square, which is
    every real capture. Needs no ImageMagick, so CI runs it.
    """

    def test_it_is_the_second_of_the_two_numbers(self, monkeypatch, tmp_path):
        monkeypatch.setattr(render, "page_size", lambda *a, **k: (1100, 5000))
        assert render.page_height(tmp_path / "shot.png") == 5000


class TestIdentifyReportingNothingIsAFailure:
    def test_a_zero_size_answer_raises(self, tmp_path, monkeypatch):
        """`identify` can exit cleanly and still say nothing useful.

        The parse path is covered by the truncated-file case above. This
        is the other half: a reply that parses and reads as a page with no
        pixels, which is what used to flow downstream as "nothing here to
        cover".
        """
        import subprocess as sp

        class Clean:
            stdout, stderr, returncode = "0 0\n", "", 0

        monkeypatch.setattr(sp, "run", lambda *a, **k: Clean())
        monkeypatch.setattr(render.subprocess, "run", lambda *a, **k: Clean())
        with pytest.raises(RuntimeError):
            render.page_size(tmp_path / "whatever.png")


class TestTypographicApostrophes:
    """A curly apostrophe must not make a contraction a word CMU never saw.

    `normalize` strips anything but letters and an ASCII apostrophe, so
    `he\u2019s` became `hes`. CMU knows `he's` and not `hes`, which cost the
    stress gate the whole line and sent the syllable count to the
    vowel-group estimate. Measured on one page, 48 of the 87 words CMU could
    not pronounce were contractions that a straight apostrophe resolves,
    and `scans` accepted 34.2% of pentameter draws against 57.5% after.
    """

    @pytest.mark.parametrize("curly,straight", [
        ("he\u2019s", "he's"), ("don\u2019t", "don't"),
        ("they\u2019re", "they're"), ("it\u2019s", "it's"),
    ])
    def test_a_curly_contraction_reads_as_its_ascii_twin(self, curly, straight):
        from redactor.prosody import normalize, rhyme_part, stress, syllables

        assert curly != straight, "the fixture must actually differ"
        assert normalize(curly) == normalize(straight)
        assert syllables(curly) == syllables(straight)
        assert stress(curly) == stress(straight)
        assert rhyme_part(curly) == rhyme_part(straight)

    @pytest.mark.parametrize("quoted,bare", [
        ("\u2018idea\u2019", "idea"), ("\u2018quiet\u2019", "quiet"),
        ("\u2018beautiful\u2019", "beautiful"), ("boats\u2019", "boats"),
    ])
    def test_a_quoted_word_keeps_its_cmu_entry(self, quoted, bare):
        """Folding every quote mark ran the contraction fix backwards.

        An opening quote became a leading apostrophe, so a quoted word left
        CMU exactly as the curly contraction had: `idea` counted 2 syllables
        against 3 and `stress()` returned None, which makes the word a free
        wildcard at any metrical position while the table still counts the
        poem. Neither an opening quote nor an acute accent is ever a
        word-internal apostrophe, so folding between letters loses nothing.
        """
        from redactor.prosody import normalize, rhyme_part, stress, syllables

        assert quoted != bare, "the fixture must actually carry a quote mark"
        assert normalize(quoted) == bare
        assert syllables(quoted) == syllables(bare)
        assert stress(quoted) == stress(bare)
        assert rhyme_part(quoted) == rhyme_part(bare)
        assert stress(quoted) is not None, "CMU lost the word"

    @pytest.mark.parametrize("quoted,bare", [
        ("'idea'", "idea"), ("'quiet'", "quiet"), ("boats'", "boats"),
        ("cannon'", "cannon"),
    ])
    def test_an_ascii_quoted_word_keeps_its_cmu_entry(self, quoted, bare):
        """Narrowing the fold fixed the curly half and left this one.

        `normalize` keeps an ASCII apostrophe wherever it sits, which is the
        mark it exists to keep, so `'idea'` in plain quotes is a word CMU has
        never held: 2 syllables against 3 and no stress at all, which makes
        it a wildcard at every metrical position while the table still counts
        the poem. The test above cannot see this, since a curly quote never
        survives `normalize` to begin with.
        """
        from redactor.prosody import normalize, rhyme_part, stress, syllables

        assert normalize(quoted) != bare, \
            "the fixture lost its mark, so this tests the fold again"
        assert syllables(quoted) == syllables(bare)
        assert stress(quoted) == stress(bare)
        assert rhyme_part(quoted) == rhyme_part(bare)
        assert stress(quoted) is not None, "CMU lost the word"

    def test_an_entry_cmu_spells_with_an_apostrophe_keeps_it(self):
        """Why the strip is a fallback and not part of `normalize`.

        CMU holds `walkin'` and not `walkin`, so stripping before the lookup
        would trade one class of word for another: the dialect spelling is in
        the dictionary precisely because of the mark.
        """
        from redactor.prosody import stress, syllables

        assert syllables("walkin'") == 2
        assert stress("walkin'") == "10"

    def test_the_count_is_the_one_cmu_gives_not_the_estimate(self):
        """`they're` is the case where the fallback disagreed.

        The other contractions estimate the same number CMU gives, so they
        would pass on a build that still fell through to the estimate.
        """
        from redactor.prosody import stress, syllables

        assert syllables("they\u2019re") == 1
        assert stress("they\u2019re") is not None


class TestFormsAndMetersAgree:
    """`Space._fits` and `Enumerator._fits` are the same test only while
    every metered form's meter has one part per line.

    Nothing asserted it, and this branch derives RUNGS from FORMS, so a new
    form is climbed automatically. One missing slash would have reached the
    unattended run as an IndexError from inside the table build.
    """

    def test_every_meter_has_one_part_per_line(self):
        from redactor.prosody import FORMS, METERS

        assert METERS, "no metered forms, so this guards nothing"
        for name, meter in METERS.items():
            assert name in FORMS, f"{name} has a meter and no form"
            assert len(meter.split("/")) == len(FORMS[name]), (
                f"{name}: {len(FORMS[name])} lines against "
                f"{len(meter.split('/'))} meter parts")

    def test_a_short_meter_is_refused_rather_than_raising(self):
        """Both classes answer, and they answer the same."""
        from redactor.candidates import Enumerator, Space

        w = words(MOBY)
        assert (Enumerator(w, (4, 4), max_runs=2, meter="01").count()
                == Space(w, (4, 4), max_runs=2, meter="01").count())


class TestWeightsAreValidated:
    """`Space` refuses a weights vector it cannot draw from."""

    def _page(self):
        from redactor.source import Word
        return [Word(t) for t in MOBY[:12]]

    def test_a_short_vector_names_the_mismatch(self):
        import pytest

        from redactor.candidates import Space
        from redactor.prosody import FORMS

        words = self._page()
        with pytest.raises(ValueError, match="11 entries for 12 words"):
            Space(words, FORMS["lune"], max_runs=2, weights=[1.0] * 11)

    def test_an_all_zero_vector_is_refused_instead_of_spinning(self):
        """Every branch scores zero, nothing is kept, and `sample` never
        returns. A hang is the one failure a test cannot catch politely."""
        import pytest

        from redactor.candidates import Space
        from redactor.prosody import FORMS

        words = self._page()
        with pytest.raises(ValueError, match="all zero"):
            Space(words, FORMS["lune"], max_runs=2, weights=[0.0] * len(words))


class TestAskIsRequiredWithWeights:
    def test_weights_without_an_ask_are_refused(self):
        """The threshold is `ask * WEIGHT_RATIO`, so no ask put it at 4 and let
        a fourteen-poem rung draw weighted, which is the regression the
        threshold exists to stop."""
        import pytest

        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import FORMS
        from redactor.source import Word

        words = [Word(t) for t in MOBY[:20]]
        with pytest.raises(ValueError, match="need an ask"):
            Space(words, FORMS["lune"], max_runs=2, weights=weigh.weights(words))


class TestLengthCheckSurvivesTheCap:
    def test_a_mismatch_is_caught_on_a_page_over_the_cap(self):
        """The check ran after `MAX_WORDS` trimmed both lists, and two
        already-truncated lists are the same length whatever the caller passed.
        At 16,000 words a 15,999-entry vector was accepted."""
        import pytest

        from redactor.candidates import Space
        from redactor.prosody import FORMS
        from redactor.source import Word

        n = Space.MAX_WORDS + 1000
        words = [Word("whale") for _ in range(n)]
        with pytest.raises(ValueError, match="entries for"):
            Space(words, FORMS["lune"], max_runs=1,
                  weights=[1.0] * (n - 1), ask=60)


class TestPeakHoldsOneTable:
    def test_the_integer_table_goes_before_the_weighted_one_arrives(self):
        """Releasing it afterwards left both alive at the moment the second
        finished, so the steady state halved and the peak did not move. On a
        1,248-word haiku space of 239,808 cells that is 8.3 MB against 4.3.

        Ordering is the whole fix, so this asserts the order and not the bytes:
        a memory figure measured in a test is a flake on another machine.
        """
        import random

        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import FORMS
        from redactor.source import Word

        text = ("the harpoon flew across the open water and the whale turned "
                "slowly under a pale sky while every sailor held his breath ")
        words = [Word(t) for t in (text * 6).split()]
        w = weigh.weights(words)
        space = Space(words, FORMS["haiku"], max_runs=2, weights=w, ask=1)
        space.count()
        assert space._table is not None, "the fixture never built the int table"

        # Record what `_table` held at the moment the weighted build started.
        seen = []
        real = space._build

        def watched(weights=None):
            seen.append(space._table)
            return real(weights)

        space._build = watched
        try:
            space.sample(3, random.Random(1))
        finally:
            space._build = real
        assert seen, "the weighted table was never built"
        assert seen[0] is None, (
            "the integer table was still resident when the weighted build "
            "began, so peak holds both")


class TestWeightedDraw:
    """Uniform is the wrong target once a page admits billions."""

    def _page(self, repeat=1):
        from redactor.source import Word
        return [Word(t, left=0, top=0, width=9, height=9, line=f"l{i // 12}")
                for i, t in enumerate(MOBY * repeat)]

    def test_no_weights_counts_what_it_always_counted(self):
        from redactor.candidates import Enumerator, Space
        w = self._page()
        assert Space(w, (5, 7, 5), max_runs=2).count() == \
            Enumerator(w, (5, 7, 5), max_runs=2).count()

    def test_an_ask_without_weights_is_refused(self):
        """The guard was one-sided. Weights with no ask raise; an ask with
        no weights was accepted and inert, so the caller asked to be
        weighted and got a uniform draw with nothing said."""
        import pytest

        from redactor.candidates import Space
        w = self._page()
        # The pair together is fine, which is what makes the refusal narrow.
        from redactor import weigh
        Space(w, (5, 7, 5), max_runs=2, weights=weigh.weights(w), ask=1)
        with pytest.raises(ValueError, match="no weights"):
            Space(w, (5, 7, 5), max_runs=2, ask=60)

    def test_both_halves_of_the_guard_refuse_before_the_page_is_read(
            self, monkeypatch):
        """A refusal after the syllable pass costs a CMU lookup per word.

        `MAX_WORDS` is 15,000, so a caller holding the API wrong paid for the
        whole page and then got the ValueError. A failure here means one of
        the two guards has drifted back below `self.syl`.
        """
        import pytest

        from redactor import candidates, weigh
        from redactor.candidates import Space
        w = self._page()
        monkeypatch.setattr(candidates, "syllables",
                            lambda _t: pytest.fail("the page was read first"))
        with pytest.raises(ValueError, match="no weights"):
            Space(w, (5, 7, 5), max_runs=2, ask=60)
        with pytest.raises(ValueError, match="need an ask"):
            Space(w, (5, 7, 5), max_runs=2, weights=weigh.weights(w))

    def test_weights_leave_the_count_exact(self):
        """The gallery prints this number, so weighting must not touch it."""
        from redactor import weigh
        from redactor.candidates import Space
        w = self._page(repeat=2)
        plain = Space(w, (5, 7, 5), max_runs=2)
        heavy = Space(w, (5, 7, 5), max_runs=2, weights=weigh.weights(w), ask=1)
        assert heavy.count() == plain.count()

    def test_a_weighted_draw_reaches_for_content_words(self):
        """The whole point. Uniform sampling of one page gave
        `a truth almost ever comes the music`, two words off the list of seven."""
        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import FUNCTION_WORDS, normalize
        w = self._page(repeat=3)

        def function_fraction(space):
            seen = space.sample(40, __import__("random").Random(5))
            kept = [i for c in seen for line in c.lines for i in line]
            return sum(normalize(w[i].text) in FUNCTION_WORDS
                       for i in kept) / len(kept)

        plain = function_fraction(Space(w, (5, 7, 5), max_runs=2))
        heavy = function_fraction(
            Space(w, (5, 7, 5), max_runs=2, weights=weigh.weights(w), ask=1))
        assert heavy < plain, f"weighted {heavy:.3f} vs uniform {plain:.3f}"

    def test_a_weighted_draw_is_still_a_valid_poem(self):
        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import syllables
        w = self._page(repeat=3)
        space = Space(w, (5, 7, 5), max_runs=2, weights=weigh.weights(w), ask=1)
        for c in space.sample(25, __import__("random").Random(1)):
            counts = [sum(syllables(w[i].text) for i in line) for line in c.lines]
            assert counts == [5, 7, 5]

    def test_a_function_word_weighs_less_than_a_content_word(self):
        from redactor import weigh
        from redactor.source import Word
        got = weigh.weights([Word("the"), Word("harpoon")])
        assert got[0] < got[1]

    def test_a_word_the_page_repeats_weighs_less(self):
        from redactor import weigh
        from redactor.source import Word
        # A stopword on the page. `whale` takes the full floor either way under
        # the content normaliser, since it is the most repeated content word in
        # both pages, so the stopword is not what makes the margin. What it
        # does is make the test discriminate: restoring the all-token
        # denominator pushes `whale` to 0.8684 and fails the assertion below,
        # and without a stopword on the page both normalisers agree.
        page = ["the"] * 20 + ["whale"] * 6 + ["harpoon"]
        got = weigh.weights([Word(t) for t in page])
        whale, harpoon = got[20], got[-1]
        assert whale < harpoon
        assert whale <= 0.75, f"a word repeated six times weighs {whale:.4f}"

    def test_every_weight_is_at_most_one(self):
        """Weights multiply down a path, so the bound binds harder the more
        words a poem keeps. Anything above 1 would invert that into a runaway
        preference for length."""
        from redactor import weigh
        from redactor.source import Word
        got = weigh.weights([Word(t) for t in MOBY])
        assert got and all(0 < x <= 1 for x in got)


class TestWeightedDrawIsProportional:
    """The draw must match the weights the table was built with.

    The feature shipped without this and was half wrong: `_build` multiplied
    each keep branch by its word's weight and `sample` descended the raw child
    cell, so the factor cancelled out of every decision. Function-word share
    still fell, which is the observable the first tests checked, so nothing in
    a nine-test class could see it.
    """

    def _page(self):
        from redactor.source import Word
        return [Word(t) for t in MOBY]

    def _target(self, words, weights, form):
        """Exact probability of every poem, from the enumerator."""
        out = {}
        for c in Enumerator(words, form, max_runs=2).all():
            p = 1.0
            for line in c.lines:
                for i in line:
                    p *= weights[i]
            out[tuple(c.lines)] = p
        total = sum(out.values())
        return {k: v / total for k, v in out.items()}

    def test_the_draw_matches_the_weights_it_was_built_with(self):
        """Total variation against the exact product-of-weights distribution.

        Measured 0.3751 to 0.3892 with the factor missing from the descent and
        0.0116 to 0.0163 with it, over 200,000 draws of a 1,521-poem space. The
        threshold sits between those two bands, so it fails loudly either way.
        """
        import random
        from collections import Counter

        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import FORMS

        words = self._page()
        w = weigh.weights(words)
        form = FORMS["lune"]
        target = self._target(words, w, form)
        # ask=1 puts the floor at WEIGHT_RATIO, well under this space, so the
        # weighted table is the one descended.
        space = Space(words, form, max_runs=2, weights=w, ask=1)
        assert space._draws_weighted()

        rng = random.Random(7)
        drawn, n = Counter(), 200_000
        for _ in range(n // 50):
            for c in space.sample(50, rng):
                drawn[tuple(c.lines)] += 1
        tv = 0.5 * sum(abs(drawn.get(k, 0) / n - target[k]) for k in target)
        assert tv < 0.05, f"draw is {tv:.4f} in total variation from its weights"

    def test_poems_of_equal_weight_are_drawn_equally_often(self):
        """The within-group check, which is what a total does not show.

        Measured at this test's own seed and group selection: with the descent
        multiply deleted the 80 peers of the largest usable group come back at
        rates spanning 2 to 926, a spread of 463. With it they land inside 1.5.
        An earlier version of this docstring carried a 29 from a different
        group selection, which no longer existed by the time the figure was
        written down.
        """
        import random
        from collections import Counter

        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import FORMS

        words = self._page()
        w = weigh.weights(words)
        form = FORMS["lune"]
        target = self._target(words, w, form)
        n = 240_000
        groups = {}
        for poem, p in target.items():
            groups.setdefault(round(p, 7), []).append(poem)
        # A group needs enough members to be a distribution and enough
        # probability that 240,000 draws can see it. Picking the biggest group
        # instead gave peers expected fewer than one draw each, where zero is
        # the ordinary outcome and the test cannot fail for its stated reason.
        usable = [k for k, v in groups.items() if len(v) >= 6 and k * n >= 60]
        assert usable, "no group of equal-weight poems is frequent enough to measure"
        key = max(usable, key=lambda k: len(groups[k]))
        peers = groups[key]

        space = Space(words, form, max_runs=2, weights=w, ask=1)
        rng = random.Random(11)
        drawn = Counter()
        for _ in range(n // 60):
            for c in space.sample(60, rng):
                drawn[tuple(c.lines)] += 1
        rates = [drawn.get(p, 0) for p in peers]
        assert min(rates) > 0, "a poem of ordinary weight was never drawn"
        spread = max(rates) / min(rates)
        assert spread < 4, (
            f"{len(peers)} poems of equal weight drawn {spread:.1f}x apart")

    def test_the_build_and_the_descent_share_one_factor(self):
        """Neither half can be changed alone.

        The two were written apart and disagreed, which neither file shows when
        read by itself. This fails if the descent stops consulting the shared
        factor.
        """
        import random

        from redactor import candidates, weigh
        from redactor.candidates import Space
        from redactor.prosody import FORMS

        words = self._page()
        w = weigh.weights(words)
        seen = []
        real = candidates._keep_factor
        candidates._keep_factor = lambda weights, i: (seen.append(i), real(weights, i))[1]
        try:
            space = Space(words, FORMS["lune"], max_runs=2, weights=w, ask=1)
            # Build the weighted table first and throw away what that recorded.
            # `_build` consults the factor too, so recording across both left
            # the list non-empty whether the descent asked for it or not: this
            # test passed with the descent multiply deleted, which is the exact
            # drift it exists to catch. The table is cached after this call, so
            # everything recorded below comes from the walk.
            space.sample(1, random.Random(1))
            assert space._wtable is not None
            seen.clear()
            space.sample(5, random.Random(1))
        finally:
            candidates._keep_factor = real
        assert seen, "the descent never asked for a keep factor"


class TestWeightingStandsDown:
    """A space no bigger than the ask draws uniformly."""

    def _page(self, n=20):
        from redactor.source import Word
        return [Word(t) for t in MOBY[:n]]

    def test_a_thin_space_is_drawn_uniformly(self):
        """The guard the ballad regression bought.

        Weighting a fourteen-poem rung returned the same poem until the rung
        gave up and the page published nothing. Deleting the guard passed all
        192 tests before this existed.
        """
        import random

        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import FORMS

        words = self._page()
        w = weigh.weights(words)
        form = FORMS["lune"]
        n = Space(words, form, max_runs=2).count()
        # An ask this space cannot afford to concentrate on.
        ask = n
        heavy = Space(words, form, max_runs=2, weights=w, ask=ask)
        assert not heavy._draws_weighted(), (
            f"a space of {n} draws weighted against an ask of {ask}")
        plain = Space(words, form, max_runs=2)
        a = [c.lines for c in plain.sample(40, random.Random(3))]
        b = [c.lines for c in heavy.sample(40, random.Random(3))]
        assert a == b, "the stood-down draw differs from the unweighted one"

    def test_a_space_well_clear_of_the_ask_is_weighted(self):
        """The other side of the boundary.

        Keying this on the batch size instead of the ask made it true by
        construction for every space between the ask and ten times it, so
        weighting was inert across that whole band and nothing said so.
        """
        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import FORMS

        words = self._page(43)
        w = weigh.weights(words)
        space = Space(words, FORMS["lune"], max_runs=2, weights=w, ask=60)
        assert space.count() >= 60 * space.WEIGHT_RATIO
        assert space._draws_weighted()

    def test_the_decision_does_not_move_with_the_batch_size(self):
        """One rung's pool must not mix two distributions.

        The metered path shrinks its batch as the budget is spent, so a guard
        reading the batch size flipped partway through a single call.
        """
        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import FORMS

        words = self._page(43)
        w = weigh.weights(words)
        space = Space(words, FORMS["lune"], max_runs=2, weights=w, ask=60)
        first = space._draws_weighted()
        for k in (5, 60, 120, 600, 6000):
            space.sample(min(k, 3), __import__("random").Random(1))
            assert space._draws_weighted() == first, (
                f"the table in use changed when the batch was {k}")

    def test_the_count_stays_exact_and_the_int_table_is_released(self):
        """The gallery prints this number, so weighting must not touch it."""
        from redactor import weigh
        from redactor.candidates import Space
        from redactor.prosody import FORMS

        words = self._page(43)
        w = weigh.weights(words)
        form = FORMS["lune"]
        exact = Space(words, form, max_runs=2).count()
        space = Space(words, form, max_runs=2, weights=w, ask=1)
        space.sample(5, __import__("random").Random(1))
        assert space.count() == exact
        assert isinstance(space.count(), int)
        assert space._table is None, "the integer table is still resident"


class TestRarityDiscriminates:
    """The rarity signal has to separate the words the sampler chooses between."""

    def test_a_repeated_content_word_is_penalised_on_a_page_of_stopwords(self):
        """`most` was the commonest token overall, which on English prose is
        always a function word. That set the denominator so high that a word
        repeated fifty times weighed 0.9727 against 1.0000 for a word used
        once, a gap of 2.7%."""
        import itertools
        import string

        from redactor import weigh
        from redactor.prosody import normalize
        from redactor.source import Word

        distinct = ["".join(t) for t in
                    itertools.islice(itertools.product(string.ascii_lowercase, repeat=4), 400)]
        assert len({normalize(d) for d in distinct}) == len(distinct), \
            "the filler tokens collapsed under normalize, so the page is degenerate"
        page = ["the"] * 300 + ["agent"] * 50 + distinct
        words = [Word(t) for t in page]
        w = weigh.weights(words)
        by = {normalize(t): w[i] for i, t in enumerate(page)}
        hapax = by[normalize(distinct[0])]
        assert hapax == 1.0
        # Half the distance to the floor or better, against the 3% the old
        # normaliser managed.
        assert by["agent"] <= 0.75, (
            f"a word used 50 times weighs {by['agent']:.4f} against {hapax:.4f}")
        # And the function word still bottoms out below every content word.
        assert by["the"] < by["agent"]


class TestTheConstraintsTheCodeArguesFor:
    """Four rules the modules explain at length and nothing exercised.

    Mutation testing found each of these: deleting the page-line check in
    `Space.sample`, making `Space._closes` return True always, making
    `ladder._distinct` return True always, and dropping the page line from
    `render._runs` all left the whole suite green. Each one breaks real
    output, so none is an equivalent mutant.
    """

    def _page(self, repeat=1):
        from redactor.source import Word
        src = (MOBY * repeat)
        return [Word(t, left=0, top=0, width=9, height=9, line=f"l{i // 12}")
                for i, t in enumerate(src)]

    def _runs_on_the_page(self, idx, words):
        """Run count computed here rather than read off the candidate.

        `Candidate.runs` is the sampler's own arithmetic, so trusting it
        would let the sampler grade its own homework.
        """
        n = 1
        for a, b in itertools.pairwise(idx):
            if b != a + 1 or words[a].line != words[b].line:
                n += 1
        return n

    def test_a_sampled_run_never_crosses_a_page_line(self):
        """`max_runs` counts runs on the page, not runs in the index.

        Words adjacent in the source but set on different page lines are two
        runs, and the sampler has to charge for the break the same way the
        table does. Without the check, 500 draws held poems over the cap.
        """
        from redactor.candidates import Space

        w = self._page(repeat=3)
        space = Space(w, (5, 7, 5), max_runs=2)
        drawn = space.sample(300, __import__("random").Random(1))
        assert drawn, "the space gave nothing, so the cap was never tested"
        crossing = 0
        for c in drawn:
            idx = c.indices()
            assert self._runs_on_the_page(idx, w) <= 2, (
                f"{self._runs_on_the_page(idx, w)} runs over a cap of 2: "
                f"{[(w[i].text, w[i].line) for i in idx]}")
            crossing += any(b == a + 1 and w[a].line != w[b].line
                            for a, b in itertools.pairwise(idx))
        # Such a pair is legal and costs a run. What matters is that the draw
        # contains some, because that is the only case the dropped check
        # changes, and without one this would pass on a sampler ignoring
        # page lines entirely.
        assert crossing > 0, "no drawn poem spans a page line; cap untested"

    def test_a_rhymed_draw_actually_rhymes(self):
        """`_closes` is the rhyme scheme, enforced inside the table.

        It carried no test at all. Made to return True the suite stayed
        green while every couplet drawn came back unrhymed.
        """
        from redactor.candidates import Space
        from redactor.prosody import rhyme_part

        w = self._page(repeat=3)
        # `me` and `see` are the fixture's own rhyme, both one syllable.
        space = Space(w, (5, 5), max_runs=3, scheme="aa",
                      parts={"a": "IY1"})
        drawn = space.sample(60, __import__("random").Random(2))
        assert drawn, "no rhymed poem was drawn, so nothing was checked"
        for c in drawn:
            for line in c.lines:
                last = w[line[-1]].text
                assert rhyme_part(last) == "IY1", (
                    f"line ends on {last!r}, which does not rhyme on IY1")

    def test_a_scheme_letter_may_not_rhyme_a_word_with_itself(self):
        """`_distinct` is what the table cannot see.

        The table matches on rhyme part, and a word's rhyme part equals its
        own, so a couplet closing twice on `me` is the most common poem in
        the space. Made to return True, 15 of a 60-poem shortlist did that.
        """
        from redactor.candidates import Candidate
        from redactor.ladder import _distinct

        w = self._page()
        me = [i for i, x in enumerate(w) if x.text == "me"]
        assert len(me) >= 2, "the fixture needs the same word twice"
        same = Candidate(lines=((me[0],), (me[1],)), runs=2)
        other = Candidate(lines=((me[0],), (36,)), runs=2)
        assert w[36].text == "see", "the second fixture must rhyme, not repeat"
        assert not _distinct(same, w, "aa")
        assert _distinct(other, w, "aa")

    def test_a_rendered_run_breaks_where_the_page_line_does(self):
        """`render._runs` groups what one brush stroke covers.

        Two words adjacent in the source but set on different page lines are
        not one stroke, and merging them paints across whatever sits between
        them. Dropping the check left the suite green.
        """
        from redactor.source import Word

        ws = [Word("end", left=400, top=10, width=30, height=12, line="P-10"),
              Word("next", left=10, top=30, width=30, height=12, line="P-30")]
        assert ws[0].line != ws[1].line, "the fixture must span two lines"
        assert render._runs([0, 1], ws) == [[0], [1]]
        # Same two indices on one line stay one stroke, so the assertion
        # above is about the line and not about the indices.
        one = [Word("a", left=10, top=10, width=30, height=12, line="P-10"),
               Word("b", left=45, top=10, width=30, height=12, line="P-10")]
        assert render._runs([0, 1], one) == [[0, 1]]


class TestShortlist:
    """The ranker used to get a prefix of a uniform draw."""

    def test_the_ranker_never_sees_the_same_poem_twice(self):
        """A thin rung used to hand it copies. On one page the ballad rung is
        fourteen poems wide and the ranker was given sixty-two candidates
        that were one distinct poem, then asked which was best."""
        from redactor import ladder
        from redactor.candidates import Candidate
        from redactor.source import Word

        words = [Word(t, left=0, top=0, width=9, height=9, line="l")
                 for t in ["a", "whale", "the", "harpoon"]]

        class OnePoem:
            # Real weights: `_mean_weight` refuses a weightless space now,
            # because that is a wiring failure and not a draw to rank.
            weights = (1.0, 0.5, 0.25, 0.9)

            def count(self):
                return 1

            def sample(self, k, rng=None):
                return [Candidate(((0, 1),), 1)] * k

        got = ladder._draw(OnePoem(), words, patterns=None, scheme=None,
                           sample=60, max_draws=400, deadline=float("inf"),
                           rng=None)
        assert len({c.lines for c in got}) == len(got) == 1

    def test_a_spent_space_stops_the_draw(self):
        """Forty thousand draws of a space with nothing left in it is the
        rung's whole budget spent finding what the first batch already had."""
        from redactor import ladder
        from redactor.candidates import Candidate
        from redactor.source import Word

        words = [Word(t, left=0, top=0, width=9, height=9, line="l")
                 for t in ["a", "whale"]]

        class OnePoem:
            def __init__(self):
                # Real weights, because a weightless space is a wiring failure
                # and `_mean_weight` now says so. A fake that carries None
                # exercises a path production cannot reach.
                self.weights = [1.0, 0.5]
                self.draws = 0

            def count(self):
                return 1

            def sample(self, k, rng=None):
                self.draws += 1
                return [Candidate(((0, 1),), 1)] * k

        space = OnePoem()
        ladder._draw(space, words, patterns=["01"], scheme=None, sample=60,
                     max_draws=40000, deadline=float("inf"), rng=None)
        # One empty batch no longer ends it, because a weighted draw repeats
        # its favourites while plenty is still unseen. A space holding one poem
        # still runs out within a few batches of the threshold.
        assert space.draws <= ladder.DRY_BATCHES + 2, (
            f"kept drawing a spent space {space.draws} times")

    def test_the_shortlist_is_the_best_of_a_bigger_pool(self, monkeypatch):
        from redactor import ladder
        from redactor.source import Word

        words = [Word(t, left=0, top=0, width=9, height=9, line="l")
                 for t in ["the", "harpoon", "a", "whale"]]

        class FakeSpace:
            def __init__(self):
                self.weights = [0.1, 1.0, 0.1, 1.0]
                self.asked = []

            def count(self):
                return 10_000

            def sample(self, k, rng=None):
                from redactor.candidates import Candidate
                self.asked.append(k)
                return [Candidate(((0, 2),), 1), Candidate(((1, 3),), 1)]

        space = FakeSpace()
        got = ladder._draw(space, words, patterns=None, scheme=None, sample=1,
                           max_draws=100, deadline=float("inf"), rng=None)
        assert space.asked == [ladder.OVERSAMPLE * 1], \
            "drew the shortlist, not the pool"
        assert got[0].lines == ((1, 3),), "kept the dull pair over the vivid one"


class TestShortlistOrdering:
    """`_mean_weight` must score what the sampler scores."""

    def _words(self, n):
        from redactor.source import Word
        return [Word(t) for t in MOBY[:n]]

    def _space(self, weights):
        class FakeSpace:
            pass
        s = FakeSpace()
        s.weights = list(weights)
        return s

    def test_the_sort_agrees_with_the_table_not_with_an_average(self):
        """Geometric, because a cell accumulates a product.

        An arithmetic mean orders differently: these two poems swap places
        between the two means, and the sampler prefers the one the product
        prefers. `test_the_pair_counts_in_this_docstring_reproduce` measures how
        far apart the two orders run on a real space.
        """
        from redactor import ladder
        from redactor.candidates import Candidate

        # One poem of four even words, one with a single very bad word. Equal
        # arithmetic mean, different product, and the bad word is the case the
        # weighting exists to catch.
        space = self._space([0.55, 0.55, 0.55, 0.55, 1.0, 0.9, 0.2, 0.1])
        even = Candidate(((0, 1, 2, 3),), 1)
        spiky = Candidate(((4, 5, 6, 7),), 1)
        import statistics
        # Identical arithmetic mean by construction, so an average cannot tell
        # these apart and the assertion below can only pass on the product.
        assert (statistics.fmean([0.55] * 4)
                == pytest.approx(statistics.fmean([1.0, 0.9, 0.2, 0.1])))
        assert ladder._mean_weight(space, even) > ladder._mean_weight(space, spiky), (
            "an average ranked the poem with a dud word level with a steady one")

    def test_the_sort_is_per_word_not_a_total(self):
        """A total ranks by how few words a poem keeps.

        Weights sit in (0, 1], so a product shrinks with every word. Two good
        words would beat six fair ones on the total while being the thinner
        poem.
        """
        from redactor import ladder
        from redactor.candidates import Candidate

        space = self._space([1.0, 1.0] + [0.5] * 6)
        short = Candidate(((0, 1),), 1)
        long_ = Candidate(((2, 3, 4, 5, 6, 7),), 1)
        import math
        assert math.prod([1.0, 1.0]) > math.prod([0.5] * 6)
        # Per word the two-word poem is better, which is what the sort reports.
        assert ladder._mean_weight(space, short) > ladder._mean_weight(space, long_)
        # And the gap is the per-word one, not the product one.
        assert ladder._mean_weight(space, long_) == 0.5
        assert ladder._mean_weight(space, short) == 1.0

    def test_a_space_without_weights_is_a_wiring_failure(self):
        """Not a silent zero.

        Reading the attribute defensively meant a `Space` built without
        `weights=` scored every candidate 0.0, both sorts became no-ops, and
        the rung paid the full tenfold draw for an arbitrary order.
        """
        import pytest

        from redactor import ladder
        from redactor.candidates import Candidate, Space
        from redactor.prosody import FORMS
        from redactor.source import Word

        # A real Space, because `Space.__init__` sets `weights` to None and an
        # object with no attribute at all is not what production can hand over.
        # The earlier version of this test used such an object, so swapping the
        # raise back to a zero left it passing.
        words = [Word(t) for t in MOBY[:12]]
        space = Space(words, FORMS["lune"], max_runs=2)
        assert space.weights is None
        with pytest.raises(ValueError, match="no weights"):
            ladder._mean_weight(space, Candidate(((0, 1),), 1))


class TestDrawUnderPressure:
    """What `_draw` returns when the budget runs out or the space thins."""

    def _words(self, n=4):
        from redactor.source import Word
        # Distinct words, because the rhyme gate rejects two lines closing on
        # the same one and would reject every candidate here.
        return [Word(t) for t in ["whale", "harpoon", "ocean", "lantern",
                                  "compass", "rigging", "tiller", "fathom"][:n]]

    def test_a_spent_deadline_returns_what_was_vetted(self, monkeypatch):
        """The draw loop exits *when* the deadline passes, so a filter that
        checks the clock before its first candidate throws away a full pool.
        Measured 0 candidates back against 60 with the clock untouched."""
        import time

        from redactor import ladder
        from redactor.candidates import Candidate

        class Pair:
            def __init__(self):
                self.weights = [1.0, 0.9, 0.8, 0.7]

            def count(self):
                return 10 ** 6

            def sample(self, k, rng=None):
                return [Candidate(((0,), (1,)), 2), Candidate(((2,), (3,)), 2)] * k

        real = time.monotonic
        calls = []

        def clock():
            calls.append(1)
            # Normal for the first reading, past the deadline after that, so
            # the draw loop fills the pool and then finds itself out of time.
            return real() + (0.0 if len(calls) <= 1 else 1e6)

        # monkeypatch, for the reason the sibling in
        # `TestTheMetreGatesReject` gives.
        monkeypatch.setattr(ladder.time, "monotonic", clock)
        got = ladder._draw(Pair(), self._words(), patterns=None, scheme="AA",
                           sample=60, max_draws=400,
                           deadline=real() + 90, rng=None)
        assert got, "a spent deadline threw away a pool that had cleared the gates"

    def test_one_batch_of_repeats_does_not_end_a_weighted_draw(self):
        """A weighted sampler shows its favourites first, so early batches
        repeat while plenty is still unseen. On the 1,521-poem lune space of the
        Moby fixture one empty batch stops the draw at 385 to 469 distinct
        poems, three stops it at 606 to 675, and a uniform draw reaches 1,485
        to 1,505."""
        from redactor import ladder
        from redactor.candidates import Candidate

        class Slow:
            """One new poem, then a batch of nothing but repeats, and so on.

            The first repeat lands on batch two, which is what makes the single
            empty batch and the run of three tell apart. An earlier version of
            this fake gave new poems on both of the first two batches, so the
            first repeat fell on batch three and the assertion below held even
            with the threshold at one.
            """

            def __init__(self):
                self.weights = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
                self.batches = 0

            def count(self):
                return 10 ** 6

            def sample(self, k, rng=None):
                self.batches += 1
                i = min((self.batches - 1) // 2, len(self.weights) - 2)
                return [Candidate(((i,), (i + 1,)), 2)] * k

        space = Slow()
        got = ladder._draw(space, self._words(8), patterns=None, scheme="AA",
                           sample=4, max_draws=60, deadline=float("inf"),
                           rng=None)
        assert space.batches > 2, (
            f"stopped after {space.batches} batches on the first repeat")
        assert len({c.lines for c in got}) >= 2


class TestDeadlineGrace:
    def test_a_rejected_best_candidate_does_not_empty_the_rung(self, monkeypatch):
        """Checking the clock after the append is not enough on its own. The
        parser rejects a real share of what reaches it, so when the
        best-weighted candidate is one of those the break still fired on an
        empty `kept` and the rung came back with nothing."""
        import time

        from redactor import ladder
        from redactor.candidates import Candidate
        from redactor.source import Word

        words = [Word(t) for t in ["whale", "harpoon", "ocean", "lantern"]]

        class Pool:
            def __init__(self):
                self.weights = [1.0, 0.9, 0.8, 0.7]

            def count(self):
                return 10 ** 6

            def sample(self, k, rng=None):
                return [Candidate(((0,), (1,)), 2),
                        Candidate(((2,), (3,)), 2)] * k

        # The metre gates are patched on the module so `_draw` keeps the
        # signature production uses. The parser rejects the first line it sees
        # and accepts everything after, which is the case that emptied the rung.
        seen = []

        def violations(line):
            seen.append(line)
            return 5.0 if len(seen) == 1 else 0.0

        real = time.monotonic
        calls = []

        def clock():
            calls.append(1)
            return real() + (0.0 if len(calls) <= 1 else 1e6)

        # monkeypatch, because `ladder.time` is the real `time` module and
        # the assignment used to sit outside the try. A failure between the
        # two left the whole process with a patched clock.
        monkeypatch.setattr(ladder, "scans", lambda line, pat: True)
        monkeypatch.setattr(ladder, "violations", violations)
        monkeypatch.setattr(ladder.time, "monotonic", clock)
        got = ladder._draw(Pool(), words, patterns=["01", "01"], scheme=None,
                           sample=60, max_draws=400,
                           deadline=real() + 90, rng=None)
        assert got, "a rejected best candidate emptied the rung"
        assert len(seen) <= 2 * (ladder.DEADLINE_GRACE + 1), (
            f"the grace is unbounded: {len(seen)} lines parsed after the deadline")


class TestTheMetreGatesReject:
    """Both gates in `_draw` must drop what they are there to drop.

    The restructure moved the cheap stress check onto the pool and the parser
    behind the shortlist, and for a while nothing failed when either stopped
    rejecting: `pool += [c for c in new if cheap(c)]` becoming `pool += new`,
    `if parses(c)` becoming an unconditional append, and `return pool[:sample]`
    losing its slice all passed the whole suite.
    """

    def _words(self):
        from redactor.source import Word
        return [Word(t) for t in ["whale", "harpoon", "ocean", "lantern",
                                  "compass", "rigging"]]

    def _space(self, batches):
        from redactor.candidates import Candidate

        class Scripted:
            """Hands out a fixed script of batches, then repeats the last."""

            def __init__(self):
                self.weights = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
                self.n = 0

            def count(self):
                return 10 ** 6

            def sample(self, k, rng=None):
                out = batches[min(self.n, len(batches) - 1)]
                self.n += 1
                return [Candidate(lines, len(lines)) for lines in out]

        return Scripted()

    def test_a_candidate_the_cheap_gate_rejects_never_reaches_the_pool(self):
        from redactor import ladder

        good, bad = ((0,), (1,)), ((2,), (3,))
        space = self._space([[good, bad]])
        # Only the first candidate scans. The gate is the only thing that can
        # keep the other out of the pool.
        ladder_scans, ladder_viol = ladder.scans, ladder.violations
        ladder.scans = lambda line, pat: line[0] in ("whale", "harpoon")
        # The parser accepts everything here, so `cheap` is the only gate that
        # can reject. Leaving the real one in made it reject both, since
        # espeak is absent and a failed parse now costs its candidate.
        ladder.violations = lambda line: 0.0
        try:
            got = ladder._draw(space, self._words(), patterns=["01", "01"],
                               scheme=None, sample=10, max_draws=40,
                               deadline=float("inf"), rng=None)
        finally:
            ladder.scans, ladder.violations = ladder_scans, ladder_viol
        assert {c.lines for c in got} == {good}, (
            f"the cheap gate let {len(got)} candidates through")

    def test_a_candidate_the_parser_rejects_never_reaches_the_shortlist(self):
        from redactor import ladder

        good, bad = ((0,), (1,)), ((2,), (3,))
        space = self._space([[bad, good]])
        ladder_scans, ladder_viol = ladder.scans, ladder.violations
        ladder.scans = lambda line, pat: True
        # The parser is the only gate that can tell these apart.
        # Both lines of a candidate are parsed, so the stub has to accept
        # every word of the one it means to pass.
        ladder.violations = (
            lambda line: 0.0 if line[0] in ("whale", "harpoon") else 5.0)
        try:
            got = ladder._draw(space, self._words(), patterns=["01", "01"],
                               scheme=None, sample=10, max_draws=40,
                               deadline=float("inf"), rng=None)
        finally:
            ladder.scans, ladder.violations = ladder_scans, ladder_viol
        assert {c.lines for c in got} == {good}, (
            f"the parser gate let {len(got)} candidates through")

    def test_the_shortlist_is_cut_to_the_sample(self, monkeypatch):
        """`return pool` without the slice handed the ranker the whole 10x
        pool, which is the cost the shortlist exists to bound."""
        from redactor import ladder

        many = [((i,), ((i + 1) % 6,)) for i in range(6)]
        space = self._space([many])
        monkeypatch.setattr(ladder, "scans", lambda line, pat: True)
        got = ladder._draw(space, self._words(), patterns=None, scheme=None,
                           sample=2, max_draws=40,
                           deadline=float("inf"), rng=None)
        assert len(got) == 2, f"the shortlist came back {len(got)} long"

    def test_the_violation_threshold_is_the_gate(self):
        """Raising `max_viols` out of the way must change what survives."""
        from redactor import ladder

        space = self._space([[((0,), (1,)), ((2,), (3,))]])
        ladder_scans, ladder_viol = ladder.scans, ladder.violations
        ladder.scans = lambda line, pat: True
        # Both lines of a candidate are parsed, so the stub has to accept
        # every word of the one it means to pass.
        ladder.violations = (
            lambda line: 0.0 if line[0] in ("whale", "harpoon") else 5.0)
        try:
            strict = ladder._draw(space, self._words(), patterns=["01", "01"],
                                  scheme=None, sample=10, max_draws=40,
                                  deadline=float("inf"), rng=None, max_viols=1)
            loose = ladder._draw(self._space([[((0,), (1,)), ((2,), (3,))]]),
                                 self._words(), patterns=["01", "01"],
                                 scheme=None, sample=10, max_draws=40,
                                 deadline=float("inf"), rng=None, max_viols=99)
        finally:
            ladder.scans, ladder.violations = ladder_scans, ladder_viol
        assert len(strict) == 1
        assert len(loose) == 2, "the threshold made no difference"


class TestTheRhymedDrawIsReached:
    """Nothing in the suite walked the rhymed rung's draw.

    A planted raise on that line left the whole suite passing, and so did
    dropping the weighting from the Space built there. This branch put a throw
    behind `_mean_weight`, so a mis-wire on that path is now an exception out
    of `climb` on the first rungs rather than a silent zero.
    """

    def _rhyming_page(self):
        from redactor.source import Word

        base = ("the whale was in the sea and so the boat would flee away to sea "
                "a harpoon in the night the lantern burning bright with light "
                "the captain saw the shore and called for one tide more "
                "the sailor at the wheel could hear the breakers peal ")
        return [Word(t) for t in (base * 6).split()]

    def test_a_couplet_page_reaches_the_rhymed_draw(self):
        import random

        from redactor import ladder
        from redactor.candidates import Space

        words = self._rhyming_page()
        drew = []
        real = ladder.Space

        def recording(*a, **kw):
            # The scoring pass builds spaces without weights, the draw with
            # them. Only the second reaches the code this test is about.
            if kw.get("weights") is not None:
                drew.append(kw.get("ask"))
            return real(*a, **kw)

        ladder.Space = recording
        try:
            got = ladder.climb(words, max_runs=2, budget_s=30.0,
                               rng=random.Random(2), rungs=("couplet",))
        finally:
            ladder.Space = real
        assert got is not None, "the fixture no longer admits a couplet"
        assert drew, "the rhymed rung drew from an unweighted space"
        assert all(a and a > 0 for a in drew), drew
        assert isinstance(Space(words[:10], (5, 3, 5), max_runs=1).count(), int)


class TestTheLadderPrefersLength:
    """A one-line form must not sit above a five-line one.

    Ordering by difficulty alone put the two shortest forms in the set at
    rungs four and five. One BBC article of 193 words admitted 22 tankas, 991
    cinquains and 1,884 fibs, and the climb returned an eight-syllable
    tetrameter, because `climb` takes the first rung that yields and
    `tetrameter` was three rungs above `tanka`.
    """

    def test_no_single_line_form_outranks_a_multi_line_one(self):
        from redactor import ladder
        from redactor.prosody import FORMS

        for i, short in enumerate(ladder.RUNGS):
            if len(FORMS[short]) > 1:
                continue
            for longer in ladder.RUNGS[i + 1:]:
                assert len(FORMS[longer]) == 1, (
                    f"{short!r} is one line and sits above {longer!r}, which "
                    f"is {len(FORMS[longer])}")

    def test_the_rhymed_forms_still_come_first(self):
        """Length is weighed against formality, not instead of it. A rhymed
        form fixes syllables, stress and the last word of a line, and that is
        what makes its output inherit the page's grammar."""
        from redactor import ladder
        from redactor.prosody import SCHEMES

        rhymed = [n for n in ladder.RUNGS if n in SCHEMES]
        assert rhymed, "no rhymed form in the ladder"
        assert list(ladder.RUNGS[:len(rhymed)]) == rhymed, ladder.RUNGS

    def test_the_longest_form_outranks_every_shorter_syllabic_one(self):
        from redactor import ladder
        from redactor.prosody import FORMS, METERS, SCHEMES

        syllabic = [n for n in ladder.RUNGS
                    if n not in SCHEMES and n not in METERS]
        lengths = [sum(FORMS[n]) for n in syllabic]
        assert lengths == sorted(lengths, reverse=True), list(zip(syllabic, lengths, strict=True))

    def test_order_keeps_the_preference_among_unseen_forms(self):
        """`order` puts what the gallery has never shown first, and this
        ordering has to survive inside that group."""
        from redactor import ladder
        from redactor.prosody import FORMS

        shown = ["ballad", "pentameter"]
        got = ladder.order(shown)
        unseen = [n for n in got if n not in shown]
        assert got[:len(unseen)] == tuple(unseen), got
        # tanka is the longest thing a thin page can reach once the rhymed
        # pair fails, so it must precede both one-line forms here.
        assert unseen.index("tanka") < unseen.index("tetrameter")
        assert len(FORMS["tanka"]) > len(FORMS["tetrameter"])


class TestAnEmptyPageStillReturnsNothing:
    def test_climb_on_no_words_returns_none(self):
        """`not any([])` is True, so the all-zero guard fired on an empty page
        and `climb([])` raised where the base branch returned None."""
        from redactor import ladder

        assert ladder.climb([], max_runs=2, budget_s=1.0) is None


class TestDescribe:
    """The sentence published beside a poem has to scope its own number.

    A rhymed rung's pool is the count for the one rhyme class the climb
    settled on, not for the form. On one page the classes tried sum to
    9,447 couplets where the winning class holds 8,700, so "erasures of
    this page satisfy it" read as a count of the form and was a count of
    one rhyme.
    """

    def test_a_rhymed_rung_says_which_rhyme_its_count_is_for(self):
        from redactor.ladder import Rung, describe

        said = describe(Rung("couplet", True, 8700, []))
        assert "8,700" in said
        assert "on that rhyme" in said

    def test_an_unrhymed_rung_claims_the_whole_form(self):
        """The qualifier is wrong on a form with no scheme, where the count
        really is every erasure fitting it."""
        from redactor.ladder import Rung, describe

        said = describe(Rung("tanka", False, 4825, []))
        assert "4,825" in said
        assert "on that rhyme" not in said


class TestRankerContract:
    """The prompt, the budget and the tie-break."""

    def test_the_prompt_demonstrates_a_line_the_parser_accepts(self):
        """The example shipped in a shape `_SCORED` returns None for, so every
        reply that followed it fell through to the legacy digit scrape and
        published pool[10]."""
        import re

        from redactor import rank

        examples = [ln.strip() for ln in rank.PROMPT.splitlines()
                    if re.match(r"^\s*\d+\s*[:.)]", ln)]
        assert examples, "the prompt no longer shows an example line"
        for line in examples:
            assert rank._SCORED.match(line), (
                f"the prompt demonstrates {line!r}, which its own parser rejects")

    def test_the_token_budget_follows_the_shortlist(self):
        """One scored line per poem, so a flat 300 fitted about fifteen of
        sixty and the rest could never win."""
        from redactor import rank

        assert rank._budget(60) >= 60 * 12
        assert rank._budget(120) > rank._budget(60)
        assert rank._budget(1) == 300

    def test_a_tie_goes_to_the_better_weighted_poem(self):
        """`_draw` hands the pool best-weight-first, so a plain tuple maximum
        broke ties on the index and returned the worst of those that tied."""
        from redactor import rank

        pool = [f"poem{i}" for i in range(10)]
        got, _ = rank._pick("1: 5 the first and best\n"
                            "2: 3 middling\n"
                            "8: 5 the eighth", pool)
        assert got == "poem0", "the tie went to the later, worse-weighted poem"

    def test_a_reply_that_scores_almost_nothing_is_not_a_verdict(self):
        """One parsed line out of sixty used to be accepted as the judgement on
        all sixty."""
        from redactor import rank

        pool = [f"poem{i}" for i in range(60)]
        said = []
        got = rank._pick("Here are my scores for the best poems.\n\n"
                         "14: 2 flat and prosaic", pool, log=said.append)
        # None, so the caller falls back to its own arbitrary pick. Returning
        # here used to fall through to the digit scrape, which read the same
        # reply and published a poem the model never named.
        assert got is None, got
        assert any("no judgement" in m for m in said), said
        assert not any("one index" in m for m in said), said

    def test_a_note_keeps_its_separator_off(self):
        """The fixture made `.strip()` a no-op, because the regex already ate
        every separator it was given."""
        from redactor import rank

        pool = ["a", "b"]
        got, note = rank._pick("1: 4 - plain and good   \n2: 1 dull", pool)
        assert got == "a"
        assert note == "plain and good"

    @pytest.mark.parametrize("sep", [
        ",", ";", ":", ".", "-", " \u2013", " \u2014", "/", "", " ",
    ])
    def test_no_separator_a_model_writes_reaches_the_note(self, sep):
        """Whatever the class does not eat is published.

        One gallery entry reads `Chosen because: , "dies under radio picks
        up / signals" turns the death into...` with the comma still on it,
        because the class took whitespace, colon, period, hyphen and slash
        and nothing else. Of seven separators tried against it, four got
        through: a comma, a semicolon, an en dash and an em dash.
        `note.strip()` cannot help, since it takes whitespace and these are
        punctuation.
        """
        from redactor import rank

        pool = ["a", "b"]
        got, note = rank._pick(f"1: 4{sep} plain and good\n2: 1 dull", pool)
        assert got == "a"
        assert note == "plain and good", f"{sep!r} reached the published note"

    def test_the_sentence_keeps_punctuation_of_its_own(self):
        """The class eats a separator, not the sentence. A note opening on a
        quotation mark is the shape the gallery entry above actually wanted,
        and widening the class must not take the quote with it."""
        from redactor import rank

        pool = ["a", "b"]
        got, note = rank._pick(
            '1: 4, "dies under radio picks up" turns the death\n2: 1 dull',
            pool)
        assert got == "a"
        assert note == '"dies under radio picks up" turns the death'


class TestScoreGateDoesNotLeak:
    """A reply too thin to trust must not reach the digit scrape either."""

    def test_a_thin_reply_returns_nothing_instead_of_a_scraped_index(self):
        """The quarter-mark gate used to log that it was ignoring the scores
        and then fall through to the legacy reader, which concatenates the
        digits of the first line. `1: 5 the clearest of them` became index 15
        and published poem15 with the rest of the reply as its caption."""
        from redactor import rank

        pool = [f"poem{i}" for i in range(1, 61)]
        said = []
        got = rank._pick("1: 5 the clearest of them\n"
                         "2: 4 nearly as good\n"
                         "3: 3 flat", pool, log=said.append)
        assert got is None, f"published {got[0]} from a reply naming poems 1 to 3"
        assert not any("one index" in m for m in said), said

    def test_a_legacy_one_index_reply_still_works(self):
        """The scrape is for a reply with no scored lines at all, which is the
        older shape and still has to be understood."""
        from redactor import rank

        pool = [f"poem{i}" for i in range(1, 61)]
        got, note = rank._pick("7\nthe quietest of them", pool)
        assert got == "poem7"
        assert note == "the quietest of them"


class TestTheCaptionIsClean:
    """A score's fractional part must not reach the published caption."""

    def test_a_decimal_score_keeps_its_digits_out_of_the_note(self):
        from redactor import rank

        pool = ["a", "b"]
        got, note = rank._pick("1: 4.5 lovely\n2: 2 dull", pool)
        assert got == "a"
        assert note == "lovely", f"the caption carried {note!r}"

    def test_an_out_of_five_score_keeps_its_denominator_out(self):
        from redactor import rank

        pool = ["a", "b"]
        got, note = rank._pick("1: 5/5 excellent\n2: 1 thin", pool)
        assert got == "a"
        assert note == "excellent", f"the caption carried {note!r}"


class TestDocstringFiguresReproduce:
    """Every pair count `_mean_weight`'s docstring quotes, computed here.

    Four figures on this branch could not be rechecked by a reader, because the
    text named a count without naming the fixture, the form, the run cap or the
    tie convention. Two of them were measured correctly and still read as
    unfalsifiable. A figure that lives in an assertion cannot drift from the
    code that produced it, which is the only version of this that holds.
    """

    def _ordered(self):
        """Every lune erasure of the Moby fixture, with its three scores."""
        import math

        from redactor import weigh
        from redactor.prosody import FORMS
        from redactor.source import Word

        words = [Word(t) for t in MOBY]
        w = weigh.weights(words)
        out = []
        for c in Enumerator(words, FORMS["lune"], max_runs=2).all():
            idx = [i for line in c.lines for i in line]
            out.append((
                len(idx),
                math.prod(w[i] for i in idx),
                sum(w[i] for i in idx) / len(idx),
                math.exp(sum(math.log(w[i]) for i in idx) / len(idx)),
            ))
        return out

    TOLERANCE = 1e-9
    """What counts as a tie. Not exact equality.

    Counting a tie as a disagreement put the across-count percentage on the
    wrong side of a float: 7.09 on CPython 3.13 and 6.98 on 3.11, because
    11,035 pairs sit at a geometric tie and the comparison flipped with the
    last bit. A figure that moves with the interpreter is no more recheckable
    than one with no conditions at all.
    """

    @classmethod
    def _tie(cls, a, b):
        return abs(a - b) <= cls.TOLERANCE * max(abs(a), abs(b), 1e-300)

    @classmethod
    def _disagreements(cls, pairs):
        """The convention, in code so it cannot be left unstated.

        A pair is compared only where the products differ and neither candidate
        score ties, since nothing can disagree about equal things and a tie
        carries no order to disagree with.
        """
        total = arith = geo = 0
        for (_, p1, a1, g1), (_, p2, a2, g2) in pairs:
            if cls._tie(p1, p2):
                continue
            if cls._tie(a1, a2) or cls._tie(g1, g2):
                continue
            total += 1
            arith += (a1 > a2) != (p1 > p2)
            geo += (g1 > g2) != (p1 > p2)
        return total, arith, geo

    def test_the_pair_counts_in_this_docstring_reproduce(self):
        import collections
        import itertools

        rows = self._ordered()
        assert len(rows) == 1521

        by_length = collections.defaultdict(list)
        for r in rows:
            by_length[r[0]].append(r)
        assert sorted(by_length) == [6, 7, 8, 9, 10, 11, 12]
        within = itertools.chain.from_iterable(
            itertools.combinations(v, 2) for v in by_length.values())
        total, arith, geo = self._disagreements(within)
        assert (total, geo, arith) == (230700, 0, 3022), (total, geo, arith)

        all_total, all_arith, all_geo = self._disagreements(
            itertools.combinations(rows, 2))
        assert all_total == 1062499, all_total
        pct = round(100 * all_geo / all_total, 2)
        assert pct == 6.43, pct
        assert round(100 * all_arith / all_total, 2) == 8.01

        # And read the figures back out of the docstring itself. Asserting the
        # computation alone left the prose free to drift from it: changing
        # a figure in the docstring to anything at all passed the whole
        # suite, which is the drift this test was added to prevent. The
        # anecdote named the figure it was found on and that figure has
        # since moved, so naming one here would drift the same way.
        from redactor import ladder

        doc = " ".join(ladder._mean_weight.__doc__.split())
        quoted = {n.replace(",", "") for n in
                  __import__("re").findall(r"\d[\d,]*(?:\.\d+)?", doc)}
        for figure in (total, geo, arith, all_total, pct):
            text = f"{figure:,}" if isinstance(figure, int) else str(figure)
            assert text.replace(",", "") in quoted, (
                f"the docstring does not quote {text}, so its figures have "
                f"drifted from what this test measures")
