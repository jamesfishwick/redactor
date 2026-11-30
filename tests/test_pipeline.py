import itertools
import shutil
import subprocess
from pathlib import Path

import pytest

from redactor import render, source
from redactor.candidates import Candidate, Enumerator, is_subsequence
from redactor.prosody import syllables
from redactor.source import Word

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

    def test_impossible_form_yields_nothing(self):
        assert Enumerator(words(["cat"]), (5, 7, 5), max_runs=2).all() == []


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
        """Rhymed above metrical, metrical above syllabic, among the forms of
        more than one line.

        This asserted `pentameter` above `haiku` while the order was pure
        difficulty. It is not any more, deliberately: a form can be hard to
        satisfy per syllable and still be one line, and ten syllables over one
        line is a worse erasure than seventeen over three. The one-line forms
        are last now and `TestTheLadderPrefersLength` pins that.
        """
        from redactor.ladder import RUNGS
        from redactor.prosody import FORMS
        assert RUNGS[0] == "quatrain"
        assert RUNGS.index("couplet") < RUNGS.index("ballad")
        multi = [n for n in RUNGS if len(FORMS[n]) > 1]
        assert multi.index("ballad") < multi.index("tanka")
        assert RUNGS.index("ballad") < RUNGS.index("pentameter")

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
        from redactor import agent, dom, source
        seen = {}

        def fake_read(url, png, **kw):
            seen.update(kw)
            return

        monkeypatch.setattr(dom, "read", fake_read)
        # Each reader `read_page` falls through to has to be stubbed, or the
        # stub above only moves where the test goes out to the network.
        # Measured unstubbed: two Chromium launches and a tesseract run
        # against example.com, from a test about an argument being passed.
        monkeypatch.setattr(dom, "via_steel", lambda url, log=None: None)
        monkeypatch.setattr(source, "screenshot",
                            lambda url, png, **kw: tmp_path / "ocr.png")
        monkeypatch.setattr(source, "page_html", lambda url: None)
        monkeypatch.setattr(source, "from_image", lambda png, **kw: [])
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


class TestARunNeverSpansRefusedInk:
    """A word the pool refuses is still ink, and a run across it restores it.

    `_runs` groups kept indices that are adjacent and share a line, `_halo`
    takes the bounding box of the group, and `erase` crops that box from the
    untouched page. So two kept words with a refused word between them
    publish the refused word. Measured on a fixture whose poem read "in
    and": the rendered image read "in 1965 and".

    Nothing in this suite could see that. The erase tests use fixtures where
    every word on the page is in the word list, so ink outside the list was
    not a case they could construct.
    """

    def test_two_kept_words_across_a_refusal_are_two_runs(self):
        """The ids both readers now hand over for that shape.

        `in` and `and` sat either side of a refused `1965` on one visual
        row, 66 pixels apart. One run means one chip over the whole span,
        and the numeral is inside it.
        """
        from redactor.source import Word

        ws = [Word("in", left=10, top=18, width=24, height=26, line="r0.0"),
              Word("and", left=100, top=18, width=44, height=26, line="r0.1")]
        assert ws[0].line != ws[1].line, (
            "the fixture must separate them, or this asserts nothing")
        assert render._runs([0, 1], ws) == [[0], [1]], \
            "the two kept words came back as one run"
        # The bound is the refused word, not the next kept one. Asserting
        # `right < 100` passed with the pad seven pixels inside the refused
        # ink, because the clamp measures to the next survivor and the gap
        # to that is wide. The refused box has to be in the list the clamp
        # reads, which is what `Read.obstacles` carries it for.
        blocked = [*ws, Word("1965", left=34, top=18, width=60, height=26,
                             line="!0")]
        _l, _t, right, _b = render._halo([0], blocked, pad=7)
        assert right <= 34, (
            f"the halo for `in` reaches {right}, into a refused word that "
            f"starts at 34")
        # Without the refused box the same call takes its full pad, which
        # is the leak this is about.
        assert render._halo([0], ws, pad=7)[2] > 34

    def test_one_run_requires_one_line(self):
        """The companion: same line and adjacent is still one run, so the
        assertion above is about the line id rather than the indices."""
        from redactor.source import Word

        ws = [Word("in", left=10, top=18, width=24, height=26, line="r0.0"),
              Word("and", left=40, top=18, width=44, height=26, line="r0.0")]
        assert render._runs([0, 1], ws) == [[0, 1]]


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


class TestFarGapIsLocal:
    """A page-wide median assumes one leading, and a dense block beats it."""

    def _rows(self, n, gap, start=0, height=12):
        out, y = [], start
        for _ in range(n):
            out.append([y, y + height])
            y += height + gap
        return out

    def test_a_dense_block_does_not_set_the_gap_for_the_body(self):
        """15 tight rows against 12 body rows put the median at 3 and `far`
        at 18, under the body's own 20, so no step was permitted anywhere
        and the window collapsed to one band."""
        tight = self._rows(15, 3)
        body = self._rows(12, 20, start=tight[-1][1] + 200)
        lines = tight + body
        at = list(range(len(tight), len(lines)))     # the poem sits in the body
        page = render._far_gap(lines, render.EMPTY_RUN)
        local = render._far_gap(lines, render.EMPTY_RUN, at)
        assert page < 20 * render.EMPTY_RUN, (
            "the fixture does not reproduce the page-wide collapse")
        assert local >= 20 * render.EMPTY_RUN, (
            f"local gap {local} still below the body leading")

    def test_window_keeps_its_budget_on_a_two_population_page(self):
        """The call site, not just the function.

        `window` passing the poem's own bands is what makes the local
        median reach the code. Reverting that one argument put `far` back
        at the page-wide 18, under the body's 20, so no step was allowed
        and the window came back as a single band.
        """
        from redactor.source import Word

        ws, y = [], 0
        for _ in range(15):                 # a dense block: gap 3
            ws.append(Word("x", left=10, top=y, width=20, height=12))
            y += 15
        y += 200
        body_from = len(ws)
        for _ in range(12):                 # the article: gap 20
            ws.append(Word("x", left=10, top=y, width=20, height=12))
            y += 32
        keep = [body_from + 5, body_from + 6]
        shown = sum(hi - lo + 1 for lo, hi in render.window(ws, keep))
        # The poem sits in the 12 body bands and the dense block is 200px
        # away, so those 12 are everything reachable. Taking the median over
        # the page instead puts `far` at 18 against the body's own gap of
        # 20, which blocks every step and leaves the 2 bands the poem is
        # already on. Asserting more than one passed both.
        assert shown >= 10, f"only {shown} bands reached from the poem"

    def test_one_leading_gives_the_same_answer_either_way(self):
        """The local median must not change a page that has one population."""
        lines = self._rows(20, 14)
        at = [8, 9, 10]
        assert (render._far_gap(lines, render.EMPTY_RUN)
                == render._far_gap(lines, render.EMPTY_RUN, at))


class TestColumnClampsBothAxes:
    """A box past either edge crops to 1x1 and ImageMagick calls it success."""

    def _words(self, *boxes):
        from redactor.source import Word
        return [Word("w", left=x, top=y, width=w, height=h)
                for x, y, w, h in boxes]

    def test_the_right_edge_is_clamped_to_the_capture(self):
        ws = self._words((10, 10, 40, 12), (1050, 10, 300, 12))
        _x0, _y0, x1, _y1 = render.column(ws, margin=5, page_width=1100)
        assert 1050 + 300 + 5 > 1100, "the fixture must overflow"
        assert x1 == 1100

    def test_an_unclamped_call_is_unchanged(self):
        ws = self._words((10, 10, 40, 12), (1050, 10, 300, 12))
        _x0, _y0, x1, _y1 = render.column(ws, margin=5)
        assert x1 == 1355

    def test_the_bottom_is_still_clamped(self):
        ws = self._words((10, 10, 40, 12), (10, 9000, 40, 12))
        _x0, _y0, _x1, y1 = render.column(ws, margin=5, page_height=5000)
        assert y1 == 5000


class TestHalo:
    """The paper left around a kept run must not uncover its neighbours."""

    def row(self, *spans):
        return [Word(t, left=ln, top=10, width=w, height=12, line="1")
                for t, ln, w in spans]

    def test_stops_short_of_a_close_neighbour(self):
        ws = self.row(("kept", 100, 40), ("next", 148, 40))
        _left, _top, right, _bottom = render._halo([0], ws, pad=20)
        assert right <= 148, f"halo reached {right}, neighbour starts at 148"

    def test_splits_the_gap_rather_than_taking_it_all(self):
        ws = self.row(("kept", 100, 40), ("next", 160, 40))
        _, _, right, _ = render._halo([0], ws, pad=20)
        assert right == 140 + (20 - render.SAFETY) // 2

    def test_pads_even_where_the_neighbour_leaves_no_room(self):
        """OCR boxes sitting inside their own glyphs cuts both ways.

        Stopping the chip at its own box clips its own first letter. Measured
        at twice scale, a run whose neighbour sat 12 pixels off got one pixel
        of pad and lost the stem of its "t".
        """
        ws = self.row(("kept", 100, 40), ("next", 140 + render.SAFETY, 40))
        _, _, right, _ = render._halo([0], ws, pad=20)
        assert right > 140

    def test_the_floor_still_stops_short_of_the_neighbours_box(self):
        ws = self.row(("kept", 100, 40), ("next", 140 + render.SAFETY, 40))
        _, _, right, _ = render._halo([0], ws, pad=20)
        assert right <= 140 + render.SAFETY

    def test_never_takes_more_than_half_the_gap(self):
        """A floor that only stopped at the neighbour's box overrode SAFETY.

        Measured before this bound: 524 of 536 word gaps on one page reached
        further than they had, and the black style, whose pad equals the
        floor, had SAFETY stop binding at every gap.
        """
        for gap in range(40):
            ws = self.row(("kept", 100, 40), ("next", 140 + gap, 40))
            _, _, right, _ = render._halo([0], ws, pad=20)
            assert right - 140 <= gap // 2, f"gap {gap}: took {right - 140}"

    def test_a_touching_neighbour_gets_no_pad_at_all(self):
        """The floor is bounded by the gap, so a gap of nothing gives nothing."""
        ws = self.row(("kept", 100, 40), ("next", 140, 40))
        _, _, right, _ = render._halo([0], ws, pad=20)
        assert right == 140

    def test_uses_the_full_pad_with_room_to_spare(self):
        ws = self.row(("kept", 100, 40), ("next", 400, 40))
        _, _, right, _ = render._halo([0], ws, pad=7)
        assert right == 147

    def test_clamps_against_a_neighbour_the_dom_calls_another_line(self):
        """A neighbour on the same visual row with its own line id.

        `dom` builds a line id from the tag and the baseline, so an inline
        element inside a paragraph takes its own id at the same y. Such a
        word shares no line with the run and overlaps none of its columns,
        so it was in neither clamp and the pad crossed it. Rendered, that
        left a legible red "s" standing in front of a kept "appears".
        """
        ws = [Word("kept", left=100, top=10, width=40, height=12, line="P-10"),
              Word("link", left=148, top=10, width=40, height=12, line="A-10")]
        _, _, right, _ = render._halo([0], ws, pad=20)
        assert right <= 148, f"halo reached {right}, neighbour starts at 148"

    def test_a_word_on_another_row_does_not_clamp_the_side_pad(self):
        """What `beside` is for, and what the companion test could not see.

        The companion put both words at top=10, the same row, so they
        overlap vertically under the filter and without it. Replacing
        `beside` with every placed word left the suite green. A word on a
        genuinely different row cannot be uncovered by padding sideways, so
        it must not bind, and only a fixture that separates the rows can
        tell the two versions apart.
        """
        ws = [Word("kept", left=100, top=40, width=40, height=12, line="P-40"),
              Word("above", left=148, top=10, width=40, height=12, line="P-10")]
        assert ws[0].top >= ws[1].top + ws[1].height, "the rows must not overlap"
        assert ws[1].left - (ws[0].left + ws[0].width) < 20, "and must be close"
        _, _, right, _ = render._halo([0], ws, pad=7)
        assert right == 147, "a word on another row clamped the side pad"

    def test_a_different_line_well_clear_still_gets_the_full_pad(self):
        """The widened clamp must not shrink a pad that had room.

        Clamping on vertical overlap rather than on the line id widens the
        set of words considered, so the companion risk is a halo that now
        stops short everywhere. One far enough away must not bind.
        """
        ws = [Word("kept", left=100, top=10, width=40, height=12, line="P-10"),
              Word("link", left=400, top=10, width=40, height=12, line="A-10")]
        _, _, right, _ = render._halo([0], ws, pad=7)
        assert right == 147

    def test_clamps_against_the_line_above(self):
        ws = [Word("above", left=100, top=0, width=40, height=12, line="1"),
              Word("kept", left=100, top=16, width=40, height=12, line="2")]
        _, top, _, _ = render._halo([1], ws, pad=20)
        assert top >= 12, f"halo reached {top}, line above ends at 12"

    def test_ignores_a_word_that_does_not_sit_over_the_run(self):
        """A word on the line above but elsewhere across the page cannot be
        uncovered by padding upward, so it must not clamp the halo."""
        ws = [Word("elsewhere", left=400, top=0, width=40, height=12, line="1"),
              Word("kept", left=100, top=16, width=40, height=12, line="2")]
        _, top, _, _ = render._halo([1], ws, pad=6)
        assert top == 10


class TestErase:
    def test_rejects_an_unknown_style(self):
        with pytest.raises(ValueError, match="unknown style"):
            render.erase(Path("x.png"), [], [], Path("y.png"), style="scribble")

    def test_needs_positioned_words(self):
        with pytest.raises(ValueError, match="positioned"):
            render.column([Word("unplaced")])


@pytest.mark.skipif(shutil.which("magick") is None, reason="needs ImageMagick")
class TestErasePixels:
    """Whatever the style, a word the poem does not keep must not survive."""

    def page(self, tmp_path):
        """Two dark bars on tan paper, standing in for two words."""
        png = tmp_path / "page.png"
        subprocess.run(
            ["magick", "-size", "400x120", "xc:#edd4bc", "-fill", "#2a2018",
             "-draw", "rectangle 40,40 140,64",
             "-draw", "rectangle 240,40 340,64", str(png)], check=True)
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
            draw += ["-draw", f"rectangle 40,{y} 240,{y + h}"]
        subprocess.run(["magick", "-size", f"400x{20 + n * pitch + 20}",
                        "xc:#edd4bc", "-fill", "#2a2018", *draw, str(png)],
                       check=True)
        return (png,
                [Word(f"w{i}", left=40, top=20 + i * pitch, width=200,
                      height=h, line=f"L{i}") for i in range(n)],
                20 + n * pitch + 20)

    def live_rows(self, png, h=12):
        """Row bands whose spread still reads as ink on paper.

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

    def chip_bands(self, ws, keep, h=12):
        """Row bands the restored run can light on its own.

        The run comes back with paper around it, so what reads as ink in the
        output is the halo, not the word, and it can straddle one more band
        than its own height covers. Derived rather than fixed, because the
        halo is the style's pad clamped against the leading, and a bound
        written down as a number goes stale the moment either moves.
        """
        _, top, _, bottom = render._halo(keep, ws,
                                         round(7 * render.text_unit(ws)))
        return (bottom - top) // h + 2

    @pytest.mark.parametrize("style", ["black", "whiteout"])
    def test_a_poem_on_one_line_still_covers_the_rest(self, tmp_path, style):
        """Coverage narrowed to the poem's lines left the others readable.

        Measured against the code before the fix: all 24 row bands of this
        page still read as type, in both styles. The poem keeps one.
        """
        png, ws, _ = self.lines_page(tmp_path)
        assert self.live_rows(png) > 20, "fixture is not a page of type"
        dest = render.erase(png, ws, [1], tmp_path / f"lines_{style}.png",
                            style=style, seed=1)
        assert self.live_rows(dest) <= self.chip_bands(ws, [1]), \
            "a line the poem dropped survived"

    @pytest.mark.parametrize("style", ["black", "whiteout"])
    def test_the_band_covers_everything_the_crop_shows(self, tmp_path, style):
        """A page longer than the window, so the covered band is a strip.

        The fixture above holds exactly `PAGE_LINES`, so its window is the
        whole page and the band clamps nothing. Only a longer page puts the
        band's edges inside the paper, which is where a band falling short of
        the crop would show as type along the top or bottom of the image.
        """
        png, ws, height = self.lines_page(tmp_path, n=32)
        band = render.covered(render._bands(ws), render.window(ws, [16]),
                              height, render.text_unit(ws))
        assert band != (0, height), "fixture stopped clamping the band"
        dest = render.erase(png, ws, [16], tmp_path / f"band_{style}.png",
                            style=style, seed=1)
        assert self.live_rows(dest) <= self.chip_bands(ws, [16]), \
            "the band fell short of the crop"

    @pytest.mark.parametrize("style", ["black", "whiteout"])
    def test_the_erased_word_goes_and_the_kept_word_stays(self, tmp_path, style):
        png, ws = self.page(tmp_path)
        dest = render.erase(png, ws, [0], tmp_path / "out.png", style=style,
                            seed=1)
        assert self.contrast(dest, (40, 40, 140, 64)) > 0.15, "kept word lost"
        assert self.contrast(dest, (240, 40, 340, 64)) < 0.06, "erased word survived"

    def test_the_brush_counts_lines_of_type_not_line_ids(self, tmp_path,
                                                         monkeypatch):
        """One pass per line of type, which is no longer one per id.

        Both readers suffix the id with a running count of the ink dropped
        before the word, so a line with a hole in it carries two ids and a
        page with a refusal on every line carries nearly twice as many ids as
        lines. The brush's whole-pass noise is built at that scale, so it was
        asked for the wrong one everywhere the pool refuses anything.
        """
        from dataclasses import replace

        png, base, _ = self.lines_page(tmp_path, n=10)
        ws = []
        for i, word in enumerate(base):
            # A refusal mid-line: the words either side of the hole sit on one
            # row of type and differ by the bump.
            ws.append(replace(word, width=100, line=f"L{i}.{2 * i}"))
            ws.append(replace(word, left=word.left + 100, width=100,
                              line=f"L{i}.{2 * i + 1}"))
        assert len({w.line for w in ws}) == 20, "the fixture has no holes"
        assert len({render._row(w.line) for w in ws}) == 10

        asked = []
        brush = render._brush
        monkeypatch.setattr(render, "_brush",
                            lambda size, passes, *a, **kw: (
                                asked.append(passes)
                                or brush(size, passes, *a, **kw)))
        render.erase(png, ws, [0], tmp_path / "passes.png", style="whiteout",
                     seed=1)
        assert asked == [10], \
            "the brush counted ids rather than rows of type"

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


class TestTsvParsing:
    """Tesseract's TSV is tab separated and unquoted, but the words in it are
    whatever was on the page, double quotes included."""

    HEADER = ("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
              "left\ttop\twidth\theight\tconf\ttext")

    def tsv(self, *words):
        """Word rows only, at level 5. Real output interleaves page, block,
        paragraph and line rows, which test_hierarchy_rows_are_dropped covers
        separately. A word may carry its own line key, since that key is what
        render splits restored runs on."""
        rows = [self.HEADER]
        for n, word in enumerate(words, 1):
            text, top, conf = word[:3]
            block, par, line = word[3] if len(word) > 3 else (1, 1, 1)
            rows.append(f"5\t1\t{block}\t{par}\t{line}\t{n}\t"
                        f"{n * 50}\t{top}\t40\t12\t{conf}\t{text}")
        return "\n".join(rows) + "\n"

    def test_a_quoted_word_does_not_eat_the_rows_after_it(self):
        """The bug this guards: the default CSV dialect treats a leading quote
        as opening a quoted field and swallows every row up to the next one."""
        got = source.words_from_tsv(self.tsv(
            ("Call", 10, 99), ('"Did', 10, 99), ("you", 10, 99),
            ("read", 10, 99), ('that"', 30, 99), ("afterward", 30, 99)))
        assert [w.text for w in got] == ["Call", '"Did', "you", "read",
                                         'that"', "afterward"]

    def test_the_last_word_on_a_quoting_page_still_has_a_position(self):
        """render.erase sizes its cover from the words it is handed, so losing
        the last one shrinks the cover and leaves real text legible below it.
        The position matters as much as the word."""
        got = source.words_from_tsv(self.tsv(
            ('"Did', 10, 99), ("afterward", 1492, 99)))
        assert [w.text for w in got] == ['"Did', "afterward"]
        assert max(w.top for w in got) == 1492

    def test_an_unbalanced_quote_loses_nothing(self):
        """Real pages open a quote that the screenshot cuts off before it
        closes. Under the old dialect the remainder was swallowed into the
        opening row, which kept that row's position and lost every other."""
        got = source.words_from_tsv(self.tsv(
            ("opening", 10, 99), ('"unclosed', 10, 99), ("tail", 900, 99)))
        assert [w.text for w in got] == ["opening", '"unclosed', "tail"]

    def test_a_balanced_quote_keeps_its_quotes(self):
        """The axis an ordinary page actually hits. A word quoted at both ends
        is a well formed quoted field, so the old dialect lost no row and no
        position, and returned the word with its quotes stripped off. Nothing
        that counts rows or checks positions can see that."""
        got = source.words_from_tsv(self.tsv(
            ("he", 10, 99), ('"work"', 10, 99), ('hard."', 10, 99),
            ("ended", 10, 99)))
        assert [w.text for w in got] == ["he", '"work"', 'hard."', "ended"]

    def test_a_lone_quote_word_does_not_absorb_its_neighbours(self):
        """Tesseract segments an opening quote as its own token. Under the old
        dialect that token absorbed the rows after it and came back as a Word
        whose text was raw TSV, carrying the quote glyph's own small box. The
        bare quote is absent from the result either way, since normalize_ok
        drops a token with no letters in it."""
        got = source.words_from_tsv(self.tsv(
            ("alpha", 10, 99), ('"', 10, 99), ("beta", 10, 99),
            ("gamma", 10, 99)))
        assert [w.text for w in got] == ["alpha", "beta", "gamma"]

    def test_the_line_key_follows_the_row(self):
        """render splits a restored run where this key changes, so a key that
        goes empty or constant merges runs across a line break and composites
        one chip over two lines of the page. Reordering its parts cannot merge
        anything, since the triples stay distinct, but it mislabels them."""
        got = source.words_from_tsv(self.tsv(
            ("first", 10, 99, (1, 1, 1)), ("same", 10, 99, (1, 1, 1)),
            ("other", 30, 99, (2, 3, 4))))
        assert [w.line for w in got] == ["1-1-1.0", "1-1-1.0", "2-3-4.0"]

    def test_a_refused_row_breaks_the_line(self):
        """The rows this drops are ink Tesseract saw.

        Two kept words either side of one are not a single stroke, so a
        shared key would have `render._runs` join them and `_halo` restore
        the bounding box of both, which carries the refused word. A poem
        reading "in and" published an image reading "in 1965 and" on the
        other reader before this.
        """
        got = source.words_from_tsv(self.tsv(
            ("in", 10, 99, (1, 1, 1)), ("1965", 30, 99, (1, 1, 1)),
            ("and", 60, 99, (1, 1, 1))))
        assert [w.text for w in got] == ["in", "and"], \
            "the numeral was not refused, so nothing is tested"
        assert got[0].line != got[1].line

    def test_a_low_confidence_row_breaks_the_line(self):
        """Every path that drops a row is ink Tesseract saw there.

        Three of the four were unlocked: the digit refusal above had a test
        and the confidence floor, the unparseable conf and the empty cell did
        not, so a break written for one filter and not the others passed.
        That is the shape of the bug it was written for.

        The dropped row spells a word, so the digit refusal above lets it
        through and the floor is what takes it. Written with a numeral there
        the test passed with the floor's own break deleted, since the earlier
        filter had already set the flag.
        """
        got = source.words_from_tsv(self.tsv(
            ("in", 10, 99, (1, 1, 1)), ("smudge", 30, 12, (1, 1, 1)),
            ("and", 60, 99, (1, 1, 1))))
        assert [w.text for w in got] == ["in", "and"], \
            "the low-confidence row survived, so nothing is tested"
        assert got[0].line != got[1].line

    def test_an_unparseable_conf_breaks_the_line(self):
        """The one column wrapped in a try, so it drops a row in silence.

        Spelled out rather than built by `tsv`, which formats a conf it is
        given, and a word rather than a numeral for the reason above.
        """
        rows = (self.HEADER + "\n"
                + "5\t1\t1\t1\t1\t1\t50\t10\t40\t12\t99\tin\n"
                + "5\t1\t1\t1\t1\t2\t99\t10\t40\t12\tNOPE\tsmudge\n"
                + "5\t1\t1\t1\t1\t3\t150\t10\t40\t12\t99\tand\n")
        got = source.words_from_tsv(rows)
        assert [w.text for w in got] == ["in", "and"]
        assert got[0].line != got[1].line

    def test_an_empty_cell_breaks_nothing(self):
        """The one drop that is not ink. Tesseract emits a row per page,
        block, paragraph and line with an empty text column, so breaking on
        those would split every line of the page at its own heading."""
        got = source.words_from_tsv(self.tsv(
            ("in", 10, 99, (1, 1, 1)), ("", 30, -1, (1, 1, 1)),
            ("and", 60, 99, (1, 1, 1))))
        assert [w.text for w in got] == ["in", "and"]
        assert got[0].line == got[1].line

    def test_an_unbroken_row_keeps_one_key(self):
        """The break is the refusal, not the row."""
        got = source.words_from_tsv(self.tsv(
            ("in", 10, 99, (1, 1, 1)), ("the", 30, 99, (1, 1, 1)),
            ("and", 60, 99, (1, 1, 1))))
        assert len({w.line for w in got}) == 1

    def test_hierarchy_rows_are_dropped(self):
        """Every real page carries these. Tesseract emits one row per page,
        block, paragraph and line alongside the word rows, each with an empty
        text column and a confidence of -1. This asserts they never reach the
        word list. Three separate guards drop them, so it pins the outcome and
        not any one branch."""
        rows = [self.HEADER,
                "1\t1\t0\t0\t0\t0\t0\t0\t1000\t1500\t-1\t",
                "4\t1\t1\t1\t1\t0\t50\t10\t200\t12\t-1\t",
                "5\t1\t1\t1\t1\t1\t50\t10\t40\t12\t96.687843\tsurvivor"]
        got = source.words_from_tsv("\n".join(rows) + "\n")
        assert [w.text for w in got] == ["survivor"]

    def test_geometry_reaches_the_word_intact(self):
        """render.erase builds its cover from left plus width and top plus
        height, so a transposition of any pair ships a wrong cover with every
        text assertion still green."""
        got = source.words_from_tsv(self.tsv(("one", 10, 99), ("two", 30, 99)))
        assert [(w.left, w.top, w.width, w.height) for w in got] == [
            (50, 10, 40, 12), (100, 30, 40, 12)]

    def test_a_word_exactly_at_the_threshold_is_kept(self):
        """The comparison is `conf < min_conf`, and nothing else pins which
        side of it the boundary falls on."""
        got = source.words_from_tsv(self.tsv(
            ("kept", 10, source.MIN_CONF), ("dropped", 10, source.MIN_CONF - 1)))
        assert [w.text for w in got] == ["kept"]

    def test_min_conf_is_honoured_when_the_caller_sets_it(self):
        """The parameter is public API now, and the default path never
        exercises it."""
        rows = self.tsv(("high", 10, 95), ("low", 10, 60))
        assert [w.text for w in source.words_from_tsv(rows)] == ["high", "low"]
        assert [w.text for w in source.words_from_tsv(rows, 90)] == ["high"]

    def test_degenerate_input_yields_no_words(self):
        assert source.words_from_tsv(self.HEADER + "\n") == []

    def test_an_unparseable_conf_drops_the_row(self):
        """The one column wrapped in a try and except, so it loses a word in
        silence where its neighbours would raise."""
        rows = (self.HEADER + "\n"
                + "5\t1\t1\t1\t1\t1\t50\t10\t40\t12\t99\tgood\n"
                + "5\t1\t1\t1\t1\t2\t99\t10\t40\t12\tNOPE\tvanishes\n")
        assert [w.text for w in source.words_from_tsv(rows)] == ["good"]

    def test_unparseable_geometry_raises(self):
        """The asymmetry with conf above is not a design, it is where the
        try and except happens to sit."""
        rows = (self.HEADER + "\n"
                + "5\t1\t1\t1\t1\t1\tXX\t10\t40\t12\t99\tboom\n")
        with pytest.raises(ValueError):
            source.words_from_tsv(rows)

    def test_a_header_missing_any_column_is_refused(self):
        """A missing conf is the one that matters. The except around float()
        swallows its KeyError row by row, so the list empties in silence,
        which is the failure the guard exists to refuse."""
        cols = self.HEADER.split("\t")
        for drop in ("conf", "left", "block_num"):
            header = "\t".join(c for c in cols if c != drop)
            rows = header + "\n5\t1\t1\t1\t1\t1\t50\t10\t40\t12\t99\tword\n"
            with pytest.raises(ValueError, match=drop):
                source.words_from_tsv(rows)

    def test_a_stream_with_no_header_is_refused(self):
        """DictReader takes the first line as the header, so a caller that
        strips it loses a word and gets no error. Refuse instead."""
        headerless = "5\t1\t1\t1\t1\t1\t50\t10\t40\t12\t99\tword\n"
        with pytest.raises(ValueError, match="header"):
            source.words_from_tsv(headerless)

    def test_low_confidence_words_are_still_dropped(self):
        got = source.words_from_tsv(
            self.tsv(("solid", 10, 96), ("junk", 10, 12)))
        assert [w.text for w in got] == ["solid"]

    def test_words_without_letters_are_still_dropped(self):
        got = source.words_from_tsv(self.tsv(("real", 10, 96), ("--", 10, 96)))
        assert [w.text for w in got] == ["real"]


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


class TestAnEmptyPageStillReturnsNothing:
    def test_climb_on_no_words_returns_none(self):
        """`not any([])` is True, so the all-zero guard fired on an empty page
        and `climb([])` raised where the base branch returned None."""
        from redactor import ladder

        assert ladder.climb([], max_runs=2, budget_s=1.0) is None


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


class TestTheWindowWillNotCrossAPhoto:
    """A band step is not a distance.

    An article photo put 525 pixels between two consecutive bands, which costs
    one step, so three lines of context reached from the poem back over the
    image to the headline. The render came out 1,091 pixels tall with about
    half of it blank, against 387 once the window stops at the gap.
    """

    def _page(self):
        """Headline, a 525px hole where a photo sits, then body text."""
        from redactor.source import Word
        out = [Word("Headline", left=10, top=60, width=90, height=20),
               Word("deck", left=10, top=100, width=50, height=20)]
        # Nothing between 120 and 764: the photo.
        for i in range(10):
            top = 764 + i * 26
            out.append(Word(f"body{i}", left=10, top=top, width=60, height=20))
        return out

    def test_the_window_stops_at_the_photo(self):
        from redactor import render

        words = self._page()
        bands = render._bands(words)
        # The poem sits in the first two body bands, so three lines of context
        # backwards is exactly what reaches over the photo. Putting it further
        # down made this pass with the guard removed, because the context
        # never had to cross the gap to begin with.
        keep = [i for i, w in enumerate(words) if w.text in ("body0", "body1")]
        got = render.window(words, keep)
        first = got[0][0]
        assert bands[first][0] >= 764, (
            f"the window reached band {first} at y{bands[first][0]}, which is "
            f"above the photo")

    def test_the_threshold_comes_from_the_page(self):
        """A line step is a property of the type, so it is measured rather
        than assumed."""

        from redactor import render

        bands = render._bands(self._page())
        far = render._far_gap(bands, render.EMPTY_RUN)
        # The behavioural assertion is the next line. Recomputing the
        # function's own body here could not fail for any median, which is
        # why it missed the two-population collapse entirely.
        assert far > 0
        assert far < 525, "the photo gap is not wider than the threshold"

    def test_a_page_with_no_hole_is_unchanged(self):
        """The guard must only bite on a gap, never on ordinary leading."""
        import itertools

        from redactor import render
        from redactor.source import Word

        words = [Word(f"w{i}", left=10, top=60 + i * 26, width=60, height=20)
                 for i in range(14)]
        keep = [6, 7]
        bands = render._bands(words)
        far = render._far_gap(bands, render.EMPTY_RUN)
        assert all(b[0] - a[1] <= far for a, b in itertools.pairwise(bands))
        got = render.window(words, keep)
        assert got[0][0] == 0, got
