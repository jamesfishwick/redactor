"""The browser engine's publish path, exercised rather than read.

Every failure pinned here reached the point of writing an image, and
several of them exited zero while doing it. The project has twice shipped
a renderer that could not draw and copied the source page through, so the
bar for this engine is that nothing half-drawn or stale survives it.
"""

import subprocess
from pathlib import Path

import pytest

from redactor import render
from redactor.source import Word

PAPER = (250, 250, 240)


def laid_out(tokens, per_line: int = 8, pitch: int = 20):
    out = []
    for i, t in enumerate(tokens):
        row, col = divmod(i, per_line)
        out.append(Word(t, left=10 + col * 60, top=20 + row * pitch,
                        width=50, height=12, line=f"l{row}",
                        line_top=20 + row * pitch, line_height=pitch - 2))
    return out


WORDS = laid_out(["word"] * 40)


class Ran:
    def __init__(self, code=0, stderr=""):
        self.returncode, self.stderr, self.stdout = code, stderr, ""


@pytest.fixture
def page(tmp_path, monkeypatch):
    """A capture the engine can measure, with the shell-outs stubbed."""
    png = tmp_path / "page.png"
    png.write_bytes(b"not really a png")
    monkeypatch.setattr(render, "page_background", lambda *a, **k: PAPER)
    return png


def sized(monkeypatch, w, h, draws=True, code=0, drawn=None):
    """Stub the browser and the two pixel reads around it.

    `page_size` answers the capture's size for the input and the rendered
    size for the output, so a test can make the browser draw the wrong
    shape without a browser.
    """
    seen = {}

    def size(path, magick="magick"):
        if Path(path).name == "page.png":
            return w, h
        if drawn:
            return drawn
        # What the browser was told to draw, so an honest browser agrees
        # with the engine and only a mutation can make them differ.
        flag = next(a for a in seen["argv"]
                    if a.startswith("--window-size="))
        return tuple(int(n) for n in
                     flag.removeprefix("--window-size=").split(","))

    def run(args, **kw):
        seen["argv"] = list(args)
        # The document is deleted with the scratch directory, so it is read
        # here or not at all.
        seen["doc"] = Path(args[-1].removeprefix("file://")).read_text()
        if draws:
            out = next(a for a in args if a.startswith("--screenshot="))
            Path(out.removeprefix("--screenshot=")).write_bytes(
                b"" if draws == "empty" else b"i" * 64)
        return Ran(code)

    monkeypatch.setattr(render, "page_size", size)
    monkeypatch.setattr(render.subprocess, "run", run)
    return seen


def erase(png, dest, **kw):
    return render.erase(png, WORDS, [0, 1], dest, engine="browser",
                        chrome="/bin/true", **kw)


class TestNothingStaleSurvives:
    def test_a_previous_run_is_not_blessed_as_this_one(self, page, tmp_path,
                                                       monkeypatch):
        """`dest.exists()` asks whether a file is there, never whether this
        run wrote it, and both callers write to one fixed path. Chrome
        exits 0 on a missing `file://` url, so the likeliest failure used
        to republish the previous image."""
        dest = tmp_path / "erasure.png"
        dest.write_bytes(b"yesterday's picture")
        sized(monkeypatch, 600, 400, draws=False)
        with pytest.raises(RuntimeError, match="drew nothing"):
            erase(page, dest)
        assert not dest.exists(), "the stale image has to go, not pass"

    def test_a_browser_that_exits_nonzero_is_refused(self, page, tmp_path,
                                                     monkeypatch):
        sized(monkeypatch, 600, 400, code=3)
        with pytest.raises(RuntimeError, match="exited 3"):
            erase(page, tmp_path / "out.png")

    def test_a_timeout_leaves_nothing_at_the_publish_path(self, page,
                                                          tmp_path,
                                                          monkeypatch):
        """A part-written png at the path the publisher reads is worse
        than no png, because the next run's existence check blesses it."""
        dest = tmp_path / "out.png"

        def run(args, **kw):
            out = next(a for a in args if a.startswith("--screenshot="))
            Path(out.removeprefix("--screenshot=")).write_bytes(b"half")
            raise subprocess.TimeoutExpired(args, 60)

        monkeypatch.setattr(render, "page_size", lambda *a, **k: (600, 400))
        monkeypatch.setattr(render.subprocess, "run", run)
        with pytest.raises(subprocess.TimeoutExpired):
            erase(page, dest)
        assert not dest.exists()

    def test_the_drawn_size_is_read_back(self, page, tmp_path, monkeypatch):
        """An unknown flag is ignored silently, so a renamed
        `--force-device-scale-factor` is indistinguishable from one that
        was honoured until the size is read back."""
        sized(monkeypatch, 600, 400, drawn=(1200, 800))
        with pytest.raises(RuntimeError, match="1200x800"):
            erase(page, tmp_path / "out.png")

    def test_an_empty_file_counts_as_nothing_drawn(self, page, tmp_path,
                                                    monkeypatch):
        """A browser that creates the file and writes no bytes into it.
        Checking existence alone ships that as a clean exit."""
        dest = tmp_path / "out.png"
        sized(monkeypatch, 600, 400, draws="empty")
        with pytest.raises(RuntimeError, match="drew nothing"):
            erase(page, dest)

    def test_nothing_to_cover_raises(self, page, tmp_path, monkeypatch):
        """`_whiteout` copies the page through here. An empty box list has
        several causes and the poem being the whole page is only one."""
        sized(monkeypatch, 600, 400)
        with pytest.raises(RuntimeError, match="nothing to draw"):
            render.erase(page, WORDS, list(range(len(WORDS))),
                         tmp_path / "out.png", engine="browser",
                         chrome="/bin/true")

    def test_the_document_does_not_outlive_the_render(self, page, tmp_path,
                                                      monkeypatch):
        sized(monkeypatch, 600, 400)
        erase(page, tmp_path / "out.png")
        assert not list(tmp_path.glob("*.html")), "scaffolding, not output"


class TestTheShadowComesFromTheRealPaper:
    def test_an_explicit_fluid_still_samples_the_page(self, page, tmp_path,
                                                      monkeypatch):
        """`--fluid` says what the stroke is mixed from. The shadow falls
        on paper, so skipping the sample left it reading pure white, which
        on a dark page is a halo lighter than paper and fluid both."""
        asked = []
        monkeypatch.setattr(render, "page_background",
                            lambda *a, **k: asked.append(1) or (24, 24, 28))
        sized(monkeypatch, 600, 400)
        erase(page, tmp_path / "out.png", color="#ffffff")
        assert asked, "the background has to be sampled whatever the fluid is"


class TestTheOutputPathNeedNotBeAbsolute:
    def test_a_relative_capture_path_still_renders(self, tmp_path,
                                                   monkeypatch):
        """`cli.py` defaults `--out` to a relative `Path("out")`, and
        `Path.as_uri()` raises on anything relative. Every earlier run
        passed an absolute path, so this never showed."""
        monkeypatch.chdir(tmp_path)
        png = Path("out") / "page.png"
        png.parent.mkdir()
        png.write_bytes(b"not really a png")
        monkeypatch.setattr(render, "page_background", lambda *a, **k: PAPER)
        seen = sized(monkeypatch, 600, 400)
        assert erase(png, Path("out") / "erasure.png").exists()
        # The document lives in a scratch directory now, so a bare filename
        # would resolve against that and the page would never load. The
        # marks would draw over nothing and the render would look clean.
        assert f'xlink:href="{png.resolve().as_uri()}"' in seen["doc"]
        assert f'xlink:href="{png.name}"' not in seen["doc"]


class TestTheBrowserIsToldWhatItNeeds:
    """Nothing asserted the argv, so a flag could be dropped or spelled in
    a way a real Chrome rejects and the suite would stay green."""

    def argv(self, page, tmp_path, monkeypatch, **kw):
        seen = sized(monkeypatch, 600, 400)
        erase(page, tmp_path / "out.png", **kw)
        return seen["argv"]

    def test_every_pinned_flag_is_passed(self, page, tmp_path, monkeypatch):
        got = self.argv(page, tmp_path, monkeypatch)
        missing = [f for f in render.CHROME_FLAGS if f not in got]
        assert not missing, missing

    def test_the_screenshot_flag_is_one_argument(self, page, tmp_path,
                                                 monkeypatch):
        """Split into two entries Chrome treats the path as a url to open
        and writes no screenshot, while exiting 0."""
        got = self.argv(page, tmp_path, monkeypatch)
        joined = [a for a in got if a.startswith("--screenshot=")]
        assert len(joined) == 1
        assert "--screenshot" not in got, "the bare flag means it was split"

    def test_the_window_is_the_size_of_the_image(self, page, tmp_path,
                                                 monkeypatch):
        got = self.argv(page, tmp_path, monkeypatch)
        flag = next(a for a in got if a.startswith("--window-size="))
        w, h = (int(n) for n in flag.removeprefix("--window-size=").split(","))
        assert (w, h) == render.page_size(tmp_path / "out.png")

    def test_the_device_scale_is_pinned_to_one(self, page, tmp_path,
                                               monkeypatch):
        """A render at another scale is a different image at the same
        seed, and the size check downstream is what would notice."""
        assert "--force-device-scale-factor=1" in self.argv(
            page, tmp_path, monkeypatch)

    def test_the_caller_can_set_the_timeout(self, page, tmp_path,
                                            monkeypatch):
        """`erase` passed thirteen positional arguments and never this
        one, so `min(timeout, 30)` was a constant expression."""
        got = self.argv(page, tmp_path, monkeypatch, timeout=5)
        assert "--virtual-time-budget=5000" in got

    def test_the_budget_never_outruns_the_wall_clock(self, page, tmp_path,
                                                     monkeypatch):
        got = self.argv(page, tmp_path, monkeypatch, timeout=600)
        assert "--virtual-time-budget=30000" in got
