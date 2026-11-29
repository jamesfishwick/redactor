"""Read a page's words and their positions from the browser, not from a picture.

Erasure needs two things about every word: what it says and where it sits. OCR
of a screenshot supplies both badly. It misreads (`TypeSafeAl`, `ona`, `vy`),
it sees only as much of the page as the screenshot was tall, and it reports
nav, logos and footers as ordinary text, which then have to be guessed at
afterwards with an article extractor.

The browser already knows all of it exactly. A Range around each word gives a
precise box, and `closest('nav, footer, ...')` says whether the word is page
furniture rather than prose. On one page that read 605 words, split 487 body to
118 chrome, against 358 from OCR of the same page.

OCR still earns its place on an image of text, where there is no DOM to ask.
It does not earn it here.
"""

from __future__ import annotations

from dataclasses import dataclass

# Walks text nodes, measures each word, and marks the ones inside page
# furniture. Runs in the page, so it sees the laid-out result rather than the
# markup: text hidden by CSS is skipped because its box has no size.
EXTRACT = r"""() => {
  const SKIP = new Set(['SCRIPT','STYLE','NOSCRIPT','SVG','HEAD','TEXTAREA']);
  // Consent dialogs, newsletter overlays and cookie bars are ordinary divs,
  // so the landmark elements alone do not catch them. They read as body text
  // and then turn up in the poem: one page erased down to its own cookie
  // banner, which is the page's lawyers rather than the page.
  // A blocklist only catches the furniture somebody has already seen. A BBC
  // article's share row sits inside the article element and matches none of
  // these, so "Share Save Add" reached a poem. Readability already computed
  // the article's text and does not include it, so the list below is the
  // coarse pass and `window.__redactorRead` is the fine one.
  const CHROME = [
    'nav', 'header', 'footer', 'aside', 'form',
    '[role=navigation]', '[role=banner]', '[role=contentinfo]',
    '[role=search]', '[role=dialog]', '[role=alertdialog]',
    '[aria-modal=true]', 'dialog',
    '[id*=cookie i]', '[class*=cookie i]',
    '[id*=consent i]', '[class*=consent i]',
    '[id*=gdpr i]', '[class*=gdpr i]',
    '[class*=newsletter i]', '[class*=subscribe i]',
    '[class*=paywall i]', '[class*=modal i]', '[class*=popup i]',
    '[class*=banner i]', '[class*=notice i]',
  ].join(',');
  // A control is not prose. Its label reads like a word and behaves like a
  // word, so the allowlist can vouch for it when the article happens to use
  // the same word: a BBC share row put "Save" into the pool from inside a
  // <button aria-label="Save">. No page writes its article inside a button.
  const CONTROL = 'button,select,option,label,summary,[role=button],[role=tab]';
  // Hosts a "follow us" trailer links to. The trailer sits in an ordinary
  // <p> inside the article, matches no furniture selector, and an article
  // extractor run over the rendered DOM keeps it, so nothing else sees it.
  // Two or more of these in one block is a social row rather than a
  // sentence that happens to name a website.
  const SOCIAL = ['facebook.', 'twitter.', '//x.com', 'instagram.', 'tiktok.',
                  'youtube.', 'youtu.be', 'linkedin.', 'whatsapp.', 'wa.me',
                  'threads.net', 'bsky.app', 'reddit.', 'pinterest.',
                  'snapchat.', 't.me/', 'mastodon', 'tumblr.'];
  const socialRow = (el) => {
    const block = el.closest('p,li,figcaption,footer,div');
    if (!block) return false;
    const hit = new Set();
    for (const a of block.querySelectorAll('a[href]')) {
      const h = a.getAttribute('href').toLowerCase();
      for (const s of SOCIAL) if (h.includes(s)) hit.add(s);
    }
    return hit.size >= 2;
  };
  const out = [];
  const HEADING = new Set(['H1','H2','H3','H4','H5','H6']);
  let section = 0;
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walk.nextNode())) {
    const parent = node.parentElement;
    if (!parent || SKIP.has(parent.tagName)) continue;
    // A heading starts a new section, so a long document can be cut at its own
    // seams instead of at an arbitrary word count.
    if (HEADING.has(parent.tagName)) section++;
    const style = getComputedStyle(parent);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    // The article's own text as an allowlist over whole text nodes, set from
    // Python before this runs. Matching an extractor's output back token by
    // token loses alignment on the first common word, but asking whether a
    // whole node's string occurs in it is a different question and it holds:
    // a share button is its own node reading "Share", and no extractor puts
    // "Share" in the article. On one BBC page this takes 533 body words to
    // 422, dropping the share row, the timestamps and the related headlines.
    //
    // Left unset where the extractor declined, so such a page falls back to
    // the selector list rather than coming back empty.
    //
    // Matched without regard to case and only on whole words. Plain
    // `includes` answered a question close enough to the right one to look
    // correct and differ: a cell reading "the quiet harbour kept its little
    // boats" was called furniture because the paragraph holding those words
    // opens them with a capital, and a short node matched wherever its
    // letters fell inside a longer word.
    const read = window.__redactorRead;
    const nodeText = node.nodeValue.replace(/\s+/g, ' ').trim();
    let offArticle = false;
    if (read && nodeText) {
      const lit = nodeText.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const edge = '[^\\p{L}\\p{N}]';
      offArticle = !new RegExp(`(^|${edge})${lit}(${edge}|$)`, 'iu').test(read);
    }
    const furniture = !!parent.closest(CHROME) || !!parent.closest(CONTROL)
                      || socialRow(parent);
    const re = /\S+/g;
    let match;
    while ((match = re.exec(node.nodeValue))) {
      const range = document.createRange();
      range.setStart(node, match.index);
      range.setEnd(node, match.index + match[0].length);
      const box = range.getBoundingClientRect();
      if (box.width < 1 || box.height < 1) continue;
      out.push({
        t: match[0],
        x: Math.round(box.x + scrollX), y: Math.round(box.y + scrollY),
        w: Math.round(box.width), h: Math.round(box.height),
        chrome: furniture, off: offArticle, sec: section,
      });
    }
  }
  return out;
}"""


def slice_between(words, start: str, end: str | None = None):
    """Keep the words from the first `start` up to the next `end`.

    Some pages are a whole document rather than an article. Chapter 1 of the
    Copyright Act is 72,731 words in one URL, and erasing "the chapter" is not
    a thing anyone means: the unit is a section. This takes one out by its own
    heading text, so a fragment like #107 becomes a source.

    Matching is on the joined text, so a heading split across elements still
    matches, and the comparison ignores case and runs of whitespace.
    """
    import re as _re

    def norm(t: str) -> str:
        return _re.sub(r"\s+", " ", t).strip().lower()

    joined, spans = "", []
    for i, w in enumerate(words):
        spans.append((len(joined), i))
        joined += norm(w.text) + " "

    begin = joined.find(norm(start))
    if begin < 0:
        return []
    stop = joined.find(norm(end), begin + 1) if end else -1
    if stop < 0:
        stop = len(joined)

    first = next((i for off, i in spans if off >= begin), 0)
    last = next((i for off, i in reversed(spans) if off < stop), len(words) - 1)
    return words[first:last + 1]


@dataclass(frozen=True)
class Read:
    words: list        # redactor.source.Word
    png: str           # full-page screenshot the boxes refer to
    title: str
    sections: list     # heading index per word, parallel to `words`


# A ceiling on render cost, not on what any tool will accept. ImageMagick's
# own height limit is 36 petapixels and Chrome screenshots 40,000px without
# complaint; the comment here used to say ImageMagick refused anything over
# 32,000px, which is wrong. What a tall capture costs is time: one motion
# blur runs 36s at 16,000px, 69s at 30,000 and 94s at 40,000.
MAX_CAPTURE = 30000

# A site that declines automated access still answers with a page, and that
# page has words on it. One of them was published as an erasure of a Pulitzer
# finalist, having actually been made from the interstitial. A challenge is not
# a short page to be skipped for thinness, it is the wrong page entirely.
CHALLENGE = (
    "performing security verification",
    "checking your browser",
    "enable javascript and cookies",
    "verify you are human",
    "just a moment",
    "access denied",
    "request blocked",
    "unusual traffic",
    "are you a robot",
)


def is_challenge(words) -> bool:
    text = " ".join(getattr(w, "text", w) for w in words[:80]).lower()
    return any(phrase in text for phrase in CHALLENGE)


def _article_text(html: str) -> str:
    """The page's content as an article extractor reports it, or "".

    Runs in process, so it cannot fail the way a CDN script tag can. Precision
    is favoured over recall because this is a filter: a word trafilatura drops
    is a word the poem loses, and a word it keeps wrongly is furniture in the
    gallery.
    """
    try:
        import trafilatura
    except ImportError:
        return ""
    try:
        got = trafilatura.extract(html, include_comments=False,
                                  include_tables=False, favor_precision=True)
    except Exception:  # noqa: BLE001 - a page it cannot parse is not a crash
        return ""
    return " ".join((got or "").split())


KEEP_AT_LEAST = 0.34
"""How much of the selector-filtered page the allowlist must leave standing.

The allowlist is a refinement, so a page it nearly empties is a page it has
misread, and letting it win there turns a readable page into no page at all.
Measured retention where it works: 79% on a BBC article, 100% on a long blog
post and 100% on an old table-built page. One BBC request returned a variant
that aligned with nothing and left zero words, which is the case this bounds.
A third is well under every working figure and well over that one.
"""


def _body_words(raw):
    """The words to erase from, and why that set was chosen.

    Returns `(words, note)`. The note is empty when the allowlist was used and
    names the fallback when it was not, because a page read by the coarse
    filter alone can carry furniture into a poem and that should not be silent.
    """
    coarse = [w for w in raw if not w["chrome"]]
    fine = [w for w in coarse if not w.get("off")]
    if not coarse:
        return coarse, ""
    if len(fine) >= KEEP_AT_LEAST * len(coarse):
        return fine, ""
    return coarse, (f"the article text matched {len(fine)} of {len(coarse)} "
                    f"words, so page furniture was filtered by selectors alone")


# How far two words may sit apart and still be one line, as a multiple of
# their own height, so the test scales with the type rather than assuming a
# size. Measured over four pages: an ordinary word space runs 3 to 14 pixels
# against a median height of 16 to 18, and the gap between two cells of a
# table row was 279.
LINE_GAP = 1.0


def _page_lines(boxes, gap_ratio: float = LINE_GAP) -> list[str]:
    """Group words into the stretches of ink a reader sees as one line.

    Contiguity is the project's whole claim to inheriting the source's
    grammar, so what counts as one line decides which poems exist. Two
    earlier answers asked the DOM instead of the page. Keying on the tag
    name called both cells of a table row one line, because both are TD on
    one baseline, and a run joined `boats` to `asleep` across 279 pixels.
    Keying on the element fixed that and kept the opposite error: an anchor
    or an emphasis inside a paragraph is its own element, so two words a
    reader sees four pixels apart were two runs.

    Measured over four pages, the pairs the element rule split had the same
    gaps as the pairs it joined, 0 to 5 pixels against 3 to 14, because they
    are all ordinary word spaces and the split was a tag boundary. So the
    question is asked of the ink: do these two boxes share a row, and is
    what lies between them a space rather than a column.

    Takes boxes rather than words so it can be checked without a browser.
    """
    ids: list[str] = []
    n = 0
    prev = None
    for x, y, w, h in boxes:
        if prev is not None:
            px, py, pw, ph = prev
            tall = max(h, ph) or 1
            # Overlapping vertically is what puts them on one row. A wrapped
            # line starts below this one and fails it.
            row = y < py + ph and y + h > py
            gap = x - (px + pw)
            # Boxes overlap by a pixel or two often enough to matter, so a
            # small negative gap is still a space. A large one means the
            # next word starts back before this one, which is a new column.
            if not (row and -tall / 2 <= gap <= tall * gap_ratio):
                n += 1
        ids.append(f"r{n}")
        prev = (x, y, w, h)
    return ids


def read(url: str, png, *, width: int = 1100, height: int = 1400,
         timeout: int = 45000, settle: int = 2500, section: str = "",
         body_only: bool = True, log=None) -> Read | None:
    """Screenshot the page and return its words with exact boxes.

    The screenshot is full-page so that every box the DOM reports falls inside
    the image. A viewport-sized one would leave most words pointing off the
    bottom of it.

    Waits for `domcontentloaded` and then a fixed settle, not for
    `networkidle`. An ad-heavy page keeps connections open indefinitely, so
    networkidle never fires and the read times out on a page that rendered
    fine seconds earlier. The settle covers content that arrives late.

    The capture is clipped to the words that will actually be used, chosen
    before the browser closes. A whole statute rendered full-page is 103,102
    pixels tall and no image tool will open it, and the rest of it is not the
    poem's page in any case.
    """
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        # Worth distinguishing from a page that would not read. Without this
        # the whole DOM path vanishes and the caller falls back to OCR, which
        # is the slower reader giving worse words, and says nothing about why.
        if log:
            log("playwright is not installed, so the DOM cannot be read. "
                "Install it with `uv sync --extra browser` and "
                "`playwright install chromium`.")
        return None

    from .source import Word, normalize_ok

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=["--no-sandbox"])
        try:
            page = browser.new_page(viewport={"width": width, "height": height})
            page.goto(url, wait_until="domcontentloaded", timeout=timeout)
            page.wait_for_timeout(settle)
            body = _article_text(page.content())
            if body:
                page.evaluate(SET_ARTICLE_TEXT, body)
            raw = page.evaluate(EXTRACT)
            title = page.title()
            if body_only:
                raw, why = _body_words(raw)
                raw = [dict(w, chrome=False) for w in raw]
                if why and log:
                    log(why)
            kept = _choose(raw, body_only, section)
            if log and kept and not section and len(kept) < len(raw):
                # Which part of a long page was drawn, so a reader can ask
                # for a different one by name instead of guessing why the
                # poem came from where it did.
                head = " ".join(w["t"] for w in kept[:7])
                log(f"read {len(kept)} words of {len(raw)}, starting \"{head}\"")
            if not kept or is_challenge([w["t"] for w in kept]):
                browser.close()
                return None
            clip = _clip(kept, width)
            kept = _within(kept, clip)
            if not kept:
                browser.close()
                return None
            page.screenshot(path=str(png), full_page=True, clip=clip)
        except Exception:  # noqa: BLE001 - a browser fails unpredictably
            browser.close()
            return None
        browser.close()

    words, sections = [], []
    # The same gate the OCR path applies when it builds words. Only that path
    # had it, so punctuation and bare numerals reached the pool through the
    # browser and nowhere else: 28 of 186 words on one Wikipedia read, 97 of
    # 362 on a gallery index.
    kept = [w for w in kept if normalize_ok(w["t"])]
    lines = _page_lines([(w["x"], w["y"], w["w"], w["h"]) for w in kept])
    for w, line in zip(kept, lines, strict=True):
        words.append(Word(
            text=w["t"],
            # Boxes are reported against the page, the capture starts at the
            # clip, so positions move with it.
            left=w["x"] - clip["x"], top=w["y"] - clip["y"],
            width=w["w"], height=w["h"],
            line=line,
        ))
        sections.append(w.get("sec", 0))
    return Read(words, str(png), title, sections) if words else None


# Mozilla Readability used to run here, fetched from a CDN, to mark the
# article element so EXTRACT could keep what was inside it. Two measurements
# retired it. The box is a worse filter than the text: on an old table-built
# page it enclosed two words of 362, and ANDing the two kept the two. And the
# fetch sat inside a `try/except: pass`, so a slow one silently dropped the
# filter and a share row reached a poem.
#
# `_article_text` replaced it. It runs in process, which is the whole point.

SET_ARTICLE_TEXT = "t => { window.__redactorRead = t; }"


def _choose(raw, body_only: bool, section: str):
    """The words to work with, decided before the browser closes.

    The whole article, less its furniture. A long page used to have one of
    its heading-delimited sections drawn at random instead, and the bar for
    that was 300 words, which is an article rather than a document: one
    956-word Wikipedia page came back as 186 words, and the candidate space
    is roughly exponential in the words available, so most of the poems the
    page could make never existed.

    Nothing is cut here now. `Space.MAX_WORDS` is the real ceiling and it
    truncates in one documented place, which at 15,000 words costs 56
    seconds and 86MB to build one form's table against a 90-second rung
    budget. Ask for a part by name with `section` and that part is used.
    """
    pool = [w for w in raw if not (body_only and w["chrome"])]
    if not pool:
        return []
    if section:
        named = _named_raw(pool, section)
        if named:
            return named
    return pool


def _named_raw(pool, start: str):
    import re as _re
    want = _re.sub(r"\s+", " ", start).strip().lower()
    joined, offsets = "", []
    for i, w in enumerate(pool):
        offsets.append((len(joined), i))
        joined += _re.sub(r"\s+", " ", w["t"]).strip().lower() + " "
    at = joined.find(want)
    if at < 0:
        return []
    begin = next((i for off, i in offsets if off >= at), 0)
    seen, end = [], begin
    while end < len(pool):
        sec = pool[end].get("sec", 0)
        if sec not in seen:
            if len(seen) == 2:
                break
            seen.append(sec)
        end += 1
    return pool[begin:end]


# Where the enumerator stops reading. A section longer than this is rendered
# and then truncated, so the words past it cost time and buy nothing.
def _clip(kept, width: int) -> dict:
    top = max(0, min(w["y"] for w in kept) - 60)
    bottom = max(w["y"] + w["h"] for w in kept) + 60
    return {"x": 0, "y": top, "width": width,
            "height": min(bottom - top, MAX_CAPTURE)}


def _within(kept, clip) -> list:
    """The words the capture actually holds.

    A word outside the clip still has a box, and the box still points at
    somewhere on the page, so it would be kept, erased around and rendered
    against pixels the image does not contain. The clip is a ceiling on
    height, so what it cuts is the bottom of a very long page.
    """
    floor_ = clip["y"] + clip["height"]
    return [w for w in kept if w["y"] >= clip["y"] and w["y"] + w["h"] <= floor_]


def named_section(read: Read, start: str, cap: int = 4000):
    """The part of a page that begins at `start` and ends where it does.

    `slice_between` with no end marker runs to the end of the document, which
    on a page holding a whole statute is tens of thousands of words: asking for
    section 107 that way returns everything after it. The heading index already
    records where each part stops, so the end comes from the page's own
    structure rather than from a second marker the asker has to supply.
    """
    chosen = slice_between(read.words, start)
    if not chosen:
        return []
    begin = len(read.words) - len(chosen)
    if read.sections:
        # A heading is its own element, so it gets its own index and the body
        # it introduces gets the next one. Stopping at the first change
        # therefore returns the heading alone: on section 107 that was eight
        # words, the title and nothing under it. Run on until a third index
        # appears, which is the following heading.
        seen, end = [], begin
        while end < len(read.words):
            sec = read.sections[end]
            if sec not in seen:
                if len(seen) == 2:
                    break
                seen.append(sec)
            end += 1
        chosen = read.words[begin:end]
    return chosen[:cap]


def largest_section(read: Read, floor: int = 150):
    """The longest run of words under one heading.

    Preferred over truncating a long page, which cuts wherever the count runs
    out. Chapter 1 of the Copyright Act is 60,280 words in one URL and reading
    it costs 29 seconds before anything is enumerated, while the section that
    is actually about this project is 184 words and costs 8 seconds end to end.
    Cheaper and a better unit at the same time.
    """
    if not read.sections or len(read.words) < floor * 2:
        return read.words
    runs: dict[int, list] = {}
    for word, sec in zip(read.words, read.sections, strict=False):
        runs.setdefault(sec, []).append(word)
    best = max(runs.values(), key=len)
    return best if len(best) >= floor else read.words


def read_page(url: str, png, *, width: int = 1100, height: int = 5000,
              section: str = "", least: int = 120, log=None):
    """Words for a page, from the DOM where it answers and OCR where it does not.

    The DOM is asked first and OCR is the fallback, not the other way round.
    A browser knows each word exactly and knows whether it sits in a nav or a
    footer; OCR guesses at both. OCR stays for the case the DOM cannot answer,
    such as a page that is an image of text.

    `least` is how many words make a page worth erasing, and it does two jobs:
    a DOM read thinner than this is treated as a failure worth falling back
    from, and a page still thinner than it after both readers is refused. A
    caller erasing one page on request can set it low; one publishing
    unattended should not.

    Returns `(words, screenshot path)`, or None when neither reader found
    enough. Both callers went through here rather than keeping a copy, because
    the copy that lived in the CLI stayed on OCR through every improvement the
    DOM path gained and quietly read a different page from the agent.

    The read makes no random choice, so it needs no generator: it returns
    the whole article every time. It drew one heading-delimited section at
    random until the measurement showed what that cost.
    """
    from pathlib import Path

    from . import source

    words = shot = None
    # The section is chosen inside the read, not after it. The capture is
    # clipped to whatever was chosen, so asking afterwards would clip to the
    # wrong part of the page and then look for the section in it.
    got = read(url, png, width=width, section=section, log=log)
    if got is not None:
        shot, words = Path(got.png), got.words
        if section and len(words) < least and log:
            log(f"section {section!r} gave {len(words)} words")

    if words is None or len(words) < least:
        if log:
            log(f"the DOM gave {0 if words is None else len(words)} words, "
                f"reading the page again with OCR")
        try:
            shot = source.screenshot(url, png, width=width, height=height)
            html = source.page_html(url)
            pairs = source.article_bigrams(html) if html else None
            ocr = source.from_image(shot, pairs=pairs)
            if len(ocr) < least and pairs is not None:
                ocr = source.from_image(shot)
            # The DOM path rejects a page that only answered with a bot
            # challenge. Reading the same page again with a different tool
            # would erase the challenge, which is what this guards against.
            if is_challenge([w.text for w in ocr]):
                return None
            if words is None or len(ocr) > len(words):
                words = ocr
        except Exception:  # noqa: BLE001 - OCR is already the fallback
            if words is None:
                return None

    # This check is what keeps the words and the image a matched pair, so it
    # cannot be relaxed on its own. OCR writes its screenshot over the DOM's
    # capture and at a different scale, while the words are only replaced when
    # OCR returns more of them, so "DOM words, OCR image" is a reachable
    # assignment and its boxes would land nowhere near the text. Every path
    # that reaches it is under `least` and refused here.
    if words is None or len(words) < least:
        return None
    return words, shot
