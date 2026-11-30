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
  const BLOCK = 'p,li,ul,ol,figcaption,footer,div,h1,h2,h3,h4,h5,h6,'
              + 'section,article';
  const WORDCH = /[\p{L}\p{N}]/u;
  // Whether a block shows a word that is not a link's label. A share row
  // shows none: everything in it is something to click. A sentence that
  // happens to link to a platform shows the prose around the link.
  const showsProse = (el) => {
    const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    let n, out = '';
    while ((n = w.nextNode())) {
      const link = n.parentElement && n.parentElement.closest('a');
      if (link && el.contains(link)) continue;
      out += n.nodeValue;
    }
    return WORDCH.test(out);
  };
  // The platforms a block links to. `own` drops the links inside its child
  // blocks, which belong to those children rather than to it.
  const hosts = (block, own) => {
    const hit = new Set();
    for (const a of block.querySelectorAll('a[href]')) {
      if (own && a.parentElement.closest(BLOCK) !== block) continue;
      const h = a.getAttribute('href').toLowerCase();
      for (const s of SOCIAL) if (h.includes(s)) hit.add(s);
    }
    return hit;
  };
  const socialRow = (el) => {
    let block = el.closest(BLOCK);
    if (!block) return false;
    // A block with prose of its own is judged on its own links. `closest`
    // climbs, so a heading or a bare run of prose resolves to the wrapper
    // div, and a wrapper on a news page holds the share row as well as the
    // body. Counting the row's links against it took a measured 23 of 23
    // words as furniture, headline included.
    if (showsProse(block)) return hosts(block, true).size >= 2;
    // Nothing here but link labels, so the row may be wider than this
    // block. Climb while that still holds, because a row built as
    // <ul><li><a> puts one platform in each <li> and matched nothing when
    // the innermost block had the last word; a row of one <div> per icon
    // escaped the same way. The climb stops at the first block showing
    // prose, which is what keeps it inside the row.
    while (block.parentElement) {
      const up = block.parentElement.closest(BLOCK);
      if (!up || showsProse(up)) break;
      block = up;
    }
    return hosts(block, false).size >= 2;
  };
  const out = [];
  // Hoisted: the allowlist is the same for every node on the page. Its
  // word-character test is WORDCH, declared above because the furniture
  // rules use it too.
  const read = window.__redactorRead;
  const lowerRead = read ? read.toLowerCase() : '';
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
    // Scanned rather than compiled. Building a pattern out of the node's
    // own text made its length the engine's problem. V8 refuses a pattern
    // past a size limit, and where that limit falls depends on the build
    // and on what the escaping adds, so the only safe statement is that a
    // long enough node throws. A <pre>-wrapped plain-text document is one
    // such node, so a statute or a Gutenberg page took down the whole read
    // through the broad except below. Searching for the string and checking the two
    // characters either side answers the same question and cannot throw.
    const nodeText = node.nodeValue.replace(/\s+/g, ' ').trim();
    let offArticle = false;
    if (lowerRead && nodeText) {
      const probe = nodeText.toLowerCase();
      let at = lowerRead.indexOf(probe);
      while (at !== -1) {
        const before = at === 0 ? '' : lowerRead[at - 1];
        const after = lowerRead[at + probe.length] || '';
        if (!WORDCH.test(before) && !WORDCH.test(after)) break;
        at = lowerRead.indexOf(probe, at + 1);
      }
      offArticle = at === -1;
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
    obstacles: tuple = ()
    """Boxes the page shows and the pool refused: furniture, off-article
    text, and tokens no form can count.

    The render needs them and nothing else does. `_halo` pads a restored
    run until it nearly reaches whatever could be uncovered, and it asks
    `words` what that is, so ink absent from `words` is ink the clamp
    cannot see. Measured: a poem reading "in and" published an image
    reading "in 1  5 and", because the pad to the next kept word is wide
    where the gap to the refused one is not.

    Carried rather than inferred, since by the time the render runs the
    only record that a box was ever there is this.
    """


@dataclass
class Verdict:
    """Why a read ended as it did, for a caller that is about to try again.

    A page the browser refused and a page it could not read both come back
    as None, and the difference decides whether a second reader may publish.
    OCR exists for the page the DOM could not read. It must not become a way
    around the page the DOM refused, which is the same pixels read by a
    worse tool.

    """

    refused: bool = False


# A ceiling on render cost rather than on what a tool will accept. Neither
# ImageMagick nor Chrome refuses a capture this tall. The height limit is a
# local resource setting rather than a property of either, and both handled
# 40,000px on the machine this was measured on.
#
# What a tall capture costs is time, roughly in proportion: one motion blur
# over 40,000px took about 2.6 times what the same blur took over 16,000.
# The ratio is the claim, since the seconds would be this machine's.
#
# 30,000 is a budget rather than a measurement, so moving it is a decision
# about how long a render may take. `_within` drops whatever falls past it,
# so raising it buys page and lowering it drops words.
MAX_CAPTURE = 30000

# A site that declines automated access still answers with a page, and that
# page has words on it. One of them was published as an erasure of a Pulitzer
# finalist, having actually been made from the interstitial. A challenge is not
# a short page to be skipped for thinness, it is the wrong page entirely.
# Enumerated rather than generalised. The obvious generalisation of the three
# "human" entries is the bare "you are human", and that is ordinary English:
# measured, it refused an essay whose opening asked "whether you are human in
# any sense the word still carries", which is the kind of page this erases.
# One indefinite article is enough to need another entry, so this list is
# incomplete by construction and every entry carries a test.
CHALLENGE = (
    "performing security verification",
    "checking your browser",
    "enable javascript",
    "turn javascript on",
    "verifying you are human",
    "verify you are human",
    "verify that you are human",
    "just a moment",
    "access denied",
    "request blocked",
    "unusual traffic",
    "you have been blocked",
    "are you a robot",
    # Both carry their surrounding instruction, because the short forms are
    # ordinary English: "a person is not a robot" and "the press and hold
    # gesture" were both refused, and a refusal now stops all three readers.
    "i'm not a robot",
    "press and hold to confirm",
    "incapsula incident",
    "pardon our interruption",
)

# A consent wall is the same shape of mistake, a page that answers with words
# on it that is not the page, and `_choose` has a branch that can let one
# through. These are kept apart from CHALLENGE because they are collocations
# rather than interstitial boilerplate: an article about privacy law says
# "legitimate interest" and a finance page says "manage options", and judged
# against every read they refused ordinary prose. They apply wherever the
# words reaching this were not furniture-filtered, which is the rescue branch
# in `_choose` and every OCR read: OCR reads the screenshot, so it takes the
# nav, the footer and any overlay along with the page whatever the DOM
# decided about them.
# Matched against the wording the IAB framework actually produces. "We and
# our partners" never appears, because the count is interpolated into it
# ("We and our 1,438 partners"), and "store and access information" misses
# the canonical "store and/or access information". Both were in this list
# and neither could fire.
CONSENT = (
    "partners store",
    "manage options",
    "legitimate interest",
    "accept all cookies",
    "access information on a device",
    "non-essential cookies",
)


def is_challenge(words, consent: bool = False) -> bool:
    """Is this the wrong page? `consent` widens it to consent-wall wording.

    The two lists get different windows. An interstitial puts its phrase
    first, so CHALLENGE is judged on the opening words, and it has to be:
    the list holds ordinary English, and a body that says "just a moment" in
    earnest should not lose its page. A consent wall sits under the site's
    own masthead, so there is no such window to use. Measured, with the
    window applied to both: eighty words of filler ahead of a wall hid every
    phrase in it.
    """
    lower = [str(getattr(w, "text", w)).lower() for w in words]
    if any(phrase in " ".join(lower[:80]) for phrase in CHALLENGE):
        return True
    if not consent:
        return False
    whole = " ".join(lower)
    return any(phrase in whole for phrase in CONSENT)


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


def _body_words(raw, allowlisted: bool):
    """The words to erase from, why that set was chosen, and whether it is
    vouched for.

    Returns `(words, note, rescued)`. The note is empty when the allowlist
    was used and names the fallback when it was not, because a page read by
    the coarse filter alone can carry furniture into a poem and that should
    not be silent.

    `rescued` is the harder case: the selectors took every word. That is
    more often the selectors over-reaching than a page with no body, since
    CHROME carries substring matchers like `[class*=banner i]` and a
    content wrapper named for one of them swallows the page. One album page
    lost all 261 of its words that way. It can equally be a page that is
    nothing but furniture, and nothing here tells the two apart, so the
    words are kept and the caller is told they are unverified. That is what
    puts CONSENT in front of them.

    `allowlisted` says whether the article extractor produced anything. It
    cannot be inferred from the words: when the extractor declines, nothing
    sets the allowlist, every word comes back without an `off` key, the fine
    pass keeps all of them, retention is 100%, and a page filtered by
    selectors alone reported itself as allowlist-verified. `_article_text`
    returns nothing on an ImportError, on an extract exception, and whenever
    trafilatura finds no article, which it does on short and table-built
    pages.

    So it is asked for, not defaulted. A default of True is the bug above
    with a nicer face: a caller who omits it gets a selector-only read
    reported as verified, and the omission is invisible at the call site.
    """
    coarse = [w for w in raw if not w["chrome"]]
    if not coarse:
        return list(raw), "", bool(raw)
    if not allowlisted:
        return coarse, ("the article extractor returned nothing, so page "
                        "furniture was filtered by selectors alone"), False
    fine = [w for w in coarse if not w.get("off")]
    if len(fine) >= KEEP_AT_LEAST * len(coarse):
        return fine, "", False
    return coarse, (f"the article text matched {len(fine)} of {len(coarse)} "
                    f"words, so page furniture was filtered by selectors "
                    f"alone"), False


# How far two words may sit apart and still be one line, as a multiple of
# their own height, so the test scales with the type rather than assuming a
# size. Measured over four pages: an ordinary word space runs 3 to 14 pixels
# against a median height of 16 to 18, and the gap between two cells of a
# table row was 279.
LINE_GAP = 1.0


def _ink_runs(boxes, lines, survives):
    """`(box, line)` for the boxes a poem may use, ids broken at every gap.

    Grouping runs over every box the capture holds, so a dropped one does
    not leave a hole the grouper reads as a column. That is the right
    question for the gap and the wrong one for the run: ink the pool
    refuses is still ink, so a kept word either side of it belongs to a
    different stroke.

    Every drop breaks the id, not only the ones one filter makes.
    Furniture goes in `_body_words`, off-article text goes with it, and a
    token no form can count goes later still, and all three leave ink on
    the page. Breaking on the last of the three left the other two: a
    one-glyph button label between two kept words came back whole and
    opaque in the middle of a restored run, which is the share row this
    reader carries a selector list to remove.
    """
    out, bump = [], 0
    for b, ln in zip(boxes, lines, strict=True):
        if not survives(b):
            bump += 1
            continue
        out.append((b, f"{ln}.{bump}"))
    return out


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

    Measured over four cached pages, the pairs the element rule split ran 0
    to 5 pixels apart and the pairs it joined 3 to 14. Both populations are
    ordinary word spaces against a median word height of 16 to 18, and the
    split fell on a tag boundary rather than on anything the page shows. So
    the question is asked of the ink: do these two boxes share a row, and is
    what lies between them a space or a column.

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
            # Boxes overlap often enough to matter, so a negative gap is
            # still a space. Half the word height is the allowance, which is
            # 8 or 9 pixels at the median measured here, and a gap past it
            # means the next word starts back before this one began, which
            # is a wrap or a column rather than a space.
            if not (row and -tall / 2 <= gap <= tall * gap_ratio):
                n += 1
        ids.append(f"r{n}")
        prev = (x, y, w, h)
    return ids


def read(url: str, png, *, width: int = 1100, height: int = 1400,
         timeout: int = 45000, settle: int = 2500, section: str = "",
         body_only: bool = True, log=None,
         html: str | None = None, verdict: Verdict | None = None) -> Read | None:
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
            if html is None:
                page.goto(url, wait_until="domcontentloaded", timeout=timeout)
            else:
                # Markup fetched elsewhere, laid out here. An erasure needs a
                # box per word and HTML carries none, so the text still has to
                # go through a browser to be measured and screenshotted. A
                # base href keeps the page's own stylesheets reachable, which
                # is what makes the capture look like the page rather than
                # like unstyled text.
                page.set_content(_based(html, url), wait_until="domcontentloaded",
                                 timeout=timeout)
            page.wait_for_timeout(settle)
            body = _article_text(page.content())
            if body:
                page.evaluate(SET_ARTICLE_TEXT, body)
            raw = page.evaluate(EXTRACT)
            title = page.title()
            seen = len(raw)
            # Kept whole, not counted, because the render needs the boxes
            # the filters below are about to drop.
            seen_boxes = list(raw)
            rescued = False
            if body_only:
                raw, why, rescued = _body_words(raw, bool(body))
                raw = [dict(w, chrome=False) for w in raw]
                if why and log:
                    log(why)
            # `_body_words` owns the rescue. `_choose` used to carry one
            # too and it could not fire: the line above sets every `chrome`
            # to False, so the pool `_choose` filters is never empty, and a
            # read that skips `_body_words` is a `body_only=False` read,
            # which that branch excluded by its own guard. The OR over the
            # two read as a safety net and was one flag plus a constant.
            kept = _choose(raw, body_only, section)
            # Asked separately from `not kept`, because the two mean
            # opposite things to a caller holding a second reader: an
            # unreadable page is what OCR is for, and a refused one is what
            # it must not undo.
            # No guard on `kept` being empty: `is_challenge` joins to the
            # empty string and matches nothing, so a page with no words
            # comes back unrefused, which is what the fallbacks need.
            refused = is_challenge([w["t"] for w in kept], consent=rescued)
            if verdict is not None:
                verdict.refused = refused
            if refused or not kept:
                if log:
                    log("this reads as the wrong page, so it is refused"
                        if kept else "the page gave no usable words")
                browser.close()
                return None
            # Logged after the refusal, not before it. Announcing words as
            # kept and then discarding them two lines later described a read
            # that did not happen.
            if rescued and log:
                log(f"every one of {len(raw)} words matched the furniture "
                    f"filter, so the {len(kept)} kept here are unverified; "
                    f"this may be a consent wall rather than the page")
            if log and len(kept) < seen:
                # What the filters took, which nothing reported once the
                # section draw went: `_choose` returns the whole pool now,
                # so the old `len(kept) < len(raw)` could never be true.
                head = " ".join(w["t"] for w in kept[:7])
                log(f"kept {len(kept)} words of {seen}, "
                    f"starting \"{head}\"")
            clip = _clip(kept, width)
            inside = _within(kept, clip)
            if len(inside) < len(kept) and log:
                log(f"{len(kept) - len(inside)} of {len(kept)} words fall "
                    f"outside the {clip['width']}x{clip['height']} capture")
            kept = inside
            if not kept:
                if log:
                    log("every word fell outside the capture")
                browser.close()
                return None
            page.screenshot(path=str(png), full_page=True, clip=clip)
        except Exception as err:  # noqa: BLE001 - a browser fails unpredictably
            # Named, because this swallows the whole session. Everything
            # from a navigation during the settle to a regex EXTRACT could
            # not compile arrives here and left the caller unable to tell
            # any of it from a page with no words on it.
            if log:
                log(f"the browser read failed: {type(err).__name__}: {err}")
            browser.close()
            return None
        browser.close()

    words, sections = [], []
    # Grouped on every box, then filtered. `normalize_ok` is the same gate
    # the OCR path applies, and only that path had it, so punctuation and
    # bare numerals reached the pool through the browser and nowhere else.
    # Running it first put a hole where each dropped token had been, and
    # `_page_lines` measures the gap to the previous surviving box, so the
    # token's own width was charged to its neighbours and read as a column
    # break. One row of 28 words became three lines because a four-digit
    # year left 40px and a hyphenated numeral 82px. Grouping first takes one
    # Wikipedia read from 19 line ids to 11 and its tanka space from 828 to
    # 2,467.
    # Every box the capture holds, in page order. The words are the subset
    # the pool accepted and the rest are the obstacles. Grouped over all of
    # them so a hole does not read as a column, and broken at each one so a
    # run never spans ink the page still shows.
    inside = _within(seen_boxes, clip)
    final = {(b["x"], b["y"], b["w"], b["h"]) for b in kept
             if normalize_ok(b["t"])}
    lines = _page_lines([(b["x"], b["y"], b["w"], b["h"]) for b in inside])

    def survives(b):
        return (b["x"], b["y"], b["w"], b["h"]) in final

    for b, line in _ink_runs(inside, lines, survives):
        words.append(Word(
            text=b["t"],
            # Boxes are reported against the page, the capture starts at
            # the clip, so positions move with it.
            left=b["x"] - clip["x"], top=b["y"] - clip["y"],
            width=b["w"], height=b["h"],
            line=line,
        ))
        sections.append(b.get("sec", 0))

    # What the page shows and no word stands for. `line` carries a prefix
    # no page line produces, so nothing can join one to a kept word that
    # happens to sit beside it in the index.
    obstacles = tuple(
        Word(text=b["t"], left=b["x"] - clip["x"], top=b["y"] - clip["y"],
             width=b["w"], height=b["h"], line=f"!{n}")
        for n, b in enumerate(inside) if not survives(b))

    if not words:
        # The last silent exit in this function. `normalize_ok` wants an
        # ASCII letter, so a Cyrillic, Greek or CJK page loses every word
        # here, and a page that is mostly numerals goes the same way. The
        # caller cannot tell that from a browser failure, so it pays for a
        # refetch and a full OCR pass that will fail for the same reason.
        if log:
            log(f"none of the {len(kept)} words read can be counted for a "
                f"form, so there is no pool")
        return None
    return Read(words, str(png), title, sections, obstacles)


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
    truncates in one documented place. At that cap a weighted tanka table
    took tens of seconds and under 100MB to build on the machine this was
    measured on, against `ladder.climb`'s own per-rung budget, so the cost
    is bounded by a rung timing out rather than by anything here. Cells per
    word vary about threefold across the forms, so that is a tanka figure.
    Ask for a part by name with `section` and that part is used.

    No rescue flag. This carried one for the case where the selectors took
    every word, and `read` could not reach it: by the time `_choose` runs,
    `read` has set every `chrome` to False, so the pool is never empty.
    `_body_words` detects that case and reports it.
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


def _clip(kept, width: int) -> dict:
    top = max(0, min(w["y"] for w in kept) - 60)
    bottom = max(w["y"] + w["h"] for w in kept) + 60
    return {"x": 0, "y": top, "width": width,
            "height": min(bottom - top, MAX_CAPTURE)}


def _within(kept, clip) -> list:
    """The words the capture actually holds.

    A word outside the clip still has a box, and the box still points at
    somewhere on the page, so it would be kept, erased around and rendered
    against pixels the image does not contain.

    Both axes. The clip caps height, so it cuts the bottom of a very long
    page, and it fixes x at 0 and width at the viewport, so it also cuts
    whatever a horizontally overflowing page puts past the right edge. Only
    the vertical half was asked once, which left a word on a wide `pre` with
    a box pointing outside the capture and `render.column` has no x clamp to
    catch it.
    """
    floor_ = clip["y"] + clip["height"]
    right = clip["x"] + clip["width"]
    return [w for w in kept
            if w["y"] >= clip["y"] and w["y"] + w["h"] <= floor_
            and w["x"] >= clip["x"] and w["x"] + w["w"] <= right]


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


def _based(html: str, url: str) -> str:
    """Give the markup a base href so its relative URLs still resolve."""
    import html as _html
    import re as _re
    import urllib.parse as _url

    # Escaped, because the url reaches here from an issue title anyone can
    # write (`agent.URL_IN_TITLE`, whose `\S+` admits a quote). Unescaped it
    # closes the attribute and the rest becomes live markup in a browser
    # launched `--no-sandbox`.
    try:
        parts = _url.urlsplit(url)
    except ValueError:      # "Invalid IPv6 URL" on a bracket the title admits
        return html
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return html
    tag = f'<base href="{_html.escape(url, quote=True)}">'

    # Comments are blanked rather than removed, so offsets into this copy are
    # still offsets into the real markup. Searching the stripped copy for the
    # base and the raw one for the head put the tag inside a comment, which
    # left the page with no base at all.
    # The second alternative of each pair catches a container with no closing
    # tag, which a browser treats as running to the end of the document.
    # Without it nothing was blanked, `<head>` was found inside the comment,
    # and the base tag went somewhere nothing would ever read it.
    #
    # Script, style and template content is blanked for the same reason a
    # comment is: a `<base ` written inside a `document.write` string, or
    # parked in a template, is not a base tag, and reading it as one skipped
    # injection and left the capture rendering unstyled against about:blank.
    # Steel returns third-party markup, so none of this is under our control.
    hidden = [r"<!--.*?-->", r"<!--.*"]
    for tag_name in ("script", "style", "template"):
        hidden += [rf"<{tag_name}\b[^>]*>.*?</{tag_name}\s*>",
                   rf"<{tag_name}\b[^>]*>.*"]
    bare = _re.sub("|".join(hidden), lambda m: " " * len(m.group()), html,
                   flags=_re.DOTALL | _re.IGNORECASE)
    if _re.search(r"<base\s", bare, _re.IGNORECASE):
        return html
    head = _re.search(r"<head[^>]*>", bare, _re.IGNORECASE)
    if head:
        return html[:head.end()] + tag + html[head.end():]
    # After any doctype. Ahead of it the doctype is no longer first, Chromium
    # parses in quirks mode, and every box this module measures comes from a
    # layout the page never had.
    # A BOM, a leading comment or an XML declaration all count as content, so
    # anchoring on whitespace alone still left the tag ahead of the doctype.
    # Saved pages routinely carry a BOM, and anything served as XHTML carries
    # the declaration. Measured in Chromium: `<?xml version="1.0"?>` with the
    # base tag inserted ahead of the doctype reports document.compatMode
    # "BackCompat".
    doctype = _re.match(
        r"(?:\ufeff|\s|<!--.*?-->|<\?.*?\?>)*<!DOCTYPE[^>]*>", bare,
        _re.IGNORECASE | _re.DOTALL)
    if doctype:
        return html[:doctype.end()] + tag + html[doctype.end():]
    return tag + html


STEEL_TIMEOUT = 180


def via_steel(url: str, log=None) -> str | None:
    """Markup for a page the browser here could not read, fetched by Steel.

    Steel is a Sprites connector, so the gateway authenticates by Fly request
    signature and no key is read or stored. It fetches from its own machines,
    which is the point: one album page that answers this Sprite's browser with
    nothing at all gave Steel 1,160 words.

    It does not defeat a bot challenge. Measured on a Cloudflare interstitial,
    with and without Steel's residential proxy, the reply was the same 5,988
    character "Just a moment" page. A site refusing automated access is still
    refusing it, and `is_challenge` still rejects what comes back.
    """
    import json as _json
    import urllib.error
    import urllib.request

    from . import rank

    conn = rank.discover("steel")
    if not conn:
        if log:
            log("no steel connector is attached, so the page is left unread")
        return None
    body = _json.dumps({"url": url, "format": ["html"]}).encode()
    req = urllib.request.Request(
        f"{rank.GATEWAY}/steel/{conn}/v1/scrape", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=STEEL_TIMEOUT) as r:
            payload = _json.load(r)
    except urllib.error.HTTPError as err:
        if log:
            log(f"steel answered {err.code}: {rank._why(err)}")
        return None
    except (urllib.error.URLError, OSError, ValueError) as err:
        if log:
            log(f"steel could not be reached: {err}")
        return None
    # Every shape here has been seen or is a plain reading of the API: the
    # html under `content`, or `content` as the html itself. Walking it
    # blindly raised AttributeError on a list or a string, out of a function
    # whose whole job is to fail softly, and `read_page` does not wrap it.
    if not isinstance(payload, dict):
        if log:
            log(f"steel returned {type(payload).__name__}, not an object")
        return None
    if isinstance(payload.get("error"), str) and payload["error"]:
        if log:
            log(f"steel answered 200 but reported: {payload['error']}")
        return None
    content = payload.get("content")
    markup = content.get("html") if isinstance(content, dict) else content
    if not isinstance(markup, str) or not markup:
        if log:
            log(f"steel answered 200 with no html, keys were {sorted(payload)}")
        return None
    return markup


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

    Returns `(words, screenshot path, obstacles)`, or None when neither
    reader found enough. The obstacles are the boxes the page shows and no
    word stands for, which only the render needs: `_halo` pads a run until
    it nearly reaches whatever could be uncovered, and it cannot clamp
    against ink that left the word list. OCR returns none, since the words
    it drops are rows it never positioned. Both callers went through here rather than keeping a copy, because
    the copy that lived in the CLI stayed on OCR through every improvement the
    DOM path gained and quietly read a different page from the agent.

    The read makes no random choice, so it needs no generator: it returns
    the whole article every time. It drew one heading-delimited section at
    random until the measurement showed what that cost.
    """
    from pathlib import Path

    from . import source

    words = shot = None
    blocks = ()
    # The section is chosen inside the read, not after it. The capture is
    # clipped to whatever was chosen, so asking afterwards would clip to the
    # wrong part of the page and then look for the section in it.
    judged = Verdict()
    got = read(url, png, width=width, section=section, log=log, verdict=judged)
    if got is not None:
        shot, words, blocks = Path(got.png), got.words, got.obstacles
        if section and len(words) < least and log:
            log(f"section {section!r} gave {len(words)} words")

    # The fallbacks exist for the page the DOM could not read. A page it read
    # and refused is finished here, before either of them runs, because both
    # would be a way around the refusal: Steel hands the url to a third party
    # after the site has declined automated access, and does not defeat a
    # challenge anyway (measured, its residential proxy returned the same
    # interstitial), while OCR re-reads the very pixels that were refused.
    #
    # Asked once, here, rather than at each stage. Checked per stage, the OCR
    # copy sat after the work it was meant to avoid, so a refused page still
    # paid for two Chromium launches and a tesseract run before being
    # dropped, and sent two more requests to a site that had just refused one.
    if judged.refused:
        if log:
            log("the DOM refused the page as the wrong page, so the readers "
                "after it are not asked")
        return None

    if words is None or len(words) < least:
        # Steel before OCR, because it returns the page's own words and OCR
        # guesses at them. It fetches from elsewhere, which is what helps: a
        # page that answers this browser with nothing can still answer Steel.
        # The markup goes back through the browser above, since an erasure
        # needs a box per word and HTML carries none.
        if log:
            log(f"the DOM gave {0 if words is None else len(words)} words")
        markup = via_steel(url, log=log)
        if markup:
            # A sibling path, because `read` writes its capture over whatever
            # `png` holds. Overwriting before the words are accepted leaves
            # the first read's words beside the second read's image, which is
            # the mismatch the note at the end of this function forbids.
            spare = Path(png).with_suffix(".steel.png")
            # Steel's read gets its own verdict. Discarding it collapsed "the
            # markup would not parse" into "the markup is a challenge page",
            # and the second of those is a refusal: measured, a "Just a
            # moment" interstitial from Steel was followed by a screenshot
            # and a tesseract run of the same page.
            by_steel = Verdict()
            again = read(url, png=spare, width=width, section=section,
                         log=log, html=markup, verdict=by_steel)
            if again is None:
                # The branch is chosen on the read, and only the message is
                # chosen on the log. Testing `log` here as well sent a
                # caller that passes none into the `elif` below, where
                # `again.words` dereferenced None.
                if log:
                    # Worth telling apart, because they say different things
                    # about the page: markup that will not parse is Steel's
                    # problem, and a challenge is the site declining Steel's
                    # machines in particular.
                    log("steel was given the wrong page too, so its read is "
                        "dropped" if by_steel.refused
                        else "steel's markup would not read")
            elif len(again.words) <= len(words or []):
                if log:
                    log(f"steel gave {len(again.words)} words against the "
                        f"DOM's {len(words or [])}, keeping the DOM read")
            elif got is not None and again.title and got.title \
                    and again.title != got.title:
                # Steel follows its own redirects, so more words can mean a
                # different document. The poem would still be published
                # against the url the caller asked for.
                #
                # Only reachable with a local title to compare against, so a
                # page that answers this browser with nothing at all is
                # still accepted on word count alone. Compared exactly, too,
                # which costs the other way: a shell that renders a thin read
                # under "Loading..." refuses a correct Steel read of the same
                # article. Both are the same wrong signal. A thin local read
                # is the only thing that reaches here, so the local title is
                # never one worth trusting, and the fix is the scrape's final
                # url instead: #47. OCR still follows either refusal, so a
                # mismatch costs Steel's read rather than the page.
                if log:
                    log(f"steel landed on {again.title!r}, not "
                        f"{got.title!r}, so its read is refused")
            else:
                shot, words, blocks = (Path(again.png), again.words,
                                       again.obstacles)

    if words is None or len(words) < least:
        if log:
            log(f"still {0 if words is None else len(words)} words, "
                f"reading the page again with OCR")
        try:
            shot = source.screenshot(url, png, width=width, height=height)
            html = source.page_html(url)
            pairs = source.article_bigrams(html) if html else None
            ocr = source.from_image(shot, pairs=pairs)
            if len(ocr) < least and pairs is not None:
                ocr = source.from_image(shot)
            # `consent` is always on here, because it means "these words
            # were not furniture-filtered" and OCR has no filter to apply:
            # it reads the screenshot, overlay and all. Keyed to the DOM's
            # own verdict instead, a correctly filtered thin read let OCR
            # publish 400 words of the wall the DOM had just excluded.
            if is_challenge([w.text for w in ocr], consent=True):
                return None
            if words is None or len(ocr) > len(words):
                words, blocks = ocr, ()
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
    return words, shot, blocks
