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

A page whose text is an image has no DOM to ask and is out of scope. Reading
it needs pixels, and the sieve that keeps furniture out of a pixel read wants
article text the page does not have.
"""

from __future__ import annotations

from dataclasses import dataclass

FURNITURE = (
    "nav", "header", "footer", "aside", "form",
    "[role=navigation]", "[role=banner]", "[role=contentinfo]",
    "[role=search]", "[role=dialog]", "[role=alertdialog]",
    "[aria-modal=true]", "dialog",
    "[id*=cookie i]", "[class*=cookie i]",
    "[id*=consent i]", "[class*=consent i]",
    "[id*=gdpr i]", "[class*=gdpr i]",
    "[class*=newsletter i]", "[class*=subscribe i]",
    "[class*=paywall i]", "[class*=modal i]", "[class*=popup i]",
    "[class*=banner i]", "[class*=notice i]",
)
"""Everything the furniture filter drops from the word pool.

Lifted out of `EXTRACT` because `HIDE` has to take the same list. A page's
cookie bar was being dropped from the words and kept in the screenshot, so
it read through the finished erasure at full weight: nothing had a box
there, so nothing drew a stroke over it. The filter and the capture have to
be told the same thing, and two copies of a list are two lists.
"""

_CHROME_JS = repr(",".join(FURNITURE))


# Walks text nodes, measures each word, and marks the ones inside page
# furniture. Runs in the page, so it sees the laid-out result rather than the
# markup: text hidden by CSS is skipped because its box has no size.
EXTRACT = r"""() => {
  const SKIP = new Set(['SCRIPT','STYLE','NOSCRIPT','SVG','HEAD','TEXTAREA']);
  // Consent dialogs, newsletter overlays and cookie bars are ordinary divs,
  // so the landmark elements alone do not catch them. They read as body text
  // and then turn up in the poem: one page erased down to its own cookie
  // banner, which is the page's lawyers rather than the page.
  const CHROME = __CHROME__;
  // A control is not prose, and the article marker cannot refuse one: a
  // button sits inside the article container, so it is inside the marked
  // box. Its label reads like a word and behaves like a word, and a BBC
  // share row put "Save" into the pool from inside a <button
  // aria-label="Save"> on a page whose article uses the same word. No page
  // writes its article inside a button.
  const CONTROL = 'button,select,option,label,summary,[role=button],[role=tab]';
  // Hosts a "follow us" trailer links to. The trailer is an ordinary <p>
  // inside the article, so it matches no furniture selector and the article
  // marker keeps it. Two or more distinct platforms in one row is a share
  // row rather than a sentence that happens to name a website.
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
    // block. Climb while that holds, because a row built as <ul><li><a>
    // puts one platform in each <li> and matched nothing when the innermost
    // block had the last word. A row of one <div> per icon escaped the same
    // way. The climb stops at the first block showing prose, which is what
    // keeps it inside the row.
    while (block.parentElement) {
      const up = block.parentElement.closest(BLOCK);
      if (!up || showsProse(up)) break;
      block = up;
    }
    return hosts(block, false).size >= 2;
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
    const marked = document.querySelector('[data-redactor-article]');
    const outside = marked && !parent.closest('[data-redactor-article]');
    const furniture = outside || !!parent.closest(CHROME)
                      || !!parent.closest(CONTROL) || socialRow(parent);
    // Marked here and hidden by `HIDE`, because this is where the whole
    // rule lives. A second selector list over there agreed about CHROME
    // and knew nothing about CONTROL or `socialRow`, so a share row and a
    // button label kept their pixels and lost their strokes.
    if (furniture) {
      // The container that matched, not the text's own parent. Marking the
      // <p> inside a cookie bar hides its words and leaves the bar's grey
      // background standing: measured, a hidden P.blurb under a visible
      // DIV.cookie-bar still painted a full-width band across the capture.
      const box = parent.closest(CHROME) || parent.closest(CONTROL) || parent;
      box.setAttribute('data-redactor-furniture', '');
    }
    // One rect per line the node wraps onto, which is the line box the
    // layout engine used. A word's own box is its glyphs. The line box is
    // what decides where the next line starts, and telling two lines apart
    // at tight leading needs the second.
    const nodeRange = document.createRange();
    nodeRange.selectNodeContents(node);
    const frags = [...nodeRange.getClientRects()];
    const re = /\S+/g;
    let match;
    while ((match = re.exec(node.nodeValue))) {
      const range = document.createRange();
      range.setStart(node, match.index);
      range.setEnd(node, match.index + match[0].length);
      const box = range.getBoundingClientRect();
      if (box.width < 1 || box.height < 1) continue;
      // The fragment holding this word's middle. A hyphenated or
      // break-word word has two rects and `getBoundingClientRect` unions
      // them into a box spanning both lines, so the midpoint can miss;
      // the word's own box is the fallback.
      const mid = box.y + box.height / 2;
      const frag = frags.find((f) => f.top <= mid && mid <= f.bottom);
      out.push({
        t: match[0],
        x: Math.round(box.x + scrollX), y: Math.round(box.y + scrollY),
        w: Math.round(box.width), h: Math.round(box.height),
        ly: Math.round((frag ? frag.top : box.y) + scrollY),
        lh: Math.round(frag ? frag.height : box.height),
        chrome: furniture, tag: parent.tagName, sec: section,
      });
    }
  }
  return out;
}""".replace("__CHROME__", _CHROME_JS)

# Run after `EXTRACT` and before the screenshot, so every box is already
# measured against the page as it was laid out.
HIDE = r"""() => {
  // A stylesheet, not an inline style on each element, for two reasons a
  // probe found. `visibility` inherits, but inheritance only supplies a
  // value where the child declares none: a descendant carrying
  // `visibility: visible` in the page's own CSS paints straight through a
  // hidden ancestor, and `!important` on the ancestor cannot reach it,
  // because the two are not competing on one element. The descendant
  // selector here is what reaches it.
  //
  // And a `transition` declaration outranks `!important`, so furniture
  // with `transition: all .4s` stays painted for the whole screenshot
  // while this reports it hidden. Transitions go off first.
  const sheet = document.createElement('style');
  sheet.textContent =
    '*{transition:none !important;animation:none !important}' +
    '[data-redactor-furniture],[data-redactor-furniture] *' +
    '{visibility:hidden !important}';
  document.head.appendChild(sheet);

  const marked = document.querySelector('[data-redactor-article]');
  if (marked) {
    // An ancestor of the article is furniture by `outside`, and hiding one
    // takes the article down with it. Its own loose text survives, which
    // is a gap, not a reason to blank the poem.
    for (const el of document.querySelectorAll('[data-redactor-furniture]')) {
      if (el.contains(marked)) el.removeAttribute('data-redactor-furniture');
    }
    // Furniture `EXTRACT` never visited, because it holds no text: rules,
    // images, spacers, embeds.
    for (const el of document.body.querySelectorAll('*')) {
      if (el !== marked && !marked.contains(el) && !el.contains(marked)) {
        el.setAttribute('data-redactor-furniture', '');
      }
    }
  }
  return document.querySelectorAll('[data-redactor-furniture]').length;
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


@dataclass
class Verdict:
    """Why a read ended as it did, for a caller that is about to try again.

    A page the browser refused and a page it could not read both come back
    as None, and the difference decides whether the reader after it may
    publish. Steel exists for the page this browser could not read. It must
    not become a way around the page this browser refused, which is the
    same site asked again from different machines.
    """

    refused: bool = False
    # A paywall or a sign-in page stood where the article should be. The
    # read is unusable either way, but unlike a refusal this says nothing
    # about what another reader will be handed, so the fallbacks still run.
    walled: bool = False
    # Whether a requested section was found by name. A read that drew some
    # other section answered a different question, and a second reader's
    # answer to a different question must not win on word count.
    named: bool = False
    # Every reader answered, and the most any of them found was under the
    # bar. Distinct from the three above because the page is readable and
    # simply short, which is the one cause with no remedy to suggest.
    thin: bool = False


MAX_CAPTURE = 30000   # ImageMagick refuses an image taller than 32,000px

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
# words reaching this were not furniture-filtered, which is the rescue
# branch in `_choose`: when the filter takes every word it is more often
# the filter over-reaching than a page with no body, so the words are kept
# and the caller is told they are unverified.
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


# A paywall or a sign-in page is the same shape a third time: the site
# answers, with words on it, and the words are not the page. The reason
# differs from CHALLENGE, which is about automation, so they are listed
# apart and can be reasoned about apart.
#
# Judged on the opening words, like CHALLENGE, and for the same reason. An
# interstitial puts its own text first. A truncated article puts its own
# first and the appeal underneath, and the part above the fold is the page,
# so erasing it is the right answer.
#
# Each carries the reading verb, because the shorter forms are prose a real
# page writes. "subscribe to read" is what a page about newsletters says in
# earnest, and "sign in to continue" is what a tutorial tells its reader to
# do, which is squarely the kind of page this erases. Both were measured
# against ordinary sentences before being cut back to these.
#
# A gate that says only "Sign in to continue" and nothing else escapes this,
# and does not need it: with no article text behind it the page falls under
# `least` and is dropped for thinness, which is recoverable in the way a
# refusal is not.
WALL = (
    "sign in to continue reading",
    "sign in to keep reading",
    "log in to continue reading",
    "subscribe to continue reading",
    "this article is for subscribers",
    "you have reached your article limit",
    "create a free account to continue reading",
)


def is_wall(words) -> bool:
    """Is this a paywall or a sign-in page standing in for the article?

    Kept apart from `is_challenge` because of what the answer costs. A bot
    challenge is a site declining automated access, so no later reader is
    going to do better, and the measurement behind that is in `via_steel`:
    the same interstitial came back through a residential proxy. A paywall
    declines unpaid access, which is a different thing. Steel fetches from
    its own machines with its own cookies and may well be handed the
    article, so a wall here has to leave the fallbacks their turn.

    Folded into `is_challenge` this cost pages outright. A twelve-word gate
    shell was refused as the wrong page, and Steel, which had the article,
    was never asked. The window is `is_challenge`'s, for the reason given
    there.
    """
    head = " ".join(str(getattr(w, "text", w)).lower() for w in words[:80])
    return any(phrase in head for phrase in WALL)


def is_consent(words) -> bool:
    """Is a consent dialog standing in front of the article?

    Judged on the whole list, where CHALLENGE and WALL take the opening
    eighty words. A consent dialog sits under the site's own masthead, so
    there is no opening to window on. Measured, with the window applied:
    eighty words of filler ahead of one hid every phrase in it.

    Its own function because its scope differs from CHALLENGE's. A
    challenge is asked of the document, since an interstitial replaces the
    page. This is asked of the drawn section, since it guards what gets
    published and the drawn section is what gets published.
    """
    whole = " ".join(str(getattr(w, "text", w)).lower() for w in words)
    return any(phrase in whole for phrase in CONSENT)


def is_challenge(words, consent: bool = False) -> bool:
    """Is this the wrong page? `consent` widens it to consent-wall wording.

    The lists get different windows. An interstitial puts its phrase first,
    so CHALLENGE and WALL are judged on the opening words, and they have to
    be: both hold ordinary English, and a body that says "just a moment" in
    earnest should not lose its page. A consent wall sits under the site's
    own masthead, so there is no such window to use. Measured on CONSENT,
    with the window applied to it: eighty words of filler ahead of a wall
    hid every phrase in it.

    Paywall wording is `is_wall`, not this, because what the two findings
    cost a page is not the same.
    """
    lower = [str(getattr(w, "text", w)).lower() for w in words]
    head = " ".join(lower[:80])
    if any(phrase in head for phrase in CHALLENGE):
        return True
    return consent and is_consent(words)


def read(url: str, png, *, width: int = 1100, height: int = 1400,
         timeout: int = 45000, settle: int = 2500, section: str = "",
         body_only: bool = True, log=None, rng=None,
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
        # Worth distinguishing from a page that would not read. Without
        # this the whole reader vanishes and the caller is left with Steel
        # or with nothing, and nothing says why.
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
            try:
                page.add_script_tag(url=READABILITY_CDN)
                page.evaluate(MARK_ARTICLE)
            except Exception:  # noqa: BLE001 - any CDN failure reads on
                pass             # a page that blocks the CDN still gets read
            raw = page.evaluate(EXTRACT)
            title = page.title()
            kept, rescued, named = _choose(raw, body_only, section, rng)
            # The same gate the OCR path applies, which this one never did.
            # `prosody` counts syllables from letters, so a token carrying a
            # digit is worth none: "2026" counted zero and "52-year-old"
            # counted two, and one published tanka's second line read
            # "grandmother's 52-year-old Christmas" at a counted seven
            # against a spoken ten. A token worth zero can also be inserted
            # anywhere in a line at no cost, so the draw has an active
            # reason to prefer one.
            #
            # Applied after `_choose` rather than inside `EXTRACT`, so the
            # wall and challenge checks below still see the page as it
            # reads. A numeral is not furniture, and dropping it earlier
            # would spend the eighty-word window `is_wall` gets.
            countable = [w for w in kept if normalize_ok(w["t"])]
            if log and len(countable) < len(kept):
                log(f"{len(kept) - len(countable)} of {len(kept)} words "
                    f"carry a digit and cannot be counted, so they are "
                    f"dropped")
            if verdict is not None:
                verdict.named = named
            # Both verdicts are about the page, so both are asked of the
            # whole document with its furniture dropped. That list is what
            # `_choose` builds as `pool`.
            #
            # Not of the draw. An interstitial or an appeal stands in front
            # of a document, and a draw landing elsewhere says nothing
            # about it. Measured on a three-section block page whose
            # challenge wording is one short section: the draw found it on
            # 0 of 40 seeds, because `_a_section` has a 150-word floor and
            # that section holds eight. The whole document finds it every
            # time. For the wall, a five-section piece of 1,804 words went
            # the other way and fired on 5 seeds in 40, condemning an
            # article that is not a wall.
            #
            # And not of `raw`, which is document order with `chrome` as a
            # flag rather than a filter, so it opens with the masthead and
            # the nav. The window is eighty words and furniture spends
            # them: measured, 76 words of nav ahead of "Subscribe to
            # continue reading" still finds the wall and 77 does not.
            #
            # The `or` is `_choose`'s rescue. When the filter takes every
            # word the filter over-reached, and the unfiltered page is
            # what there is to judge, which is what `consent` is for.
            #
            # Asked separately from `not kept`, because the two mean
            # opposite things to a caller holding a second reader: an
            # unreadable page is what Steel is for, and a refused one is
            # what it must not undo. No guard on an empty list either,
            # since both predicates join to the empty string and match
            # nothing, so a page with no words comes back unrefused.
            body = ([w["t"] for w in raw if not (body_only and w["chrome"])]
                    or [w["t"] for w in raw])
            # CHALLENGE and WALL read one list, which is the fix here: they
            # were drawn from different scopes and then compared, so a page
            # could be judged a wall on evidence the refusal never saw.
            #
            # CONSENT stays on the drawn section, because it guards what
            # gets published and the drawn section is what gets published.
            # Widened to the document it refuses an article for a cookie
            # bar in its own footer: measured on a three-section page whose
            # wrapper tripped the furniture filter, with one TCF bar in the
            # last section, the document-wide read dropped all 12 seeds
            # where the drawn section published 9 of them.
            refused = (is_challenge(body)
                       or (rescued and is_consent([w["t"] for w in kept])))
            walled = is_wall(body)
            if verdict is not None:
                verdict.refused = refused
                verdict.walled = walled
            if refused or walled or not countable:
                if log:
                    log("this reads as the wrong page, so it is refused"
                        if refused else
                        "this is a wall standing in for the article, so the "
                        "read is dropped" if walled else
                        # Separated from an empty read, because a page whose
                        # every token carries a digit is a page the reader
                        # found and the gate refused. A Cyrillic, Greek or
                        # CJK page empties the same way, and this exit used
                        # to return None with nothing in the log.
                        "every word the page gave carries a digit or no "
                        "letter at all, so none of them can be counted"
                        if kept else "the page gave no usable words")
                browser.close()
                return None
            if log and not section and len(kept) < len(raw):
                # Which part of a long page was drawn, so a reader can ask
                # for a different one by name instead of guessing why the
                # poem came from where it did.
                head = " ".join(w["t"] for w in kept[:7])
                log(f"read {len(kept)} words of {len(raw)}, starting \"{head}\"")
            # Not on a rescued page. The rescue keeps every word when the
            # filter matched all of them, so hiding what the filter matched
            # hides the words the poem is made of. Measured on a page whose
            # whole body sits in one <form>: 53 words kept, one element
            # hidden, and a capture of 1100x800 at minima 255, which is
            # blank paper with 53 strokes about to go on it.
            if body_only and not rescued:
                # The filter drops furniture from the words, and the capture
                # used to keep it. Nothing has a box over a cookie bar, so
                # nothing draws a stroke there and it reads through the
                # finished erasure at full weight. Measured on one Vice
                # article: 1430 words reported, none of them the banner,
                # and four of its phrases legible in the render.
                blanked = page.evaluate(HIDE)
                if log:
                    # Said even at zero. A page that still shows its banner
                    # reports a low count, and the silent branch made that
                    # look identical to not having run.
                    log(f"hid {blanked} elements the filter had already "
                        f"dropped, so they cannot read through the marks")
            elif rescued and log:
                log("every word matched the furniture filter, so nothing "
                    "is hidden: the capture has to keep what the poem is "
                    "made of")
            clip = _clip(countable, width)
            page.screenshot(path=str(png), full_page=True, clip=clip)
        except Exception as e:  # noqa: BLE001 - a browser fails unpredictably
            # Said rather than swallowed. This was the one exit in `read`
            # that returned None with nothing in the log, so a page that
            # failed at the screenshot was indistinguishable from one with
            # no words in it, and the two want different fallbacks.
            if log:
                log(f"the capture failed after the page was read: {e}")
            browser.close()
            return None
        browser.close()

    inside = _within(countable, clip)
    if not inside:
        if log:
            log(f"all {len(countable)} words sit outside the capture, "
                f"so there is nothing to erase against")
        return None
    if log and len(inside) < len(countable):
        log(f"{len(countable) - len(inside)} words of {len(countable)} fall "
            f"outside the capture and are dropped")

    # Logged after every filter, not before them. Announcing words as kept
    # and then discarding them described a read that did not happen, which
    # was true of the refusal below it once and of the digit gate and the
    # capture clamp after that. The count a caller is told is unverified has
    # to be the count it is holding.
    if rescued and log:
        log(f"every one of {len(raw)} words matched the furniture filter, "
            f"so the {len(inside)} kept here are unverified; this may be a "
            f"consent wall rather than the page")

    words, sections = [], []
    for w, line in zip(inside, _line_ids(inside), strict=True):
        words.append(Word(
            text=w["t"],
            # Boxes are reported against the page, the capture starts at the
            # clip, so positions move with it.
            left=w["x"] - clip["x"], top=w["y"] - clip["y"],
            width=w["w"], height=w["h"],
            line=line,
            line_top=w.get("ly", w["y"]) - clip["y"],
            line_height=w.get("lh", 0),
        ))
        sections.append(w.get("sec", 0))
    return Read(words, str(png), title, sections) if words else None


# Mozilla's Readability, the algorithm behind Firefox Reader Mode. Run in the
# page rather than over fetched HTML, because the boxes have to come from the
# same DOM the words do and an extractor working on a copy has no coordinates
# to hand back.
READABILITY_CDN = "https://cdn.jsdelivr.net/npm/@mozilla/readability@0.5.0/Readability.js"

# Readability parses a clone, so its result cannot be matched back by node.
# Matching it back by text does not work either: a forward walk over tokens
# loses alignment on the first common word and keeps a soup of "the" and "to".
#
# So take the ends instead. Find the live elements holding the article's first
# and last distinctive phrases, walk up to their common ancestor, and mark it.
# The extractor then keeps what is inside, which is a question about node
# identity rather than about text.
MARK_ARTICLE = r"""() => {
  if (typeof Readability === 'undefined') return false;
  let parsed;
  try {
    parsed = new Readability(document.cloneNode(true), {charThreshold: 200}).parse();
  } catch (e) { return false; }
  if (!parsed || !parsed.textContent) return false;

  const text = parsed.textContent.replace(/\s+/g, ' ').trim();
  if (text.length < 400) return false;
  const words = text.split(' ');
  const head = words.slice(0, 8).join(' ');
  const tail = words.slice(-8).join(' ');

  const find = (phrase) => {
    const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
    let node, best = null;
    const want = phrase.toLowerCase().slice(0, 60);
    while ((node = walk.nextNode())) {
      const t = node.nodeValue.replace(/\s+/g, ' ').trim().toLowerCase();
      if (t.length > 8 && want.startsWith(t.slice(0, 30))) { best = node; break; }
      if (t.includes(want.slice(0, 30))) { best = node; break; }
    }
    return best ? best.parentElement : null;
  };

  let a = find(head), b = find(tail);
  if (!a && !b) return false;
  let box = a || b;
  if (a && b) {
    box = a;
    while (box && !box.contains(b)) box = box.parentElement;
  }
  // Never let it climb to the whole document, which would mark everything.
  if (!box || box === document.body || box === document.documentElement) return false;
  box.setAttribute('data-redactor-article', '1');
  return true;
}"""


def _choose(raw, body_only: bool, section: str, rng=None):
    """The words to work with, and what the caller has to know about them.

    Returns `(words, rescued, named)`. `rescued` is True when every word
    matched the filter and was kept anyway, which the caller has to treat as
    unverified. `named` is True only when `section` was asked for and found
    by name, because a section drawn at random instead is a different
    answer to a different question.
    """
    pool = [w for w in raw if not (body_only and w["chrome"])]
    rescued = False
    if not pool and body_only and raw:
        # Everything matched the furniture filter. That is more often the
        # filter over-reaching than a page with no body: CHROME carries
        # substring matchers like `[class*=banner i]`, and a content wrapper
        # named for one of them swallows the whole page. One album page lost
        # all 261 of its words that way.
        #
        # It can also be a page that genuinely is nothing but furniture, and
        # nothing here can tell the two apart, because a consent wall and a
        # body inside a banner-classed div match the same selectors. So the
        # words are kept and the caller is told they are unverified, which
        # is what puts CONSENT in front of them. That is a real guard and
        # not a complete one: it is a list of six collocations.
        pool = list(raw)
        rescued = True
    if not pool:
        return [], rescued, False
    if section:
        by_name = _named_raw(pool, section)
        if by_name:
            return by_name, rescued, True
    return _a_section(pool, rng), rescued, False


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
#
# Kept here rather than imported, because the reader does not otherwise know
# the enumerator exists and this is the only figure it would borrow.
# `TestTheSectionCapMatchesTheEnumerator` fails if the two drift apart.
SECTION_CAP = 15000


def _a_section(pool, rng=None, floor: int = 150):
    """One section of a page too long to enumerate, drawn rather than
    maximised.

    Taking the longest looks like a measurement and is a choice. Chapter 1 of
    Title 17 holds 48 sections, 22 of them long enough to erase, and the
    maximum returns the same 17,754 words of royalty provisions every time;
    section 107, the one about fair use, is 184 words and never comes up.

    Nothing here can tell which is worth erasing, so this stops implying it
    can. A section is drawn with weight proportional to its length, because
    more words do buy a wider choice of poem, and the weight is capped where
    the enumerator stops reading so one enormous section cannot take every
    run. Ask for a section by name and none of this applies.

    This is the third place in this codebase where a cheap maximum stood in
    for a sample: `all()` returned the front of an enumeration, and a rhymed
    form took the first class that worked.

    Only above the cap, which is the part that took a second pass. Drawing on
    any page over 300 words threw away a choice nothing had to spend: the
    candidate space is roughly exponential in the words available, so one
    956-word Wikipedia page came back as 186 words and most of the poems it
    could make never existed. Under SECTION_CAP the enumerator reads the
    whole pool anyway, so there is nothing to sample and no maximum being
    implied. At or above it the words past the cap are rendered and then
    truncated, which is where drawing a section beats cutting at whatever
    word the truncation lands on.
    """
    import random

    if len(pool) < SECTION_CAP:
        return pool
    runs: dict[int, list] = {}
    for w in pool:
        runs.setdefault(w.get("sec", 0), []).append(w)
    eligible = [v for v in runs.values() if len(v) >= floor]
    if not eligible:
        return pool
    weights = [min(len(v), SECTION_CAP) for v in eligible]
    return (rng or random.Random()).choices(eligible, weights=weights)[0]


# How far two words on one line box may sit apart and still be one stroke,
# as a multiple of their own height, so the test scales with the type rather
# than assuming a size. Measured against a real layout engine: an ordinary
# word space runs 3 to 14 pixels at a median word height of 16 to 18, and the
# gap between two cells of a table row was 263.
LINE_GAP = 1.0


def _line_ids(boxes, gap_ratio: float = LINE_GAP) -> list[str]:
    """One id per stretch of ink a reader sees as a single line.

    Contiguity is this project's whole claim to inheriting the source's
    grammar, so what counts as one line decides which poems exist. Two
    questions have to be answered and only one of them has an authoritative
    answer in the DOM.

    Asking the DOM got it wrong in both directions. Measured against
    Chromium 159.0.8154.6 on the fixtures in
    `TestALineIsTheLayoutsLineBoxAndTheGap`: an anchor inside a paragraph
    takes its own tag, so `its` and `little` four pixels apart came back as
    two lines, and both cells of a table row are TD on one baseline, so
    `boats` and `asleep` 263 pixels apart came back as one.

    So both questions are asked of the ink. Do these two boxes share a row,
    and is what lies between them a space or a column. The second has no
    answer in the DOM at all, because a space and a column gap are the same
    fact to the layout and only the distance separates them, so the id breaks
    at a gap wider than the type is tall. A negative gap is still a space,
    since boxes overlap often enough to matter.

    The line box is not used, and I expected to use it. `getClientRects`
    gives the line the engine laid out, which is the authoritative answer to
    the first question, and on seven fixtures it never changed the grouping:
    a vertical overlap of the words' own boxes agrees with it on wrapped
    paragraphs, table rows, inline anchors, a 28px span in 16px type, a
    superscript, a 7px inline and a 48px drop cap. It is also per text node
    rather than per visual line, so that 28px span reports 16..48 against its
    neighbours' 27..45 and an equality test on it splits one line into three.
    `Word.line_height` still carries it, because `_bands` has its own use for
    it, and this grouping does not.
    """
    ids: list[str] = []
    n = 0
    prev = None
    for b in boxes:
        if prev is not None:
            ptop, ptall, px, pw = prev
            row = b["y"] < ptop + ptall and b["y"] + b["h"] > ptop
            reach = max(b["h"], ptall) or 1
            gap = b["x"] - (px + pw)
            if not (row and -reach / 2 <= gap <= reach * gap_ratio):
                n += 1
        ids.append(f"r{n}")
        prev = (b["y"], b["h"], b["x"], b["w"])
    return ids


def _clip(kept, width: int) -> dict:
    top = max(0, min(w["y"] for w in kept) - 60)
    bottom = max(w["y"] + w["h"] for w in kept) + 60
    return {"x": 0, "y": top, "width": width,
            "height": min(bottom - top, MAX_CAPTURE)}


def _within(kept, clip) -> list:
    """The words the capture actually holds.

    A word outside the clip still has a box, and the box still points at
    somewhere on the page, so it would be kept, erased around, and rendered
    against pixels the image does not contain.

    Both axes, because the clip cuts on both. `MAX_CAPTURE` caps the height
    at 30,000px, which is where ImageMagick refuses an image, so the bottom
    of a very long page falls outside. And the clip fixes x at 0 with the
    width at the viewport, so whatever a horizontally overflowing page puts
    past the right edge falls outside too. A wide `pre` is the ordinary way
    to get one.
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
              section: str = "", least: int = 120, log=None,
              verdict: Verdict | None = None):
    """Words for a page, from the DOM where it answers and Steel where it does not.

    The DOM is asked first and Steel is the fallback. A page that answers
    this browser with nothing can still answer Steel, which fetches from its
    own machines, and the markup it returns goes back through this browser
    for the boxes an erasure needs.

    `least` is how many words make a page worth erasing, and it does two jobs:
    a DOM read thinner than this is treated as a failure worth falling back
    from, and a page still thinner than it after both readers is refused. A
    caller erasing one page on request can set it low; one publishing
    unattended should not.

    Returns `(words, screenshot path)`, or None when neither reader found
    enough. Both callers went through here rather than keeping a copy,
    because the copy that lived in the CLI drifted behind every improvement
    the shared path gained and quietly read a different page from the agent.

    `verdict` collects why nothing came back, which the readers knew and
    nobody downstream could ask. A wall, a challenge and a short page all
    returned a bare None, so an asker whose request died on a paywall was
    told their page was thin, and the one useful thing to say to them, that
    an archive mirror may hold the article, could not be said.

    Cleared on success, because a read that answered has no cause to carry.
    Steel can answer a page the DOM found walled, and the asker has their
    poem either way.
    """
    from pathlib import Path

    words = shot = None
    # The section is chosen inside the read, not after it. The capture is
    # clipped to whatever was chosen, so asking afterwards would clip to the
    # wrong part of the page and then look for the section in it.
    judged = verdict if verdict is not None else Verdict()
    got = read(url, png, width=width, section=section, log=log, verdict=judged)
    if got is not None:
        shot, words = Path(got.png), got.words
        if section and len(words) < least and log:
            log(f"section {section!r} gave {len(words)} words")

    # The fallbacks exist for the page the DOM could not read. A page it read
    # and refused is finished here, before either of them runs, because both
    # would be a way around the refusal: Steel hands the url to a third party
    # after the site has declined automated access, and does not defeat a
    # challenge anyway: measured, its residential proxy returned the same
    # interstitial.
    #
    # Asked once, here, rather than at each stage. Checked per stage, the
    # copy sat after the work it was meant to avoid, so a refused page still
    # paid for a second Chromium launch before being dropped, and sent
    # another request to a site that had just refused one.
    if judged.refused:
        if log:
            log("the DOM refused the page as the wrong page, so the readers "
                "after it are not asked")
        return None

    # A section asked for by name and not found sends `_choose` to draw some
    # other section, which answers a question nobody asked. Steel's read is
    # already held to this a few lines down. The DOM's was not, and its
    # substitution is the one that happens first and wins on word count, so
    # it went out with no log line at all. Set aside rather than refused,
    # because Steel may have the section this browser could not find.
    if section and words is not None and not judged.named:
        if log:
            log(f"the DOM drew a section rather than finding {section!r}, "
                f"so its read is set aside")
        words = None

    if words is None or len(words) < least:
        # Steel fetches from elsewhere, which is what helps: a page that
        # answers this browser with nothing can still answer Steel. The
        # markup goes back through the browser above, since an erasure needs
        # a box per word and HTML carries none.
        #
        # Nothing here compares what came back against what this browser
        # saw. Steel is asked for the url the caller gave and `publish`
        # records that url, so a geo-variant or a localised edition is an
        # honest answer for it: a reader following the source link gets
        # whatever it serves them too. A title comparison stood here and was
        # wrong both ways, refusing a correct 900-word read because a shell
        # had rendered "Loading...", and never firing at all on the page
        # Steel exists for, which has no local title to compare. What
        # matters is whether the words are the page rather than an
        # interstitial, and that is CHALLENGE, CONSENT and WALL below.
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
            # and the second of those is a refusal, which has to cost
            # Steel's read rather than pass as a thin one.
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
                    # problem, a challenge is the site declining Steel's
                    # machines in particular, and a wall is the site
                    # charging for the article. Three causes reach here and
                    # they each send a reader somewhere different, so
                    # folding the wall into the unparseable branch told an
                    # operator Steel was broken when the site wants money.
                    if by_steel.refused:
                        log("steel was given the wrong page too, so its "
                            "read is dropped")
                    elif by_steel.walled:
                        log("steel met the wall too, so its read is dropped")
                    else:
                        log("steel's markup would not read")
                # Folded in whether or not anyone is logging, because the
                # cause has to reach the asker and the log is diagnostics.
                judged.refused = judged.refused or by_steel.refused
                judged.walled = judged.walled or by_steel.walled
            elif len(again.words) <= len(words or []):
                if log:
                    log(f"steel gave {len(again.words)} words against the "
                        f"DOM's {len(words or [])}, keeping the DOM read")
            elif section and not by_steel.named:
                # A section asked for by name and absent from Steel's markup
                # sends `_choose` to draw some other section, which then
                # wins on word count and answers a question nobody asked.
                # The titles matching says nothing about this: it is the
                # same page either way.
                if log:
                    log(f"steel's markup has no {section!r}, so its read "
                        f"answers a different question and is dropped")
            else:
                shot, words = Path(again.png), again.words

    # Refused rather than published, because a read this thin is not an
    # erasure. `words` and `shot` now always come from one read, so they
    # cannot disagree about scale the way they could when a third reader
    # wrote its own screenshot over the first one's and kept the first
    # one's words.
    if words is None or len(words) < least:
        # Short rather than walled or refused, and the difference is the
        # whole of this: a thin page has no remedy to offer, where a wall
        # has an archive mirror and a challenge has neither reader.
        judged.thin = not (judged.refused or judged.walled)
        return None
    if verdict is not None:
        # A read that answered carries no cause. The DOM can meet a wall on
        # a page Steel then reads, and the asker has their poem either way.
        verdict.refused = verdict.walled = verdict.thin = False
    return words, shot
