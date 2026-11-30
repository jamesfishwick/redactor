"""Choose among candidates that are already correct.

Everything reaching here satisfies the form and holds together
grammatically, so nothing in this module can fix a broken poem and nothing
needs to. The model ranks. It never generates, which removes invented words,
miscounted syllables and reordered lines as possibilities rather than leaving
them as bugs to catch downstream.

Inference goes through a Sprites connector. Inside a Sprite the gateway
identifies the caller by Fly's request signature, so no key is read, stored
or passed, and a probe that goes wrong cannot leak a credential the machine
never held.

Without a reachable gateway, `arbitrary` keeps the pipeline whole. Its output
is still form-correct and still readable. It just isn't chosen.
"""

from __future__ import annotations

import json
import os
import random
import re
import urllib.error
import urllib.request

GATEWAY = "https://api.sprites.dev/v1/gateway"
DEFAULT_MODEL = "anthropic/claude-sonnet-4.5"

PROMPT = """You are judging erasure poems. Each was made by deleting words from \
one web page and keeping the rest in their original order. They are all already \
correct: the syllable count scans and the grammar holds. Judge only what a reader \
would feel.

Prefer a poem that says something the page did not set out to say. Prefer concrete \
images over abstraction. Distrust one that merely quotes the page intact.

Page: {url}

{listing}

Score every poem out of 5. One line for each: its number, a colon, the score, \
then one sentence. Like this, for a poem numbered 7 scoring 4 out of 5:

7: 4 what it does, in one sentence

Nothing else."""


def arbitrary(candidates, seed: int | None = None):
    return random.Random(seed).choice(candidates) if candidates else None


def discover(provider: str = "openrouter") -> str | None:
    """Ask the gateway which connectors this Sprite can reach."""
    # Scoped to the provider asked for. The bare name returned the same id
    # whatever was wanted, which was harmless while openrouter was the only
    # caller and wrong the moment a second provider asked: a run that pinned
    # the GitHub connection would have sent its scrape there.
    override = os.environ.get(f"REDACTOR_{provider.upper()}_CONNECTION")
    if not override and provider == "github":
        # `bin/poll` defaults this to a GitHub connection id and passes it on
        # as `--connection`, so github is the one provider whose legacy value
        # is right. Honouring it for openrouter sent ranking traffic to
        # `/openrouter/<github-id>/`, the misroute this scoping exists to
        # stop.
        override = os.environ.get("REDACTOR_CONNECTION")
    if override:
        return override
    try:
        with urllib.request.urlopen(f"{GATEWAY}/list", timeout=20) as r:
            payload = json.load(r)
    except (urllib.error.URLError, OSError, ValueError):
        return None
    entries = payload.get("connections") or payload.get("gateways") or []
    for entry in entries:
        if entry.get("provider") == provider:
            return entry.get("id") or entry.get("connection_id")
    return None


def _why(err) -> str:
    """The gateway's own account of a refusal, which carries the remedy.

    A connector out of prepaid credit answers 403 with the dashboard URL that
    tops it up. Discarding the body leaves the caller unable to tell that from
    having no connector at all.
    """
    try:
        payload = json.loads(err.read().decode())
    except (ValueError, OSError):
        return str(getattr(err, "reason", "")) or "no reason given"
    # The gateway answers 401 with `{"error": "authentication failed"}`, a
    # string, so assuming an object here raised AttributeError from inside an
    # `except HTTPError` and killed the run that was trying to report the
    # refusal. Both shapes are real.
    # The payload itself may be a bare string, null or a list. Guarding only
    # what sits under "error" left the same AttributeError on the same path,
    # which is a reporting path: it fires from inside `except HTTPError` and
    # nothing upstream wraps it.
    if not isinstance(payload, dict):
        return str(payload)[:300]
    reason = payload.get("error")
    if isinstance(reason, dict):
        reason = reason.get("message")
    return reason if isinstance(reason, str) and reason else str(payload)[:300]


_SCORED = re.compile(
    r"^\s*(\d+)\s*[:.)]\s*([0-5])(?:\.\d+)?(?:\s*/\s*5)?"
    r"[\s,;:.\-\u2013\u2014/]*(.*)$")
"""Poem number, score, sentence.

The fractional part and a trailing `/5` are swallowed rather than left to
the sentence. `1: 4.5 lovely` published the caption `5 lovely` and
`1: 5/5 excellent` published `5 excellent`, because the pattern stopped at
the first digit and the separator class did not eat what followed. The
score itself stays the integer part, since the prompt asks out of 5.

The separator class holds every mark a model has been seen to put between
the score and the sentence, because whatever it does not eat is published.
It took whitespace, colon, period, hyphen and slash, and a published
caption read `, "dies under radio picks up / signals" turns the death
into...` with the comma still on it. Of seven separators tried against the
old class, four survived into the sentence: a comma, a semicolon, an en
dash and an em dash. `note.strip()` is no help, since it takes whitespace
and this is punctuation.
"""

TOKENS_A_LINE = 20
"""Output budget for one scored line, which is a number and a short sentence.

The prompt asks for a line per poem now, so the budget has to follow the
shortlist. A flat 300 was right for the single index this replaced and fits
about fifteen scored lines, so a shortlist of sixty was cut off around a
quarter of the way through and the poems past the cut could never win. Nothing
said so, because a truncated reply parses as a complete one.
"""


def _budget(n: int) -> int:
    return max(300, n * TOKENS_A_LINE)


def _pick(text: str, pool, log=None):
    """The best-scored poem and what the model said about it.

    Scores rather than a winner, because a number per poem is comparable
    across pages and across runs while "poem 14" is comparable with nothing.
    That is also what would let the per-word weights be fitted to this
    judgement later rather than guessed at.

    A model that answers in the older shape, one index and a sentence, is
    still understood. Drift in the reply is not a reason to publish nothing.
    """
    scored = []
    for raw in text.splitlines():
        # Models emphasise the numbers often enough to matter, and a stray
        # asterisk would otherwise land in the sentence or lose the line.
        m = _SCORED.match(raw.replace("*", "").replace("`", ""))
        if not m:
            continue
        n, score, note = int(m.group(1)) - 1, int(m.group(2)), m.group(3)
        if 0 <= n < len(pool):
            scored.append((score, n, note.strip()))
    if len(scored) >= max(1, len(pool) // 4):
        if log:
            best = max(s for s, _, _ in scored)
            log(f"scored {len(scored)} of {len(pool)}, best {best} of 5")
        # Ties on the score break toward the earlier poem, which `_draw` sorted
        # to be the better weighted one. Taking the plain tuple maximum broke
        # them on the index instead, so a tie at the top returned the
        # worst-weighted of the poems that tied, and on an integer scale across
        # sixty poems a tie at the top is the normal case.
        score, n, note = max(scored, key=lambda t: (t[0], -t[1]))
        return pool[n], note
    if scored:
        # Too few to trust, and the digit scrape below must not see it either.
        # Falling through sent a reply of three good scores to a reader that
        # concatenates the digits of its first line, so `1: 5 the clearest of
        # them` became index 15 and published a poem the model never named,
        # under two log lines that contradicted each other. Returning None
        # hands the caller back to its own arbitrary pick, which is honest
        # about being arbitrary.
        if log:
            log(f"only {len(scored)} of {len(pool)} poems scored, "
                f"so the reply is no judgement")
        return None

    head, _, note = text.partition("\n")
    digits = "".join(ch for ch in head if ch.isdigit())
    if not digits:
        return None
    idx = int(digits) - 1
    if not 0 <= idx < len(pool):
        return None
    if log:
        log("the model answered with one index rather than scores")
    return pool[idx], note.strip()


def by_gateway(candidates, words, url: str, connection: str | None = None,
               model: str | None = None, shortlist: int = 60,
               timeout: int = 120, log=None):
    """Rank through a Sprites connector. Returns (candidate, note) or None."""
    connection = connection or discover()
    if not connection:
        if log:
            log("no openrouter connector is attached to this Sprite")
        return None
    model = model or os.environ.get("REDACTOR_MODEL", DEFAULT_MODEL)

    pool = candidates[:shortlist]
    listing = "\n\n".join(f"{n + 1}.\n{c.render(words)}" for n, c in enumerate(pool))
    body = json.dumps({
        "model": model,
        "max_tokens": _budget(len(pool)),
        "messages": [{"role": "user",
                      "content": PROMPT.format(url=url, listing=listing)}],
    }).encode()

    req = urllib.request.Request(
        f"{GATEWAY}/openrouter/{connection}/v1/chat/completions",
        data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            reply = json.load(r)
    except urllib.error.HTTPError as err:
        # Checked before URLError, which it subclasses, so the body survives.
        if log:
            log(f"the openrouter connector answered {err.code}: {_why(err)}")
        return None
    except (urllib.error.URLError, OSError, ValueError) as err:
        if log:
            log(f"the openrouter connector could not be reached: {err}")
        return None

    try:
        text = reply["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError):
        return None

    # A reply cut off at the token limit still parses, and the poems past the
    # cut are simply absent from the scoring. Say so rather than ranking a
    # fraction of the shortlist as though it were all of it.
    if (reply.get("choices") or [{}])[0].get("finish_reason") == "length" and log:
        log(f"the reply hit the {_budget(len(pool))} token limit, "
            f"so the last poems went unscored")

    return _pick(text, pool, log)


def by_claude_code(candidates, words, url: str, shortlist: int = 60,
                   timeout: int = 180, log=None):
    """Rank with the Claude Code binary a Sprite already carries.

    This bills a Claude subscription rather than an API key, which is the
    difference between a hackathon costing nothing and costing per run. It is
    not a Sprites connector, so it cannot be the thing that satisfies that
    requirement on its own.
    """
    import shutil
    import subprocess

    exe = shutil.which("claude")
    if not exe:
        if log:
            log("the claude binary is not on PATH")
        return None
    pool = candidates[:shortlist]
    listing = "\n\n".join(f"{n + 1}.\n{c.render(words)}" for n, c in enumerate(pool))
    try:
        proc = subprocess.run(
            [exe, "-p", PROMPT.format(url=url, listing=listing)],
            capture_output=True, text=True, errors="replace",
            timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = proc.stdout.strip()
    if not text or "Not logged in" in text:
        if log:
            log("the claude binary is present but not logged in")
        return None
    return _pick(text, pool, log)


def by_model(candidates, words, url: str, *, log=None, **kw):
    """Try each ranker in turn; fall through to None so the caller can choose
    arbitrarily rather than fail.

    Each one says why it passed, because the three ways of getting no poem
    ranked are a missing connector, a connector that refused, and a missing
    binary, and they are worth telling apart.

    `kw` reaches the gateway alone, since a connection id and a model name
    mean nothing to the other. It used to be accepted here and dropped, so a
    caller naming a connection quietly got whichever one discovery found.
    """
    for ranker in (by_gateway, by_claude_code):
        got = ranker(candidates, words, url, log=log,
                     **(kw if ranker is by_gateway else {}))
        if got:
            if log:
                log(f"ranked by {ranker.__name__.removeprefix('by_')}")
            return got
    return None
