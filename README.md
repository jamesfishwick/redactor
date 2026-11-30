# redactor

Finds an erasure poem hidden in a web page, then covers everything else.

![A column of legal text under correction fluid. Two phrases are left standing in it, "to be" on one line and "that a work is unpublished shall" on the next, with the erased lines showing through faintly behind](docs/erasure-fairuse.png)

That is [section 107 of the Copyright Act](https://www.copyright.gov/title17/92chap1.html), the fair use statute, which is the law deciding whether erasure poetry is legal at all. 184 words, 7,175 of whose erasures scan as iambic pentameter. This is the one a model chose:

```
to be that a work is unpublished shall
```

The poem is one metrical line. The page breaks it across two, because the words are where the statute put them and an erasure never moves anything. What the model said about it: the clause turns into something close to Hamlet, so a copyright provision becomes a small poem about work that is never released.

## One more

![Two surviving lines on a blog page under correction fluid, reading "out from a safe location, like town, and trekked their way to" and "the trek; the problem is that I'm too smart and I care too"](docs/erasure-tabletop.png)

From [a tabletop blog arguing about how to end a session](https://theangrygm.com/ask-angry-journey-home/). 1,975 words, and 187 of its erasures are rhymed quatrains, 8/6/8/6 with the second and fourth lines rhyming:

```
out from a safe location, like
town, and trekked their way to
the trek; the problem is that I'm
too smart and I care too
```

Both are true subsequences of their page, in original order, with nothing added, chosen by a model from a sample drawn uniformly across the whole page rather than off the front of an enumeration.

An erasure keeps some of a source and deletes the rest. Nothing is added, nothing is reordered, and what survives stays where it was on the page. `redactor` enumerates every erasure of a page that satisfies a given form, ranks them, and renders the winner as a redacted screenshot.

## The problem it solves

A form alone is not a constraint worth having. The 43-word opening of _Moby-Dick_ contains 15,829,992,033 valid 5/7/5 erasures, and essentially all of them are word salad:

```
Call me Some never / how precisely, having no / me on thought a the
```

Two filters cut that to something a reader can be shown.

<!-- measured:constraints -->

Measured on the 43-word opening of _Moby-Dick_, counting 5/7/5 erasures. Trigrams are learned from the paragraph itself, as the tool does, giving a vocabulary of 40.

| constraint                 | candidates     |
| -------------------------- | -------------- |
| none                       | 15,829,992,033 |
| POS trigram                | 3,616          |
| contiguity, 3 runs         | 89,813         |
| contiguity, 2 runs         | 1,643          |
| contiguity 2 + POS trigram | 95             |

<!-- /measured:constraints -->

Contiguity is the one to keep. It cuts further on its own, it needs no model and no tagger, and the reason is better than the number: the source is already grammatical, so keeping its spans intact inherits its syntax outright. Part-of-speech transitions only check tag triples, a weaker proxy for the same thing, and one whose strength depends entirely on how much text the triples were learned from. That parameter went unstated the first time this table was written, which is why the caption carries it now.

Once the set is small enough to enumerate and read, a model never has to generate anything. It ranks. That removes invented words, miscounted syllables and reordered lines as possibilities rather than as bugs to catch.

## Use

```sh
redactor https://example.com/some-page
redactor https://example.com --form tanka --runs 3
redactor https://example.com --no-image        # text only, no screenshot
redactor https://example.com --no-llm --seed 7 # deterministic, no API calls
redactor https://example.com --style black     # bars instead of correction fluid
```

`--seed` covers every draw the derivation makes: the candidates sampled, the one an unranked run picks, and the brushwork. Two things sit outside it. A run is reproducible on the machine that made it, and a poem published from another machine may not come back.

The first is layout. Contiguity is judged on where words actually landed, so the candidate space is a function of the rendered page rather than of its text, and anything that rewraps a line changes which erasures exist. The pipeline pins the viewport width for this reason. A different browser build or a missing font still moves it.

The second is the `meter` extra. With `prosodic` installed the metrical gate consults it, and without it the gate falls open, so the same seed on the same page admits a wider set of candidates on a machine that lacks it.

## Forms

`--form auto` is the default. It climbs to the hardest form the page will admit and tells you which one that was.

Difficulty here is measured, not asserted: it is how rarely a page admits the form at all, out of the erasures that fit it by syllable count.

<!-- measured:forms -->

Measured on [https://theangrygm.com/ask-angry-journey-home/](https://theangrygm.com/ask-angry-journey-home/), 1,975 words of article.

| form         | admits  | of        | shape                       |
| ------------ | ------- | --------- | --------------------------- |
| `quatrain`   | 0.03%   | 1,951,963 | 8/6/8/6, rhymed .A.A        |
| `couplet`    | 0.20%   | 5,007,538 | 10/10, rhymed AA            |
| `ballad`     | 3.52%   | 1,951,963 | 8/6/8/6, alternating stress |
| `pentameter` | 27.18%  | 5,900,413 | 10, alternating stress      |
| `tetrameter` | 36.86%  | 5,080,958 | 8, alternating stress       |
| `fib`        | 100.00% | 1,116,150 | 1/1/2/3/5/8                 |
| `cinquain`   | 100.00% | 1,587,247 | 2/4/6/8/2                   |
| `tanka`      | 100.00% | 1,113,366 | 5/7/5/7/7                   |
| `lune`       | 100.00% | 3,522,550 | 5/3/5                       |
| `haiku`      | 100.00% | 3,753,727 | 5/7/5                       |

Regenerate with `scripts/measure.py forms https://theangrygm.com/ask-angry-journey-home/`.

<!-- /measured:forms -->

The syllabic forms admit everything that fits them because they have no stress requirement to fail.

Ordering by difficulty buys more than a badge. A tight metrical form can only be satisfied by long contiguous spans, so its output inherits the source's grammar wholesale and reads better than a loose form's. Harder is not a trade against sense. It buys sense.

### Word-level shapes

`--shape snowball` and friends constrain which words survive and say nothing about lines, so the page supplies the layout.

`snowball` (each word a letter longer than the last), `univocalic:o`, `lipogram:e`, `abecedarian`, `chain`.

These sit at the bottom of the ladder and are only reached automatically when no form fits. A snowball is legible as a rule and almost never as a sentence:

```
a / it / the / week. / Start / Ollama / exactly / partners / connector / guidelines / Hacksgiving
```

## How it looks

Two styles, one geometry. `black` lays an opaque bar over the erased words. `whiteout` is the default, and imitates correction fluid brushed over a printed page, after Mary Ruefle's _A Little White Shadow_: strokes dragged along the lines of type, ragged where they stop, and opaque enough that what they cover reads as a smudge rather than as words.

One mark per run of erased words in either style, lifted wherever a word is kept. A phrase of four covered words takes one stroke and the kept word after it takes none, so what the finished page shows is word-shaped marks with paper between them. The column used to be covered in a single pass with the survivors composited back, which is cheaper and wrong twice over: a rectangle of fluid has no word shapes in it, so the page read as a blank panel, and it painted whatever else shared the column. Figures, rules and interface all came out white. Nothing is painted now that a word was not measured at, which is also what keeps the leading between two lines as paper rather than welding them into a slab. The cost is that anything the reader found no box for stays on the page, where covering the column used to catch it by accident.

![Two erasures of the Hacker News guidelines, one per style, each with its own poem. On the left, white strokes of differing lengths lie along the lines of type on cream paper, with cream showing between every line and around the surviving phrases, which sit in black on paper nothing has touched. On the right, the same page in the other style, black bars where the left panel has white ones, its own kept words on bare paper between them](docs/whiteout-vs-black.png)

The fluid is mixed from the page rather than fixed. Sampling Ruefle's scan gives paper at `(237,212,188)` and fluid at `(244,240,242)`, so the rule is to take most of the color out of the background and raise its lightness. Applied to that same paper it returns `(245,243,241)`. That keeps the two in one family on any page, instead of dropping a white that belongs to no page onto a cream one or a dark one. `--fluid '#f5f3f1'` overrides it.

Hacker News reads `(250,250,240)`, so the fluid lands at white and the kept words stay on the cream the page already had. Inside a stroke the fluid measures flat, so what the covered text leaves is a change of tone at the stroke's edges rather than a shape under it.

![A detail of the same page at full size. One surviving phrase in crisp black on the page's own cream, the stroke that covers the rest of its line stopping short of it on both sides, and separate strokes on the lines above and below with cream paper between them](docs/whiteout-cream-page.png)

The fluid is never darker than the paper. Fluid sits on top of a page and catches more light than the page does, so mixing it darker reverses what the eye reads: the covered column turns into a wash, the paper around each surviving word turns into the brightest thing on the page, and the erasure looks applied to the words that were kept. Paper already at white gets fluid at white, and the stroke reads by its edges and its texture instead. A page can look blank where its words came out. It cannot look painted over the words that stayed.

The whiteout is not fully opaque, so what ghosts through is bounded two ways: what sits under a mark is blurred before the fluid goes on, and the fluid never thins past `GHOST_FLOOR`. That blur is masked to the strokes, so a kept word and anything that is not type come through untouched. What shows is a word's shape and none of its letters.

Coverage takes in every line whatever the poem keeps. Narrowing it to the lines the poem survives on is the cheap way to avoid rendering a lot of empty page, and it stops being an erasure: measured on an essay page, a one-line poem covered that way left 255 of the page's 292 words readable.

So the framing is decided separately, and it is the part that keeps the result a page. A poem drawn from a long article survives in a handful of lines. Cropped to those lines it is a strip two glyphs tall with nothing around it, and stretched from the first surviving line to the last it is mostly covering with nothing underneath, which is what one ballad gave when its two halves landed 2,000 pixels apart. The render keeps `CONTEXT_LINES` either side of every line the poem survives on, grows those runs outward until the image holds `PAGE_LINES` of type, and stacks them where the poem was spread too far for them to meet. A page with fewer lines than the floor is shown whole. A one-line poem still comes out a page.

Both styles take `--seed`, and the same seed renders the same page. That holds within one ImageMagick build. The noise generator is free to change between versions, so a seed is not a durable description of a render.

## Reading a page

Two readers, asked in order, and the order is the point.

The browser's own DOM goes first. It knows each word exactly and knows whether that word sits in a nav, a footer or a cookie bar, which is what lets the furniture be dropped before a poem is built out of it. A thin answer falls through to the next reader.

Steel comes second. It is a Sprites connector, so the gateway authenticates by Fly request signature and no key is read or stored, and it fetches from its own machines: one album page that answered this browser with nothing at all gave Steel 1,160 words. The markup still goes back through the browser, because an erasure needs a box per word and HTML carries none. Set `REDACTOR_STEEL_CONNECTION` to pin a connector id. With none set it is discovered from the gateway, and with none attached the stage says so and is skipped.

Nothing compares what Steel returns against what this browser saw. Steel is asked for the url you gave, and that url is what gets recorded as the source, so a geo-variant or a localised edition is an honest answer for it: follow the source link and you get whatever it serves you too. A title comparison stood here and was wrong both ways. It refused a correct 900-word read because the local shell had rendered under "Loading...", and it never fired at all on the page Steel exists for, which has no local title to compare against. The question worth asking is whether the words are the page or an interstitial, which is what the phrase lists below do. The one identity check left is narrower, and looser than it sounds: ask for a section by name and a read is dropped unless the section's words appear somewhere in it. A cross-reference satisfies that, so a page citing a section it does not contain passes. Telling a heading from a mention needs a heading model the reader does not have, which is [#58](https://github.com/jamesfishwick/redactor/issues/58).

Three phrase lists stand in front of all of this, because a site that declines you still answers with a page and that page has words on it. One holds bot-challenge wording, one holds consent-wall collocations, and one holds paywall and sign-in appeals. Each phrase is a whole clause rather than the words inside it: "subscribe to read" is what a page about newsletters says in earnest, and "subscribe to continue reading" is a wall. Every entry carries a page that says it, and a test fails if a phrase is added without one.

A page that answers with a bot challenge is refused, and nothing after it runs. The DOM's refusal is checked before Steel starts, so Steel is never handed the url. A challenge Steel collects is a different fact, and costs Steel's read instead. Steel fetches from its own machines, so a site refusing Steel says nothing about the page this browser rendered. Measured on a Cloudflare interstitial, Steel's residential proxy returned the same interstitial, so there was nothing to gain either way, and a site declining automated access is still declining it. The distinction the whole arrangement rests on is between a page the browser _could not_ read, which is what the fallback exists for, and a page it read and refused, which it must not undo.

## Publishing

`--publish owner/repo` writes the result through the GitHub Sprites connector: the poem, the render, and the provenance to check it. From inside a Sprite the gateway identifies the caller by Fly's request signature, so no token is read, stored or passed.

With no `ANTHROPIC_API_KEY` the pipeline still completes. It picks arbitrarily from the candidate set, and the result is still form-correct and still readable. It just isn't chosen.

It commits to `main`, three commits a run: the render, the poem, and the gallery entry. Pull before you push and expect to do it often, because the schedule fires every two hours whether or not anyone is working. The split that keeps this survivable is that the agent writes only `erasures/` and `GALLERY.md` and never touches anything a person edits. CI skips those paths, so a publish costs no build.

## Requirements

Python 3.11, plus ImageMagick's `magick` for the rendered output. Both readers go through Playwright's Chromium, so `pip install 'redactor[browser]'` and `playwright install chromium` are what make an image possible at all. `--no-image` needs none of that and reads the page's text over HTTP.

`just warm` once before the tests. Scansion goes through `prosodic`, which asks nltk for the `punkt` corpus the first time it parses a line, and nltk fetches it over the network. The suite runs with no network at all, so a corpus arriving mid-run fails instead of downloading.

Part-of-speech pruning is optional. Install `spacy` and `en_core_web_sm` to enable it. Without them the contiguity limit carries the pruning on its own.

## What does not work

Mesostics, acrostics and concrete verse cannot be erasures. An erasure may only delete, so it inherits the source's layout, while those forms need a constructed one: a mesostic wants its spine letters stacked at a single x position, and no page will supply that by accident. Measured on 506 words of a real page, a strict Cage mesostic with any vertical descent requirement has zero solutions.

Forms that constrain which words survive compose fine. Forms that dictate where words sit do not.
