#!/usr/bin/env python
"""Fetch the nltk corpus `prosodic` needs, if it is not already here.

Scansion goes through `prosodic`, which asks nltk for `punkt` the first time
it parses a line, and nltk fetches it over the network. Four tests reach that
path, and the suite runs with no network, so on a cold cache the fetch fails
mid-run rather than downloading. That is the hermetic guard in
tests/conftest.py doing its job, and it is how this was found.

Asked for only when it is missing, because this sits inside `just check` and
a gate that cannot run offline is a gate nobody can run on a plane.
`nltk.download` reaches for its package index whether or not the package is
current, so checking locally first is what keeps the common case silent.
"""

from __future__ import annotations

import sys

WANTED = (("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab"))


def main() -> int:
    import nltk

    missing = []
    for path, package in WANTED:
        try:
            nltk.data.find(path)
        except LookupError:
            missing.append(package)

    if not missing:
        return 0

    print(f"fetching {', '.join(missing)} for prosodic", file=sys.stderr)
    for package in missing:
        if not nltk.download(package, quiet=True):
            print(f"could not fetch {package}; the four scansion tests will "
                  f"fail against the suite's network guard", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
