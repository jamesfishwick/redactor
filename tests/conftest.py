"""Suite-wide isolation, enforced rather than asserted.

Four tests once reached api.sprites.dev because one fixture did not stub the
Steel call, and they passed, because the gateway refuses callers outside a
Sprite. Nothing in the repo noticed. Stubbing is the fix but not the guard: a
stub that goes missing takes the isolation with it and leaves the suite green,
which is how that regression arrived in the first place.

Two guards, because one reader goes out through a socket and the other goes
out through a process. Taking the binaries away instead is not enough on its
own: `read_page` wraps its OCR stage in a broad `except`, so a browser that
will not launch is swallowed there and the test still passes. Refusing the
spawn here names the test that tried, which a missing binary cannot do.

Both are mutation-tested: dropping any one stub from the fixtures that feed
`read_page` fails the suite with the guard's own message. That is the
property worth having, since the stubs are what the isolation rests on.
"""

from __future__ import annotations

import socket
import subprocess

import pytest


class EscapedTheSuite(BaseException):
    """A test reached outside the machine, and nothing may catch it.

    Deliberately not an `Exception`. `read_page` wraps its OCR stage in
    `except Exception`, and `read` wraps the whole browser session in one, so
    a guard raising anything ordinary is swallowed by the code it is
    watching and the test goes green anyway. Measured: both guards below
    fired and both were absorbed before pytest saw them.
    """


_CONNECT = socket.socket.connect
_CONNECT_EX = socket.socket.connect_ex

LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})


def _is_local(address) -> bool:
    # A unix socket's address is a path rather than a (host, port) pair, and
    # reaching the network through one is not a thing this suite does.
    if not isinstance(address, tuple) or not address:
        return True
    return address[0] in LOOPBACK


@pytest.fixture(autouse=True)
def no_outbound_sockets(monkeypatch, request):
    """Refuse a connection off this machine, naming the test that tried."""
    if request.node.get_closest_marker("allow_network"):
        return

    def guard(original):
        def connect(self, address, *args, **kwargs):
            if _is_local(address):
                return original(self, address, *args, **kwargs)
            raise EscapedTheSuite(
                f"{request.node.nodeid} tried to reach {address!r}. This "
                f"suite runs with no network: stub the reader that went out, "
                f"or mark the test `allow_network` and say why it has to."
            )

        return connect

    monkeypatch.setattr(socket.socket, "connect", guard(_CONNECT))
    monkeypatch.setattr(socket.socket, "connect_ex", guard(_CONNECT_EX))


_POPEN = subprocess.Popen

# What a test has no business launching. ImageMagick is absent on purpose:
# the render tests drive `magick` over local files and that is their subject.
#
# Matched as a substring, because the executable a browser is installed as
# varies by platform and by install: `find_chrome` returns
# "Google Chrome" here, with a space, which an exact list of hyphenated
# names missed and let the launch through.
BROWSERS = ("chrome", "chromium", "headless_shell", "firefox", "webkit",
            "msedge", "safari")
# `node` because Playwright reaches the browser through its driver process,
# so refusing the browser's own name alone would miss it.
LAUNCHERS = frozenset({"node", "tesseract"})


def _off_limits(name: str) -> bool:
    return name in LAUNCHERS or any(b in name for b in BROWSERS)


def _program(args) -> str:
    import os

    if isinstance(args, (str, bytes)):
        first = args
    else:
        seq = list(args)
        if not seq:
            return ""
        first = seq[0]
    if isinstance(first, bytes):
        first = first.decode("utf-8", "replace")
    return os.path.basename(os.fspath(first)).lower()


@pytest.fixture(autouse=True)
def no_browser_or_ocr(monkeypatch, request):
    """Refuse to launch a reader, naming the test that asked for one."""
    if request.node.get_closest_marker("allow_network"):
        return

    def guard(args, *rest, **kwargs):
        name = _program(args)
        if _off_limits(name):
            raise EscapedTheSuite(
                f"{request.node.nodeid} tried to launch {name!r}. Reading a "
                f"real page is not this suite's job: stub the reader it "
                f"reached for. Every reader `read_page` falls through to "
                f"needs one, not only the first."
            )
        return _POPEN(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", guard)
