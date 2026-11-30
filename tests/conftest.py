"""Suite-wide isolation, enforced rather than asserted.

Four tests once reached api.sprites.dev because one fixture did not stub the
Steel call, and they passed, because the gateway refuses callers outside a
Sprite. Nothing in the repo noticed. Stubbing is the fix but not the guard: a
stub that goes missing takes the isolation with it and leaves the suite green,
which is how that regression arrived in the first place.

Two guards. One refuses a connection this process opens off the machine,
the other refuses a `subprocess.Popen` spawn of a program that is not on a
short list. The second is what covers a child process, whose sockets the
first cannot see at all.

Neither is airtight, and the limits are worth stating rather than implying.
The socket guard does not cover `os.system` or `os.posix_spawn`, and
`socket.getaddrinfo` is unguarded, so a name leaves the machine before the
connect is refused. No reader in this repo takes either path. They are
listed because a future one might, and because a guard is easier to trust
when it says what it does not do.

Taking the binaries away instead is not enough on its own. `read` wraps the
whole browser session in a broad `except`, so a browser that will not launch
is swallowed there and the test still passes. Refusing the spawn here names
the test that tried, which a missing binary cannot do.

Mutation-tested on a machine carrying nltk's corpus: dropping the
`via_steel` stub from the fixtures that feed `read_page` fails the suite
with the guard's own message.

The other stub, `dom.read`, is not covered at all. The browser is an
optional extra, and without it the DOM reader returns early rather than
launching, so dropping that stub fails on ordinary assertions instead.
"""

from __future__ import annotations

import socket
import subprocess

import pytest


class EscapedTheSuite(BaseException):
    """A test reached outside the machine, and nothing may catch it.

    Deliberately not an `Exception`. `read` wraps the whole browser session
    in `except Exception`, and `read_page` wraps its Steel stage in one, so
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
                f"suite runs with no network: stub the reader that went "
                f"out, or mark the test `allow_network` and say why it has "
                f"to. If this is nltk fetching a corpus for `prosodic`, run "
                f"`just warm` once instead."
            )

        return connect

    monkeypatch.setattr(socket.socket, "connect", guard(_CONNECT))
    monkeypatch.setattr(socket.socket, "connect_ex", guard(_CONNECT_EX))


_POPEN = subprocess.Popen

# An allowlist, because a denylist of reader binaries only guards the readers
# that exist today. Measured: a test running `python3 -c "socket.create_
# connection(...)"` reached the network and the suite reported one pass, since
# the socket guard above is in-process and cannot see a child's sockets.
#
# Measured by instrumenting Popen across a full run, the suite spawns exactly
# one program. The render tests drive ImageMagick over local files, which is
# their subject. Anything else wanting to run is a decision, so it belongs
# here deliberately rather than arriving with a reader.
MAY_SPAWN = frozenset({
    "magick",
    # The browser engine renders a local file. The guard cannot see a child
    # process's sockets, so what keeps this offline is CHROME_FLAGS'
    # --disable-background-networking plus a file:// url, and not the guard.
    "chromium", "chromium-browser", "google-chrome",
    "google-chrome-stable", "chrome",
    # macOS ships it with a space in the basename.
    "google chrome",
})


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
def no_subprocess_readers(monkeypatch, request):
    """Refuse an unlisted spawn, naming the test that asked for one.

    Its own marker, not `allow_network`. Sharing one meant a test needing a
    single request lost the spawn guard as well, without saying so.
    """
    if request.node.get_closest_marker("allow_subprocess"):
        return

    def guard(args, *rest, **kwargs):
        name = _program(args)
        if name not in MAY_SPAWN:
            raise EscapedTheSuite(
                f"{request.node.nodeid} tried to launch {name!r}. Reading a "
                f"real page is not this suite's job: stub the reader it "
                f"reached for. Every reader `read_page` falls through to "
                f"needs one, not only the first. If this program really has "
                f"to run, add it to MAY_SPAWN and say why."
            )
        return _POPEN(args, *rest, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", guard)
