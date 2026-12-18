"""Speak the Wayland wire protocol over one persistent socket, with events read on a background thread."""

import os
import re
import select
import socket
import struct
import threading
from collections.abc import Callable
from pathlib import Path

__all__ = [
    "Connection",
    "WaylandError",
    "find_display",
    "pack_fixed",
    "pack_request",
    "pack_string",
    "pack_uints",
    "read_string",
]

NO_SESSION = (
    "this terminal is not in a Wayland session: start wingsuit from a terminal on your desktop, "
    "or set WAYLAND_DISPLAY to its socket, such as wayland-1"
)

DISPLAY_ID = 1
Handler = Callable[[int, bytes], None]


class WaylandError(RuntimeError):
    """The compositor refused a request, lacks a protocol or went away."""


class Connection:
    """One client connection: requests go out from any thread, events arrive on the reader thread.

    A handler is called as `handler(opcode, body)` for each event of its object. Handlers run on the reader thread, so
    they must not wait for another event.
    """

    def __init__(self, display: str | None = None) -> None:
        """Connect to `display`, a socket name or path, or else to the session's, and list the globals."""
        name = display or find_display()
        path = name if name.startswith("/") else os.path.join(os.environ.get("XDG_RUNTIME_DIR", ""), name)
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._socket.connect(path)
        except OSError as error:
            self._socket.close()
            raise WaylandError(f"cannot reach the Wayland desktop at {path} ({error.strerror}): {NO_SESSION}") from error
        self.globals: list[tuple[str, int, int]] = []
        self.error: str | None = None
        self.on_close: Callable[[], None] = lambda: None
        self._lock = threading.RLock()
        self._handlers: dict[int, Handler] = {DISPLAY_ID: self._handle_display}
        self._next_id = 2
        self._free_ids: list[int] = []
        self._waiting: set[threading.Event] = set()
        self._reader = threading.Thread(target=self._read_events, name="wingsuit-wayland", daemon=True)
        self._reader.start()
        self._registry = self.create(DISPLAY_ID, 1, handler=self._handle_registry)
        self.roundtrip()

    def send(self, target: int, opcode: int, payload: bytes = b"", *, fds: tuple[int, ...] = ()) -> None:
        """Send one request, with any file descriptors attached to its first byte."""
        self.send_raw(pack_request(target, opcode, payload), fds=fds)

    def send_raw(self, requests: bytes, *, fds: tuple[int, ...] = ()) -> None:
        """Send packed requests in one write, so that nothing from another thread lands between them."""
        with self._lock:
            if self.error:
                raise WaylandError(self.error)
            try:
                sent = socket.send_fds(self._socket, [requests], list(fds)) if fds else 0
                self._socket.sendall(requests[sent:])
            except OSError as error:
                self._fail(f"Wayland connection lost: {error}")
                raise WaylandError(self.error) from error

    def create(
        self,
        target: int,
        opcode: int,
        before: bytes = b"",
        *,
        after: bytes = b"",
        handler: Handler | None = None,
        fds: tuple[int, ...] = (),
    ) -> int:
        """Send a request that makes an object and return its id; `before` and `after` surround the id on the wire."""
        with self._lock:
            new_id = self._free_ids.pop() if self._free_ids else self._next_id
            if new_id == self._next_id:
                self._next_id += 1
            self._handlers[new_id] = handler or (lambda opcode, body: None)
            self.send(target, opcode, before + pack_uints(new_id) + after, fds=fds)
        return new_id

    def adopt(self, object_id: int, handler: Handler | None) -> None:
        """Route the events of an object that the compositor made to `handler`, or drop them when it is None.

        Call it on the reader thread, in the handler of the event that announced the object, before its events come.
        """
        with self._lock:
            if handler:
                self._handlers[object_id] = handler
            else:
                self._handlers.pop(object_id, None)

    def bind(self, interface: str, version: int, *, index: int = 0, handler: Handler | None = None) -> int:
        """Bind the `index`-th global of `interface`, at `version` or whatever lower version is offered."""
        offers = [(name, offered) for name_of, name, offered in self.globals if name_of == interface]
        if index >= len(offers):
            raise WaylandError(f"the compositor does not offer {interface}")
        name, offered = offers[index]
        before = pack_uints(name) + pack_string(interface) + pack_uints(min(version, offered))
        return self.create(self._registry, 0, before, handler=handler)

    def version(self, interface: str) -> int:
        """Return the offered version of `interface`, or 0 when the compositor lacks it."""
        return max((offered for name, _, offered in self.globals if name == interface), default=0)

    def roundtrip(self, timeout: float = 5.0) -> None:
        """Wait until the compositor has handled every request sent so far."""
        done = threading.Event()
        with self._lock:
            self._waiting.add(done)
        self.create(DISPLAY_ID, 0, handler=lambda opcode, body: done.set())
        arrived = done.wait(timeout)
        with self._lock:
            self._waiting.discard(done)
        if self.error:
            raise WaylandError(self.error)
        if not arrived:
            raise WaylandError(f"the compositor did not answer within {timeout:g} s")

    def close(self) -> None:
        """Close the socket and let the reader thread end."""
        self._fail("the Wayland connection is closed")
        if threading.current_thread() is not self._reader:
            self._reader.join(timeout=1)
        self._socket.close()

    def _read_events(self) -> None:
        buffer = bytearray()
        try:
            while not self.error:
                select.select([self._socket], [], [])
                chunk = self._socket.recv(65536)
                if not chunk:
                    raise WaylandError("the compositor closed the Wayland connection")
                buffer += chunk
                start = 0
                while len(buffer) - start >= 8:
                    target, word = struct.unpack_from("<II", buffer, start)
                    size = word >> 16
                    if len(buffer) - start < size:
                        break
                    handler = self._handlers.get(target)
                    if handler:
                        handler(word & 0xFFFF, bytes(buffer[start + 8 : start + size]))
                    start += size
                del buffer[:start]
        except (OSError, ValueError, WaylandError) as error:
            self._fail(str(error))

    def _handle_display(self, opcode: int, body: bytes) -> None:
        if opcode == 0:
            target, code = struct.unpack_from("<II", body)
            raise WaylandError(f"protocol error {code} on object {target}: {read_string(body, 8)[0]}")
        (freed,) = struct.unpack("<I", body)
        with self._lock:
            self._handlers.pop(freed, None)
            self._free_ids.append(freed)

    def _handle_registry(self, opcode: int, body: bytes) -> None:
        if opcode == 0:
            (name,) = struct.unpack_from("<I", body)
            interface, end = read_string(body, 4)
            self.globals.append((interface, name, struct.unpack_from("<I", body, end)[0]))

    def _fail(self, reason: str) -> None:
        with self._lock:
            if self.error:
                return
            self.error = reason
            waiting = list(self._waiting)
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        for event in waiting:
            event.set()
        self.on_close()


def find_display() -> str:
    """Return the session's Wayland socket: WAYLAND_DISPLAY, or else the only one in XDG_RUNTIME_DIR.

    A terminal multiplexer whose server outlived a login may have lost the variable while the desktop runs on. Raise
    WaylandError when there is no socket or more than one to choose from.
    """
    if name := os.environ.get("WAYLAND_DISPLAY"):
        return name
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", ""))
    sockets = sorted(path.name for path in runtime.glob("wayland-*") if re.fullmatch(r"wayland-\d+", path.name))
    if len(sockets) == 1 and runtime.name:
        return sockets[0]
    raise WaylandError(NO_SESSION)


def pack_request(target: int, opcode: int, payload: bytes = b"") -> bytes:
    """Pack one request: object id, then size and opcode, then its arguments."""
    return struct.pack("<II", target, (8 + len(payload)) << 16 | opcode) + payload


def pack_uints(*values: int) -> bytes:
    """Pack unsigned 32-bit arguments; negative values are stored as the signed integers they are."""
    return struct.pack(f"<{len(values)}I", *(value & 0xFFFFFFFF for value in values))


def pack_fixed(value: float) -> bytes:
    """Pack a 24.8 fixed-point argument."""
    return struct.pack("<i", round(value * 256))


def pack_string(value: str) -> bytes:
    """Pack a string argument: length with the closing NUL, then the bytes padded to four."""
    encoded = value.encode() + b"\0"
    return struct.pack("<I", len(encoded)) + encoded + b"\0" * (-len(encoded) % 4)


def read_string(body: bytes, offset: int) -> tuple[str, int]:
    """Read the string at `offset` and return it with the offset of the next argument."""
    (length,) = struct.unpack_from("<I", body, offset)
    start = offset + 4
    return body[start : start + length - 1].decode(errors="replace"), start + length + (-length % 4)
