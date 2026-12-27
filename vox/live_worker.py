"""Local synchronous transport for the optional RealtimeSTT example (POSIX)."""

from array import array
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time

PROGRAM = Path(__file__).resolve()
PROTOCOL = "vox.live/1"
MAX_SAMPLES = 32000
MAX_REPLY = 1 << 20
SIZE = struct.Struct("<I")


def _read(sock, n):
    data = bytearray()
    while len(data) < n:
        part = sock.recv(n - len(data))
        if not part:
            raise EOFError("Voxtral peer disconnected")
        data.extend(part)
    return bytes(data)


def _receive(sock, limit):
    n, = SIZE.unpack(_read(sock, SIZE.size))
    if not 0 < n <= limit:
        raise ValueError(f"invalid Voxtral frame length: {n}")
    return _read(sock, n)


def _send(sock, data):
    sock.sendall(SIZE.pack(len(data)) + data)


def _reply(sock, **message):
    raw = json.dumps(message, ensure_ascii=False, allow_nan=False).encode()
    if len(raw) > MAX_REPLY:
        raise OverflowError("Voxtral reply exceeds 1 MiB")
    _send(sock, raw)


def serve(sock, create_session, **info):
    """Only one session and one request at a time. Deliver updates *during* decode."""
    def deliver(update):
        event = asdict(update)
        event["sent_ns"] = time.monotonic_ns()
        _reply(sock, event=event)

    _reply(sock, ready=PROTOCOL, **info)
    session = None
    try:
        while True:
            packet = _receive(sock, 1 + 4 * MAX_SAMPLES)
            value = None
            if packet == b"quit":
                return
            if packet == b"open" and session is None:
                session = create_session(on_text=deliver, capacity=MAX_SAMPLES)
            elif session is None:
                raise RuntimeError("no open session")
            elif packet.startswith(b"+"):
                # Native array('f') input also keeps the protocol tests stdlib-only.
                pcm = array("f", packet[1:])
                if sys.byteorder != "little":
                    pcm.byteswap()
                try:
                    value = session.accept_audio(pcm, 16000)
                except (BufferError, ValueError, OverflowError) as exc:
                    # Session.accept_audio rejects atomically. Do not retry or drop audio.
                    _reply(sock, rejected=type(exc).__name__, message=str(exc))
                    continue
            elif packet == b"decode":
                value = session.decode()
            elif packet == b"result":
                value = asdict(session.get_result())
            elif packet == b"finish":
                value = asdict(session.finish())
            elif packet == b"reset":
                session.reset()
            elif packet == b"cancel":
                session.cancel()
            elif packet == b"close":
                session.close()
                session = None
            else:
                raise ValueError("unexpected Voxtral command")
            _reply(sock, value=value)
    finally:
        if session is not None:
            session.close()


def _load():
    import soundfile as sf
    from vox.doctor import check_plan
    from vox.online import LiveTranscriber

    if sf.__version__ != "0.14.0":
        raise RuntimeError("expected SoundFile 0.14.0 in the Voxtral environment")
    engine = LiveTranscriber(delay_ms=480, decoder="full", audio="eager", factor=3)

    def create(**kwargs):
        session = engine.create_streaming_session(**kwargs)
        try:
            check_plan(session.backend.plan, role=os.environ.get("VOX_ROLE", "release"))
        except BaseException:
            session.close()
            raise
        return session

    return create, dict(soundfile=sf.__version__, delay_ms=480, decoder="full", audio="eager")


def run(fd, load=_load):
    with socket.socket(fileno=fd) as sock:
        try:
            create, info = load()
            serve(sock, create, **info)
        except (EOFError, ConnectionError):
            return
        except Exception as exc:
            _reply(sock, error=f"{type(exc).__name__}: {exc}"[:2048])


class Worker:
    """One private socket. The owner serializes calls and owns teardown."""

    def __init__(self, root, on_text, *, timeout=30):
        if not 0 < timeout <= 300:
            raise ValueError("timeout must be in (0, 300] seconds")
        launcher = Path(root).resolve(strict=True) / "scripts/dist-python.sh"
        self.on_text = on_text
        self.sock, child = socket.socketpair()
        try:
            with child:
                fd = child.fileno()
                self.process = subprocess.Popen(
                    [str(launcher), str(PROGRAM), str(fd)],
                    pass_fds=(fd,), stdin=subprocess.DEVNULL, stdout=sys.stderr,
                )
            self.sock.settimeout(180)
            self.info = self._read_reply()
            if self.info.get("ready") != PROTOCOL:
                raise RuntimeError("incompatible Voxtral worker")
            self.sock.settimeout(timeout)
        except BaseException:
            self.close()
            raise

    def _read_reply(self):
        message = json.loads(_receive(self.sock, MAX_REPLY))
        if "error" in message:
            raise RuntimeError(f"Voxtral worker: {message['error']}")
        return message

    @property
    def closed(self):
        return self.sock.fileno() == -1

    def request(self, packet):
        if self.closed:
            raise RuntimeError("closed Voxtral worker")
        try:
            _send(self.sock, packet)
            while True:
                message = self._read_reply()
                if "event" not in message:
                    break
                event = message["event"]
                event["received_ns"] = time.monotonic_ns()
                if self.on_text is not None:
                    self.on_text(event)
            if "value" in message:
                return message["value"]
            error = {"BufferError": BufferError, "ValueError": ValueError,
                     "OverflowError": OverflowError}[message["rejected"]]
        except BaseException:
            # Lost framing, a failed sink or an ambiguous command must not be replayed.
            self.close()
            raise
        raise error(message["message"])

    def close(self):
        if self.sock.fileno() == -1:
            return
        try:
            self.sock.settimeout(0.2)
            _send(self.sock, b"quit")
        except OSError:
            pass
        self.sock.close()
        if hasattr(self, "process"):
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


if __name__ == "__main__":
    run(int(sys.argv[1]))
