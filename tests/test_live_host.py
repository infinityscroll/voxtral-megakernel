"""Real socket, launcher and vox.live.Session; no model, downloads or GPU."""

from array import array
from importlib.util import find_spec
import os
from pathlib import Path
import socket
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from vox import live_worker as wire
from vox.live import Session, WORD


class Tape:
    def step(self, window, i):
        if i == 0 and window[0] == -1:
            raise RuntimeError("device failed")
        if i == 0 and window[0] == -0.5:
            time.sleep(0.3)
        return (1001, WORD, 1002, 1003, WORD, 2)[i]

    def piece(self, token):
        return {1001: b" We", 1002: b" \xe6", 1003: b"\x97\xa5"}[token]

    def reset(self):
        pass

    def close(self):
        pass


def load():
    return lambda **options: Session(Tape(), **options), {"kind": "test"}


def zeros(n):
    return array("f", [0]) * n


class LiveHost(unittest.TestCase):
    def setUp(self):
        # Use the real ABC and result envelope when the optional host is available.
        if find_spec("RealtimeSTT") is None:
            api = SimpleNamespace(StreamingTranscriptionSession=object, TranscriptionResult=SimpleNamespace)
            self.enterContext(patch.dict(sys.modules, {"RealtimeSTT.transcription_engines": api}))
        from examples.realtimestt_live import VoxtralExecutor
        self.executor = VoxtralExecutor
        source = Path(__file__).resolve().parents[1]
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        (self.root / "scripts").mkdir()
        (self.root / ".venv/bin").mkdir(parents=True)
        (self.root / ".venv/bin/python").symlink_to(sys.executable)
        for name in ("scripts/env.sh", "scripts/dist-python.sh", "vox", "tests"):
            (self.root / name).symlink_to(source / name)
        program = self.root / "test worker.py"
        program.write_text("import sys\nfrom tests.test_live_host import load\n"
                           "from vox.live_worker import run\nrun(int(sys.argv[1]), load)\n")
        self.enterContext(patch.object(wire, "PROGRAM", program))
        self.enterContext(patch.dict(os.environ, VOX_DATA=str(self.root), VOX_RUN=str(self.root)))

    def test_before_eof_utf8_commit_drain_and_reset(self):
        events = []
        with self.executor(self.root, on_text=events.append) as engine:
            session = engine.create_streaming_session(language=None, use_prompt=True)
            self.assertEqual(session.accept_audio(zeros(8999), 16000), 8999)
            self.assertEqual(session.decode(), 0)
            self.assertFalse(events)
            session.accept_audio(zeros(1))
            self.assertEqual(session.decode(), 1)
            result = session.get_result()
            self.assertEqual((result.text, result.metadata["partial"]), ("We", " We"))
            session.accept_audio(zeros(2720))
            session.decode()
            result = session.get_result()
            self.assertEqual(result.metadata["committed"], "We")
            self.assertFalse(result.metadata["final"])
            self.assertEqual([e["kind"] for e in events], ["partial", "commit"])
            self.assertEqual(events[1]["audio_samples"], 10440)
            self.assertFalse(events[1]["draining"])
            result = session.finish()
            self.assertEqual(result.text, "We 日")
            self.assertEqual(result.metadata["stop_reason"], "eos")
            self.assertEqual(session.finish(), result)
            self.assertEqual(sum(e["kind"] == "final" for e in events), 1)
            self.assertTrue(all(e["id_ns"] <= e["sent_ns"] <= e["received_ns"] for e in events))
            session.reset()
            self.assertEqual(session.get_result().metadata["samples"], 0)
            session.accept_audio(zeros(9000))
            session.decode()
            session.cancel()
            self.assertEqual(session.finish().metadata["stop_reason"], "cancelled")
            self.assertEqual(session.get_result().text, "")  # drop provisional text
            session.close()
        self.assertEqual(engine.worker.process.returncode, 0)

    def test_one_lease_per_worker_and_no_stale_session(self):
        with self.executor(self.root) as engine:
            pid = engine.worker.process.pid
            with self.assertRaises(ValueError):
                engine.create_streaming_session(language="en")
            first = engine.create_streaming_session()
            with self.assertRaises(RuntimeError):
                engine.create_streaming_session()
            first.close()
            second = engine.create_streaming_session()
            first.close()
            with self.assertRaisesRegex(RuntimeError, "closed"):
                first.decode()
            self.assertEqual(second.finish().metadata["stop_reason"], "empty")
            self.assertEqual(engine.worker.process.pid, pid)
        engine.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            second.reset()

    def test_atomic_backpressure_invalid_inputs_and_early_eos(self):
        with self.executor(self.root) as engine:
            session = engine.create_streaming_session()
            for audio in ([], array("d", [1]), array("f", [float("nan")])):
                with self.assertRaises(ValueError):
                    session.accept_audio(audio)
            with self.assertRaises(ValueError):
                session.accept_audio(zeros(1), 8000)
            with self.assertRaises(BufferError):
                session.accept_audio(zeros(32001))
            session.accept_audio(zeros(32000))
            with self.assertRaises(BufferError):
                session.accept_audio(zeros(1))
            self.assertEqual(session.get_result().metadata["samples"], 32000)
            session.decode()
            self.assertGreater(session.finish().metadata["unconsumed_samples"], 0)

    def test_worker_failure_is_fatal_and_reaped(self):
        with self.executor(self.root) as engine:
            session = engine.create_streaming_session()
            session.accept_audio(array("f", [-1]) + zeros(8999))
            with self.assertRaisesRegex(RuntimeError, "device failed"):
                session.decode()
            self.assertIsNotNone(engine.worker.process.returncode)
            with self.assertRaisesRegex(RuntimeError, "closed"):
                session.reset()
            session.close()

    def test_reentrant_callback_and_sink_failure(self):
        def fail(_):
            with self.assertRaisesRegex(RuntimeError, "in use"):
                session.decode()
            raise LookupError("consumer failed")

        with self.executor(self.root, on_text=fail) as engine:
            session = engine.create_streaming_session()
            session.accept_audio(zeros(9000))
            with self.assertRaisesRegex(LookupError, "consumer failed"):
                session.decode()
            self.assertIsNotNone(engine.worker.process.returncode)

    def test_timeout_does_not_replay_or_leave_a_worker(self):
        with self.executor(self.root) as engine:
            session = engine.create_streaming_session()
            session.accept_audio(array("f", [-0.5]) + zeros(8999))
            engine.worker.sock.settimeout(0.05)
            with self.assertRaises(TimeoutError):
                session.decode()
            self.assertIsNotNone(engine.worker.process.returncode)

    def test_invalid_or_truncated_frame(self):
        for header, error in ((0, ValueError), (9, ValueError), (8, EOFError)):
            a, b = socket.socketpair()
            with a, b:
                a.sendall(wire.SIZE.pack(header) + b"short")
                a.shutdown(socket.SHUT_WR)
                with self.assertRaises(error):
                    wire._receive(b, 8)
