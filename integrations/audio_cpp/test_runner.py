"""Offline transport and artifact guards. The child is a fixture, not an ASR model."""

from array import array
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from integrations.audio_cpp import build, run


CHILD = r'''
from hashlib import sha256
import sys
assert not sys.stdout.isatty()
print("audio_input=stdin format=f32le rate=16000 channels=1", flush=True)
head = sys.stdin.buffer.read(1280)
print("partial_text= café", flush=True)
body = head + sys.stdin.buffer.read()
print(sha256(body).hexdigest(), file=sys.stderr)
print("partial_text= = ❤ ", flush=True)
print("family=voxtral_realtime\ntask=asr\nmode=streaming\ntext_output= café = ❤ ")
'''


def packets(samples=1921, *, paced=True, dropped=0, early=False):
    pcm = array("f", [0.75]) * samples
    origin = run.now()
    yield "start", origin, samples
    for pos in range(0, samples, run.PACKET):
        data = pcm[pos:pos + run.PACKET]
        due = ready = None
        if paced:
            due = origin + (pos + len(data)) * 62500
            time.sleep(max(0, (due - run.now()) / 1e9))
            ready = due - 1 if early else run.now()
        yield "pcm", pos, due, ready, data
    yield "end", samples, samples - dropped, dropped, sha256(pcm).hexdigest()


class Fixtures(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def drive(self, seq, *, clock="paced", tail="layout", child=CHILD, timeout=5):
        self.r = {"clock": clock, "tail": tail}
        run.drive(self.out, [sys.executable, "-B", "-X", "utf8", "-c", child], nullcontext(seq), self.r, timeout)
        return self.r

    def test_receipts_before_eof_and_explicit_padding(self):
        # This tests concurrent pipe drainage, not a 120 ms OS scheduling bound.
        # Let the fixture withhold only its EOF sentinel (not PCM) until the
        # reader timestamps the second stdout line. A read-until-EOF transport
        # still fails. The actual paced benchmark never gets this feedback.
        main = threading.current_thread()
        received = threading.Event()
        stamp = run.now
        observed = []

        def observe():
            t = stamp()
            if threading.current_thread() is not main:
                observed.append(t)
                if len(observed) == 2:
                    received.set()
            return t

        def through_partial():
            for message in packets():
                if message[0] == 'end':
                    self.assertTrue(received.wait(3), 'no partial received with input still open')
                yield message

        with patch.object(run, 'now', observe):
            row = self.drive(through_partial())
        self.assertEqual(observed[1], row['deltas'][0]['received_ns'])
        self.assertEqual(row["final_text"], " café = ❤ ")
        self.assertEqual(row["deltas"][0]["text"], " café")
        self.assertLess(row["deltas"][0]["received_ns"], row["real_eof_ns"])
        self.assertEqual(row["line_ns"][-1], row["final_ns"])
        self.assertEqual(row["packets"][-1]["end_sample"], 1921)
        self.assertEqual(row["pad_samples"], 639 + 21760)
        self.assertEqual((self.out / "stderr.log").read_text().strip(), row["wire_f32le_sha256"])
        self.assertNotIn("measured", row)

    def test_late_end_sentinel_cannot_move_scheduled_eof(self):
        # The first line of text is after the true 20 ms acoustic end but
        # before an artificially late end marker. That is *not* a live win.
        lines = [run.READY, b'partial_text=hi\n', *run.SUMMARY, b'text_output=hi\n']
        row = dict(clock='paced', origin_ns=0, launch_ns=0, ready_ns=1, samples=320,
                   real_eof_ns=40_000_000, close_begin_ns=41_000_000,
                   line_ns=[1, 24_000_000, 42_000_000, 43_000_000, 44_000_000, 45_000_000],
                   packets=[dict(ready_ns=20_000_000, due_ns=20_000_000)])
        run.parse(lines, row)
        self.assertFalse(row['visible_before_scheduled_end'])
        self.assertEqual(row['ms']['final_after_scheduled_end'], 25)
        self.assertEqual(row['ms']['final_after_real_eof'], 5)

    def test_native_upload_is_unpaced_and_unpadded(self):
        row = self.drive(packets(9999, paced=False), clock="upload", tail="native")
        self.assertEqual(row["pad_samples"], 0)
        self.assertEqual((self.out / "stderr.log").read_text().strip(), row["pcm_f32le_sha256"])
        self.assertIn("upload_to_final_rtf", row)
        self.assertNotIn("sender_jitter", row["ms"])

    def test_timeout(self):
        with self.assertRaises(TimeoutError):
            self.drive(packets(), child="import time; time.sleep(5)", timeout=0.2)
        self.assertTrue(self.r["timed_out"])

    def test_wrong_header(self):
        with self.assertRaisesRegex(RuntimeError, "header"):
            self.drive(packets(), child=CHILD.replace("f32le", "s16le"))

    def test_nonzero_exit_with_valid_text(self):
        with self.assertRaisesRegex(RuntimeError, "exit 8"):
            self.drive(packets(1, paced=False), clock="upload", child=CHILD + "\nsys.exit(8)")

    def test_invalid_pcm_or_clock(self):
        with (self.out / "sink").open("wb") as sink:
            for seq, clock in [(packets(1, early=True), "paced"), (packets(1, paced=False, dropped=1), "upload"),
                               (iter([("start", 0, 1), ("pcm", 0, None, None, array("f", [float("nan")]))]), "upload")]:
                with self.assertRaises((ValueError, RuntimeError)):
                    run.feed(sink.fileno(), seq, {"tail": "layout", "clock": clock})

    def test_truncation_snapshot_mismatch_and_multiline(self):
        good = [run.READY, b"partial_text=hi\n", *run.SUMMARY, b"text_output=hi\n"]
        for lines in (good[:-1], good + good[-1:], good[:-1] + [b"text_output=no\n"],
                      [run.READY, b"partial_text_snapshot=hi\n", *good[2:]],
                      [*good[:2], b"unescaped\n", *good[2:]]):
            with self.assertRaises(ValueError):
                run.parse(lines, {"line_ns": [1] * len(lines), "close_begin_ns": 0, "origin_ns": 0})

    def test_engine_counts_not_delta_count(self):
        log = self.out / "engine.log"
        measured = {"text_decoder.decode_cache_steps": 8192, "text_decoder.stream.begin.prompt_tokens": 39,
                    "text_decoder.stream.begin.audio_tokens": 39, "session.stream.steps_processed": 11,
                    "text_decoder.stream.steps": 10}
        raw = "".join(f"[TIMING ts=00:00:00] voxtral_realtime.{k} {v}\n" for k, v in measured.items())
        log.write_text(raw)
        self.assertEqual(run.counters(log, 23040), measured)
        with self.assertRaises(ValueError):
            run.counters(log, 23040 + 1280)
        for bad in (raw * 2, "", raw.replace("8192", "1024"), raw.replace("steps 10", "steps 11")):
            log.write_text(bad)
            with self.assertRaises(ValueError):
                run.counters(log, 23040)

    def test_stale_binary_and_hidden_fallback_rejected(self):
        cli, model = self.out / build.CLI, self.out / build.GGUF
        cli.parent.mkdir(parents=True)
        cli.write_bytes(b"fixture-not-executable")
        model.write_bytes(b"fixture-not-model")
        meta = dict(status="BUILT", source=build.PIN["revision"], model_revision=build.REV,
                    manifest_sha256=build.digest(build.MANIFEST), input_sha256=build.FILES,
                    verified_bf16_tensors=1, sha256={build.CLI: build.digest(cli), build.GGUF: build.digest(model)})
        (self.out / "build.json").write_text(json.dumps(meta))
        with patch.object(run, "gpu", return_value={"name": "fixture"}), patch.object(
            run.subprocess, "check_output", return_value=b'{"devices":[{"backend":"cpu"}]}'
        ) as inventory:
            with self.assertRaisesRegex(RuntimeError, "CUDA device"):
                run.preflight(self.out, {})
            cli.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "changed CLI"):
                run.preflight(self.out, {})
            inventory.assert_called_once()

    def test_gguf_contents_not_a_type_flag(self):
        def text(data):
            return struct.pack("<Q", len(data)) + data

        src, dst = self.out / "source", self.out / "model"
        weights = b"123456789012"
        meta = {"long.name": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}}
        src.write_bytes(text(json.dumps(meta).encode()) + weights)
        header = struct.pack("<4sIQQ", b"GGUF", 3, 1, 4) + text(b"other") + struct.pack("<II", 4, 1)
        header += text(b"audiocpp.tensor_names") + struct.pack("<IIQ", 9, 8, 1) + text(b"long.name")
        header += text(b"audiocpp.tensor_ranks") + struct.pack("<IIQI", 9, 5, 1, 2)
        header += text(b"audiocpp.tensor_shapes") + struct.pack("<IIQQQ", 9, 11, 2, 2, 3)
        for typ, payload in [(30, weights), (1, weights), (30, weights[:-1]), (30, weights[::-1])]:
            data = header + text(b"short") + struct.pack("<IQQIQ", 2, 3, 2, typ, 0)
            dst.write_bytes(data + bytes(-len(data) % 32) + payload)
            if typ == 30 and payload == weights:
                self.assertEqual(build.verify_tensors(src, dst), 1)
            else:
                with self.assertRaises(ValueError):
                    build.verify_tensors(src, dst)


if __name__ == "__main__":
    unittest.main()
