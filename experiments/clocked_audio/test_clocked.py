"""Model-free tests. --smoke adds one real-time pair with the real Client and a CPU stub."""

from bisect import bisect_left
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from importlib import util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

# Keep the script executable under -P without putting this checkout on the
# runtime import path, including when the independent producer uses spawn.
SCRIPT = Path(__file__).with_name("clocked.py").resolve()
spec = util.spec_from_file_location("clocked_audio_probe", SCRIPT)
c = sys.modules[spec.name] = util.module_from_spec(spec)
spec.loader.exec_module(c)

# Callback shape only (no text, latencies or token IDs), from audio.sass
# results/ordered4/paced/visits.jsonl. Used for protocol tests, NOT recognition.
SHAPE = """10p 12c 13p 14c 14p 17c 18p 25c 26p 27c 27p 34c 35p 37c 38p 39c 39p 43c
44p 45c 45p 47c 48p 54c 55p 56p 57p 59c 60p 66c 67p 68p 69p 70c 70p 73c 74p 75c 75p
80c 81p 82p 87c 88p 89c 89p 92c 93p 98c 99p 100c 100p 101c 101p 107c 108p 109p 113c
114p 118c 119p 122c 123p 126c 127p 128c 128p 132c 133p 134c 134p 137c 138p 140c 141p
143c 144p 148c 149p 150c 150p 155c 156p 157p 160c 161p 162c 162p 167c 168p 169c 169p
170c 170p 171c 171p 176c 177p 179c 180p 183c 184p 185c 185p 195c 196p 197p 198p 208c 208f""".split()


def smoke():
    import soundfile as sf
    from bench.live_replay import Client
    from vox import assets
    from vox.live import Layout, Session, STREAM_PAD, WORD

    class Backend:
        capture_ms, phases = 0, None
        closed = False

        def reset(self):
            self.windows = []

        def step(self, window, index):
            self.windows.append(sha256(window).digest())
            both = f"{index}c" in SHAPE
            if f"{index}p" in SHAPE:
                return 35 if both else 34
            return WORD if both and index != 208 else STREAM_PAD

        def piece(self, token):
            return {34: b"x", 35: b" x"}.get(token, b"")

        def audio_stats(self):
            return dict(kind="cpu-stub")

        def close(self):
            self.closed = True

    class Engine:
        layout = Layout()

        def __init__(self):
            self.proc = self
            self.backend = Backend()
            self.backend.reset()

        def create_streaming_session(self, **kwargs):
            return Session(self.backend, **kwargs)

        def batch_decode(self, sequences, **kwargs):
            return [b"".join(map(self.backend.piece, seq)).decode() for seq in sequences]

    c.require(assets.revision() == c.VOX, "use the pinned export")
    (path,) = (p for r, p in assets.cases("debug") if r["id"] == c.CLIP)
    c.require(c.file_hash(path) == c.FLAC, "wrong clip")
    engine = Engine()
    with closing(Client(engine, "burst")) as client:
        audio, rate = sf.read(path, dtype="float32")
        reference = c.signature(client.burst(audio))
        windows = engine.backend.windows
        c.require(reference != c.OUTPUT and rate == 16000 and len(windows) == 209, "stub contract")
        client.reuse("burst")
        c.require(reference == c.signature(client.burst(audio)), "reset drift")
        del audio
        for arm in c.ARMS:
            client.reuse("paced")
            r = c.paced(client, path, arm)
            c.require(
                c.signature(r) == reference and engine.backend.windows == windows, "changed input"
            )
            values = c.measure(dict(arm=arm, **c.timings(r)))
            print(
                "CPU stub only",
                arm,
                "packets",
                len(r["packets"]),
                "identical windows",
                len(windows),
                "dropped",
                r["dropped"],
                "ready-minus-due ms",
                c.describe(values["sender_jitter"]),
                flush=True,
            )
    c.require(engine.backend.closed and "torch" not in sys.modules, "unclosed client or model import")


def synthetic(pair=0, slot=0):
    """Arbitrary timestamps for reader mutation tests only; never stored outside a temporary directory."""
    arm = c.ORDER[pair][slot]
    ends = c.ends(arm)
    packets, ticks, events = [], [], []
    for end in ends:
        due = end * c.NS
        packets.append([end, due, due + 50_000, due + 100_000, due + 200_000])
    eof = packets[-1][-1] + 100_000
    for i in range(209):
        end = 9000 if not i else 10440 + (i - 1) * 1280
        drain = end > c.SAMPLES
        if drain:
            stamp = [None] * 4
            begin = max(eof, ticks[-1][-1]) + 100_000
        else:
            _, due, _, ready, deq = packets[bisect_left(ends, end)]
            stamp = [end * c.NS, due, ready, deq]
            begin = deq + 100_000
        host = begin + 7_500_000 + 1000 * pair
        ticks.append([i, end, drain, *stamp, begin, host, host + 50_000])
    for key in SHAPE:
        idx = int(key[:-1])
        kind = dict(c="commit", p="partial", f="final")[key[-1]]
        tick = ticks[idx]
        received = tick[-1 if idx == 208 else -2] + 1_000 + len(events)
        events.append([idx, kind, True, tick[2], min(tick[1], c.SAMPLES), tick[-2], received])
    return dict(
        arm=arm,
        pair=pair,
        slot=slot,
        output=c.OUTPUT,
        graph=c.GRAPH,
        origin_offset_ns=20_000_000_000 * (pair * 2 + slot),
        packets=packets,
        ticks=ticks,
        events=events,
        eof_ns=eof,
        final_ns=ticks[-1][-1] + 100_000,
        high_water=9280 if arm == "normal" else 9160,
        total=c.SAMPLES,
        sent=c.SAMPLES,
        dropped=0,
        receiver_sha256=c.PCM,
    )


class TestClocked(unittest.TestCase):
    def test_phase_and_metrics(self):
        self.assertEqual([row[0] for row in c.ORDER].count("normal"), 3)
        self.assertEqual((len(c.ends("normal")), len(c.ends("aligned"))), (796, 797))
        self.assertEqual(c.ends("aligned")[-2:], [254600, 254720])
        for slot, wait in enumerate((7_500_000, 0)):
            m = c.measure(synthetic(0, slot))
            self.assertEqual(m["packet_rounding"], [wait] * 191)
            self.assertEqual(m["scheduled_to_id"], [wait + 7_800_000] * 191)
            for required, packet, ready in zip(
                m["required_to_commit"], m["packet_due_to_commit"], m["ready_to_commit"], strict=True
            ):
                self.assertEqual(required - packet, wait)
                self.assertEqual(packet - ready, 100_000)
        self.assertFalse(c.deadlines([15_000_000])["p99_lt_15ms"])
        self.assertEqual(c.deadlines([80_000_000])["under_80ms"], 0)
        self.assertEqual(c.quantile(list(range(191)), 99), 189)

    def test_negative_controls(self):
        row = synthetic()
        for group, idx, field, value in [
            ("packets", 0, 0, 200),
            ("packets", 0, 2, 19_999_999),
            ("packets", 5, 3, 0),
            ("ticks", 1, 3, 660_000_000),
            ("ticks", 1, 4, 652_500_000),
            ("ticks", 3, 5, 1),
            ("ticks", 1, -1, 700_000_000),
            ("ticks", 192, 7, row["eof_ns"] - 1),
            ("events", 0, 1, "commit"),
            ("events", 1, 4, 0),
            ("events", 6, 6, 1),
            ("events", -1, 6, row["ticks"][-1][-1] - 1),
        ]:
            bad = deepcopy(row)
            bad[group][idx][field] = value
            with self.subTest(group=group, idx=idx, field=field), self.assertRaises(ValueError):
                c.measure(bad)
        for change in (
            dict(arm="aligned"),
            dict(dropped=1),
            dict(receiver_sha256="0" * 64),
            dict(packets=row["packets"][:-1]),
            dict(events=row["events"][:-1]),
        ):
            with self.assertRaises(ValueError):
                c.measure({**row, **change})

    def test_cli_roundtrip(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            c.write(out / "plan.json", c.plan("a" * 64, "b" * 64, "c" * 64))
            c.write(out / "warmup.json", [dict(output=c.OUTPUT, graph=c.GRAPH)] * 2)
            rows = [c.compact(synthetic(i, j)) for i in range(6) for j in range(2)]
            log = out / "visits.jsonl"
            log.write_text("\n".join(rows) + "\n")
            report = c.summarize(out)
            c.write(out / "summary.json", report)
            cli = [sys.executable, "-BuP", str(SCRIPT), "--check", "--out", temp]
            self.assertEqual(report, json.loads(subprocess.check_output(cli)))
            effect = report["effects"]["scheduled_to_id"]["p99"]
            self.assertEqual(effect, dict(saving_ms=7.5, paired_95_ms=[7.5, 7.5]))
            self.assertTrue(report["pooled"]["aligned"]["all_visits_p99_lt_15ms"])
            self.assertFalse(report["pooled"]["normal"]["p99_lt_15ms"])
            for field, key in [("output", "ids_sha256"), ("graph", "decoder_device")]:
                bad = json.loads(rows[0])
                bad[field][key] = 0
                log.write_text("\n".join([c.compact(bad), *rows[1:]]) + "\n")
                with self.assertRaises(ValueError):
                    c.summarize(out)
            bad = json.loads(rows[0])
            bad["packets"][0][2] += 1  # Plausible time, unchanged metrics, different raw file.
            log.write_text("\n".join([c.compact(bad), *rows[1:]]) + "\n")
            self.assertNotEqual(subprocess.run(cli, capture_output=True).returncode, 0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:
        smoke()
    else:
        unittest.main()
