"""Offline tests only. The matched CI inputs are synthetic, never benchmark data."""

from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import wave
from zipfile import ZipFile

from bench import live_corpus as live


def sha(data):
    return hashlib.sha256(data).hexdigest()


def wav(samples, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, rate, len(samples), "NONE", "not compressed"))
        f.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class LiveCorpusTest(unittest.TestCase):
    def test_frozen_speakers_groups_and_durations(self):
        rows = live.frozen()["clips"]
        self.assertEqual(
            Counter(r["group"] for r in rows), dict(accented=27, meeting=1, development=1)
        )
        for field in ("id", "speaker", "file", "reference", "pcm_f32le_sha256"):
            self.assertEqual(len(set(r[field] for r in rows)), len(rows))
        for r in rows:
            self.assertEqual(r["file"], r["id"] + ".wav")
            self.assertEqual(r["reference"], r["id"] + ".json")
            self.assertTrue(0 < r["first_end_sample"] < r["last_end_sample"] <= r["samples"])
            self.assertEqual(r["split"] == "development", r["group"] == "development")
        short = [r for r in rows if r["group"] == "accented"]
        self.assertEqual(len({r["source_segment_id"] for r in short}), 27)
        self.assertEqual(sum(r["words"] for r in short), 1001)
        self.assertEqual(sum(r["samples"] for r in short), 6547660)
        self.assertTrue(all(r["samples"] <= 30 * live.RATE for r in short))
        held, dev = [r for r in rows if r["group"] != "accented"]
        self.assertTrue(set(held["participants"]).isdisjoint(dev["participants"]))
        for r in (held, dev):
            self.assertEqual(r["samples"], live.RATE * 900)
        self.assertEqual((held["words"], dev["words"]), (1341, 1464))

    def test_original_lexical_spans_not_split_or_filled(self):
        data = live._reference(
            [("0", "0.10003125", "X_M_L_"), ("0.3", "0.40009375", "1,300!")], 8000
        )
        self.assertEqual(
            json.loads(data),
            [
                {"word": "X_M_L_", "end_sample": 1600},
                {"word": "1,300!", "end_sample": 6402},
            ],
        )
        for bad in [
            [],
            [(0, 0, "x")],
            [(1, 2, "x")],
            [(0, 1, "two tokens")],
            [(0, 1, "...")],
            [("-0.000001", 1, "x")],
            [(0, None, "x")],
            [(0, "NaN", "x")],
            [(0, 1, "x"), (0, 1, "y")],
            [(0, 1, "x"), (0, "0.7", "y")],
        ]:
            with self.subTest(intervals=bad), self.assertRaises(ValueError):
                live._reference(bad, live.RATE)
        with self.assertRaises(ValueError):
            live._reference([("0.5", "1.1", "cut")], live.RATE, prefix=True)

    def test_ami_channel_and_prefix(self):
        archive = io.BytesIO()
        with ZipFile(archive, "w") as z:
            z.writestr(
                "corpusResources/meetings.xml",
                '<root><meeting observation="session">'
                '<speaker nxt_agent="A" channel="2" global_name="person"/></meeting></root>',
            )
            z.writestr(
                "words/session.A.words.xml",
                '<root><w starttime="0.1" endtime="0.6">Uh-huh</w>'
                '<w punc="true">.</w><vocalsound type="laugh"/>'
                '<w starttime="1.3" endtime="2">Later</w></root>',
            )
        row = dict(
            meeting="session",
            agent="A",
            channel=2,
            speaker="ami:person",
            participants=["person"],
            samples=live.RATE,
        )
        with ZipFile(archive) as z:
            self.assertEqual(
                json.loads(live._meeting_reference(row, z)),
                [{"word": "Uh-huh", "end_sample": 9600}],
            )
            with self.assertRaisesRegex(ValueError, "speaker/channel"):
                live._meeting_reference(dict(row, channel=0), z)

    def test_exact_range_and_unchanged_signed_samples(self):
        samples = [-32768, -1, 0, 1, 32767]
        source = wav(samples + [123])
        prefix = source[:-2]
        row = dict(
            url="https://example.invalid/a",
            prefix_sha256=sha(prefix),
            samples=len(samples),
            source_bytes=len(source),
        )
        for status, header in [
            (200, "bytes 0-53/56"),
            (206, "bytes 0-53/58"),
            (206, "bytes 0-53/56"),
        ]:
            response = io.BytesIO(prefix)
            response.status = status
            response.headers = {"Content-Range": header}
            with patch.object(live, "urlopen", return_value=response) as get:
                if status != 206 or header != "bytes 0-53/56":
                    with self.assertRaises(ValueError):
                        live._meeting_audio(row)
                else:
                    self.assertEqual(live._meeting_audio(row), wav(samples))
                    self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=0-53")
        packed = struct.pack("<5f", -1, -1 / 32768, 0, 1 / 32768, 32767 / 32768)
        self.assertEqual(live.pcm_digest(wav(samples), 5), sha(packed))
        for data in (wav(samples, 8000), wav(samples)[:-2], wav(samples[:-1])):
            with self.assertRaises(ValueError):
                live.pcm_digest(data, 5)

    def test_preparation_offline_check_and_refusal_to_overwrite(self):
        base = "https://example.invalid/"
        url = base + "clips/example/"
        attr = (
            b"clip_id,source_segment_ids,corpus,corpus_license\n"
            b"example,day-segment,VoxPopuli (accented English),CC0-1.0\n"
        )
        meta = gzip.compress(
            b"session_id|id_|speaker_id|accent|split|is_gold_transcript\n"
            b"day|segment|77|en_fr|test|True\n"
        )
        alignment, text = b"0\t0.000125\tYes.\n", b"Yes.\n"
        audio, reference = wav([1, 2]), live._reference([("0", "0.000125", "Yes.")], 2)
        row = dict(
            id="example",
            group="accented",
            source_segment_id="day-segment",
            speaker="voxpopuli:77",
            accent="en_fr",
            file="example.wav",
            reference="example.json",
            words=1,
            samples=2,
            first_end_sample=2,
            last_end_sample=2,
            alignment_sha256=sha(alignment),
            transcript_sha256=sha(text),
            wav_sha256=sha(audio),
            reference_sha256=sha(reference),
            pcm_f32le_sha256=live.pcm_digest(audio, 2),
        )
        assets = {"alignment.txt": alignment, "transcript.txt": text, "audio.wav": audio}
        sums = "".join(
            f"{sha(data)}  clips/example/{name}\n" for name, data in assets.items()
        ).encode()
        spec = dict(
            clips=[row],
            alignbench=dict(base=base, attribution_sha256=sha(attr), checksums_sha256=sha(sums)),
            voxpopuli=dict(metadata_url=base + "meta", metadata_sha256=sha(meta)),
        )
        files = {
            base + "attribution.csv": attr,
            base + "meta": meta,
            base + "checksums.sha256": sums,
        }
        files.update({url + name: data for name, data in assets.items()})

        def respond(request, timeout):
            return io.BytesIO(files[request.full_url])

        with TemporaryDirectory() as root, patch.object(live, "frozen", return_value=spec):
            with patch.object(live, "urlopen", side_effect=respond):
                with self.assertRaisesRegex(ValueError, "speaker/segment"):
                    live._verify_speakers(dict(spec, clips=[dict(row, speaker="voxpopuli:0")]))
                with self.assertRaisesRegex(ValueError, "publisher checksum"):
                    live._verify_speakers(dict(spec, clips=[dict(row, alignment_sha256="0" * 64)]))
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    live._fetch(url + "audio.wav", "0" * 64, 1024)
                self.assertEqual(live.corpus(root, prepare=True), [row])
                with self.assertRaisesRegex(ValueError, "client PCM"):
                    live.verify(dict(row, pcm_f32le_sha256="0" * 64), audio, reference)
                with self.assertRaisesRegex(ValueError, "reference end/count"):
                    live.verify(dict(row, last_end_sample=1), audio, reference)
            with patch.object(live, "urlopen", side_effect=AssertionError("network")):
                self.assertEqual(live.corpus(root), [row])
                self.assertEqual(live.corpus(root, prepare=True), [row])
                ref = Path(root) / row["reference"]
                ref.write_bytes(b"[]")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    live.corpus(root, prepare=True)
                self.assertEqual(ref.read_bytes(), b"[]")
                ref.unlink()
                with self.assertRaises(FileNotFoundError):
                    live.corpus(root, prepare=True)
