"""Prepare or audit the frozen live speech inputs. Stdlib only; no model or ASR."""

import argparse
from array import array
import csv
from decimal import Decimal, InvalidOperation
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
from urllib.request import Request, urlopen
import wave
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from bench.metrics import normalize
from vox.assets import ROOT

RATE = 16_000
MANIFEST = ROOT / "manifests/live-corpus.json"
MANIFEST_SHA256 = "2255cc1ddbc8a3faf8b0f5f8fb8bfadec988fa526d0e41f400dc45f69428ec79"
GROUPS = ("accented", "meeting", "development")


def _require_hash(data, expected, name):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {name}")


def frozen():
    data = MANIFEST.read_bytes()
    _require_hash(data, MANIFEST_SHA256, MANIFEST.name)
    return json.loads(data)


def _fetch(url, sha256, limit, *, source_bytes=None):
    # AMI: an exact prefix, not the entire meeting or an ignored Range request.
    headers = {} if source_bytes is None else {"Range": f"bytes=0-{limit - 1}"}
    with urlopen(Request(url, headers=headers), timeout=120) as response:
        if source_bytes is not None and (
            response.status != 206
            or response.headers.get("Content-Range") != f"bytes 0-{limit - 1}/{source_bytes}"
        ):
            raise ValueError(f"expected exact byte range: {url}")
        data = response.read(limit + 1)
    if len(data) > limit or (source_bytes is not None and len(data) != limit):
        raise ValueError(f"unexpected length: {url}")
    _require_hash(data, sha256, url)
    return data


def _verify_speakers(spec):
    # Match the publisher's segment IDs, not a guess from recording dates or topic.
    ab = spec["alignbench"]
    attr = _fetch(ab["base"] + "attribution.csv", ab["attribution_sha256"], 100_000)
    segments = {
        r["clip_id"]: r["source_segment_ids"]
        for r in csv.DictReader(io.StringIO(attr.decode()))
        if r["corpus"] == "VoxPopuli (accented English)" and r["corpus_license"] == "CC0-1.0"
    }
    vp = spec["voxpopuli"]
    compressed = _fetch(vp["metadata_url"], vp["metadata_sha256"], 2_000_000)
    speakers = {
        r["session_id"] + "-" + r["id_"]: ("voxpopuli:" + r["speaker_id"], r["accent"])
        for r in csv.DictReader(io.StringIO(gzip.decompress(compressed).decode()), delimiter="|")
        if r["split"] == "test" and r["is_gold_transcript"] == "True"
    }
    rows = [r for r in spec["clips"] if r["group"] == "accented"]
    if segments != {r["id"]: r["source_segment_id"] for r in rows} or any(
        speakers.get(r["source_segment_id"]) != (r["speaker"], r["accent"]) for r in rows
    ):
        raise ValueError("VoxPopuli test speaker/segment mismatch")
    data = _fetch(ab["base"] + "checksums.sha256", ab["checksums_sha256"], 100_000)
    published = {
        name: digest for digest, name in (line.split() for line in data.decode().splitlines())
    }
    files = {
        "audio.wav": "wav_sha256",
        "alignment.txt": "alignment_sha256",
        "transcript.txt": "transcript_sha256",
    }
    for row in rows:
        for name, key in files.items():
            path = f"clips/{row['id']}/{name}"
            if published.get(path) != row[key]:
                raise ValueError(f"AlignBench publisher checksum mismatch: {path}")


def _reference(intervals, samples, *, prefix=False):
    """One upstream lexical item per end; never repair, sort or split boundaries."""
    words = []
    previous = 0
    for start, end, word in intervals:
        try:
            start, end = Decimal(start), Decimal(end)
        except (InvalidOperation, TypeError) as exc:
            raise ValueError("missing or malformed word time") from exc
        if not start.is_finite() or not end.is_finite() or start < 0:
            raise ValueError("invalid word time")
        a, b = round(start * RATE), round(end * RATE)
        if not a < b or not word or len(word.split()) != 1 or not normalize(word):
            raise ValueError("invalid lexical interval")
        if prefix and a >= samples + RATE // 10:
            continue
        if b <= previous or b > samples - (RATE // 10 if prefix else 0):
            raise ValueError("unordered word ends or word at cut/outside PCM")
        words.append({"word": word, "end_sample": b})
        previous = b
    if not words:
        raise ValueError("no timed words")
    return (json.dumps(words, ensure_ascii=False, indent=2) + "\n").encode()


def _accented(row, base):
    url = base + "clips/" + row["id"] + "/"
    alignment = _fetch(url + "alignment.txt", row["alignment_sha256"], 100_000)
    transcript = _fetch(url + "transcript.txt", row["transcript_sha256"], 100_000)
    intervals = [line.split("\t") for line in alignment.decode().splitlines()]
    if [word for _, _, word in intervals] != transcript.decode().split():
        raise ValueError("alignment disagrees with verbatim transcript")
    audio = _fetch(url + "audio.wav", row["wav_sha256"], 1_000_000)
    return audio, _reference(intervals, row["samples"])


def _meeting_reference(row, archive):
    meeting = row["meeting"]
    metadata = ET.fromstring(archive.read("corpusResources/meetings.xml"))
    speakers = metadata.findall(f"meeting[@observation='{meeting}']/speaker")
    channel = [(s.get("nxt_agent"), int(s.get("channel")), s.get("global_name")) for s in speakers]
    if (row["agent"], row["channel"], row["speaker"].removeprefix("ami:")) not in channel or sorted(
        s[2] for s in channel
    ) != row["participants"]:
        raise ValueError("AMI speaker/channel mismatch")
    root = ET.fromstring(archive.read(f"words/{meeting}.{row['agent']}.words.xml"))
    intervals = (
        (w.get("starttime"), w.get("endtime"), w.text)
        for w in root.findall("w")
        if w.get("punc") != "true"
    )
    return _reference(intervals, row["samples"], prefix=True)


def _meeting_audio(row):
    size = 44 + 2 * row["samples"]
    data = _fetch(row["url"], row["prefix_sha256"], size, source_bytes=row["source_bytes"])
    # Both frozen sources are 44-byte linear PCM WAV headers. Change only the
    # RIFF and data lengths; no leading trim, downmix, resampling or gain.
    if data[:4] != b"RIFF" or data[8:16] != b"WAVEfmt " or data[36:40] != b"data":
        raise ValueError("unexpected AMI WAV layout")
    return (
        data[:4]
        + struct.pack("<I", size - 8)
        + data[8:40]
        + struct.pack("<I", size - 44)
        + data[44:]
    )


def pcm_digest(audio, samples):
    """SHA-256 of the mono float32 LE client input, independently of WAV headers."""
    digest = hashlib.sha256()
    with wave.open(io.BytesIO(audio)) as wav:
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth(), wav.getnframes()) != (
            1,
            RATE,
            2,
            samples,
        ):
            raise ValueError("expected exact mono PCM16 16 kHz frame count")
        frames = 0
        while buf := wav.readframes(262_144):
            shorts = array("h", buf)
            if sys.byteorder != "little":
                shorts.byteswap()
            values = array("f", (v / 32768 for v in shorts))
            if sys.byteorder != "little":
                values.byteswap()
            digest.update(values)
            frames += len(shorts)
        if frames != samples:
            raise ValueError("truncated WAV")
    return digest.hexdigest()


def verify(row, audio, reference):
    _require_hash(audio, row["wav_sha256"], row["file"])
    _require_hash(reference, row["reference_sha256"], row["reference"])
    if pcm_digest(audio, row["samples"]) != row["pcm_f32le_sha256"]:
        raise ValueError(f"client PCM mismatch: {row['id']}")
    ends = [entry["end_sample"] for entry in json.loads(reference)]
    if (
        len(ends) != row["words"]
        or not ends
        or (ends[0], ends[-1]) != (row["first_end_sample"], row["last_end_sample"])
        or ends[-1] > row["samples"]
        or any(type(b) is not int or a >= b for a, b in zip([0] + ends, ends))
    ):
        raise ValueError(f"reference end/count mismatch: {row['id']}")


def corpus(directory, *, prepare=False, group=None):
    spec = frozen()
    rows = [r for r in spec["clips"] if group is None or r["group"] == group]
    if not rows:
        raise ValueError("unknown corpus group")
    directory = Path(directory)
    if prepare:
        directory.mkdir(parents=True, exist_ok=True)
    checked_speakers = False
    archive = None
    for row in rows:
        wav, ref = directory / row["file"], directory / row["reference"]
        if not prepare or wav.exists() or ref.exists():
            # Never fix or overwrite partial or corrupt evidence.
            verify(row, wav.read_bytes(), ref.read_bytes())
            continue
        if row["group"] == "accented":
            if not checked_speakers:
                _verify_speakers(spec)
                checked_speakers = True
            audio, reference = _accented(row, spec["alignbench"]["base"])
        else:
            if archive is None:
                ami = spec["ami"]
                archive = _fetch(ami["annotations_url"], ami["annotations_sha256"], 23_000_000)
            with ZipFile(io.BytesIO(archive)) as z:
                reference = _meeting_reference(row, z)
            audio = _meeting_audio(row)
        verify(row, audio, reference)
        for path, data in ((wav, audio), (ref, reference)):
            with path.open("xb") as f:
                f.write(data)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument(
        "--prepare", metavar="DIR", type=Path, help="download missing public pairs"
    )
    command.add_argument("--check", metavar="DIR", type=Path, help="verify prepared pairs offline")
    parser.add_argument("--group", choices=GROUPS, help="default: all, including development")
    args = parser.parse_args()
    clips = corpus(args.prepare or args.check, prepare=args.prepare is not None, group=args.group)
    print("manifest SHA-256", MANIFEST_SHA256)
    for group in GROUPS:
        selected = [r for r in clips if r["group"] == group]
        if selected:
            seconds = sum(r["samples"] for r in selected) / RATE
            words = sum(r["words"] for r in selected)
            print(f"{group}: clips={len(selected)}, seconds={seconds}, timed lexical items={words}")
