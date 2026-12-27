"""Freeze, verify or unpack the independent file cohort. No model or CUDA imports."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import tarfile

from vox.assets import DATA, ROOT, digest, fetch, load, save

DESIGN = load(ROOT / "manifests/file-retest.json")
LIST = ROOT / "manifests/retest-audio.json"
PRIMARY = load(ROOT / "manifests/audio.json")
RATE = 16000
SOURCE = DESIGN["source"]
LAYOUT = re.compile(r"LibriSpeech/dev-other/([0-9]+)/([0-9]+)/(\1-\2(?:-[0-9]{4}\.flac|\.trans\.txt))")


def rank(key):
    tag = f"{DESIGN['audio_seed']}/{key}".encode("ascii")
    return hashlib.sha256(tag).digest(), key


def frames(header):
    if (
        len(header) != 42
        or header[:4] != b"fLaC"
        or header[4] & 0x7F
        or int.from_bytes(header[5:8]) != 34
    ):
        raise ValueError("invalid STREAMINFO")
    field = int.from_bytes(header[18:26])
    if (field >> 44, (field >> 41) & 7, (field >> 36) & 31) != (RATE, 0, 15):
        raise ValueError("expected mono 16 kHz 16-bit FLAC")
    n = field & ((1 << 36) - 1)
    if not n:
        raise ValueError("unknown number of audio samples")
    return n


def members(file):
    with tarfile.open(file, "r|gz") as archive:
        for item in archive:
            name = LAYOUT.fullmatch(item.name)
            if not name or not item.isfile():
                continue
            if not 0 < item.size < 8 << 20:
                raise ValueError("bad member length")
            with archive.extractfile(item) as reader:
                yield name[3], reader


def disjoint(rows):
    old = {x["speaker"] for x in PRIMARY["clips"]}
    speakers = {x["speaker"] for x in rows}
    if len(rows) != DESIGN["speakers"] or len(speakers) != len(rows) or not old.isdisjoint(speakers):
        raise ValueError("cohort overlaps or missing speakers")
    for x in rows:
        uid = x["id"]
        if (
            not re.fullmatch("[0-9]+-[0-9]+-[0-9]{4}", uid)
            or uid.split("-")[0] != x["speaker"]
            or x["file"] != f"{SOURCE}/{uid}.flac"
            or x["split"] != "validation"
            or x["source"] != SOURCE
            or not 0 < x["samples"] <= DESIGN["max_samples"]
            or x["duration_s"] != x["samples"] / RATE
            or not x["text"]
            or not re.fullmatch("[a-f0-9]{64}", x["sha256"])
        ):
            raise ValueError("invalid public clip record")


def choose(lengths):
    old = {x["speaker"] for x in PRIMARY["clips"]}
    by = defaultdict(list)
    for uid, n in lengths.items():
        speaker = uid.split("-")[0]
        if speaker not in old and 0 < n <= DESIGN["max_samples"]:
            by[speaker].append(uid)
    speakers = sorted(by, key=rank)[: DESIGN["speakers"]]
    if len(speakers) != DESIGN["speakers"]:
        raise ValueError("insufficient disjoint speakers")
    return [min(by[s], key=rank) for s in speakers]


def create(file):
    if LIST.exists():
        raise FileExistsError("the manifest is already frozen")
    if file.stat().st_size != DESIGN["archive_bytes"]:
        raise ValueError("archive length")
    with file.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != DESIGN["archive_md5"]:
            raise ValueError("archive differs from published digest")
    lengths = {name[:-5]: frames(f.read(42)) for name, f in members(file) if name.endswith(".flac")}
    selected = choose(lengths)
    checksums = {}
    text = {}
    for name, f in members(file):
        if name.endswith(".flac") and name[:-5] in selected:
            checksums[name[:-5]] = hashlib.sha256(f.read()).hexdigest()
        elif name.endswith(".trans.txt"):
            for line in f.read().decode("utf-8").splitlines():
                uid, value = line.split(" ", 1)
                if uid in selected:
                    if uid in text:
                        raise ValueError("duplicate reference")
                    text[uid] = value
    rows = [
        dict(
            id=uid,
            split="validation",
            source=SOURCE,
            speaker=uid.split("-")[0],
            file=f"{SOURCE}/{uid}.flac",
            samples=lengths[uid],
            duration_s=lengths[uid] / RATE,
            sha256=checksums[uid],
            text=text[uid],
            license="CC-BY-4.0",
        )
        for uid in selected
    ]
    disjoint(rows)
    save(
        LIST,
        dict(
            schema="vx.file-retest.audio.1",
            protocol_sha256=digest(ROOT / "manifests/file-retest.json"),
            archive_sha256=digest(file),
            publisher_md5=DESIGN["archive_md5"],
            url=DESIGN["archive_url"],
            seed=DESIGN["audio_seed"],
            librispeech=PRIMARY["librispeech"],
            license_url=PRIMARY["license_url"],
            sample_rate_hz=RATE,
            channels=1,
            clips=rows,
        ),
    )


def frozen():
    manifest = load(LIST)
    disjoint(manifest["clips"])
    if manifest["protocol_sha256"] != digest(ROOT / "manifests/file-retest.json"):
        raise ValueError("changed protocol")
    return manifest


def clips():
    for c in frozen()["clips"]:
        file = DATA / c["file"]
        if digest(file) != c["sha256"]:
            raise ValueError("bad FLAC digest")
        yield c, file


def prepare(file):
    manifest = frozen()
    if not all((DATA / x["file"]).exists() for x in manifest["clips"]):
        fetch(DESIGN["archive_url"], file, manifest["archive_sha256"])
        selected = {row["id"]: row for row in manifest["clips"]}
        (DATA / SOURCE).mkdir(exist_ok=True, parents=True)
        for name, f in members(file):
            if not name.endswith(".flac") or name[:-5] not in selected:
                continue
            row = selected[name[:-5]]
            dest = DATA / row["file"]
            content = f.read()
            if (
                hashlib.sha256(content).hexdigest() != row["sha256"]
                or frames(content[:42]) != row["samples"]
            ):
                raise ValueError("unexpected held-out input")
            if not dest.exists():
                with dest.open("xb") as fd:
                    fd.write(content)
    return list(clips())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true", help="one-time creation only; refuses overwrite")
    ap.add_argument("--archive", type=Path, default=DATA / f"{SOURCE}.tar.gz")
    args = ap.parse_args()
    if args.freeze:
        create(args.archive)
    else:
        prepare(args.archive)
    cohort = frozen()["clips"]
    print(
        "distinct speakers",
        len(cohort),
        "audio seconds",
        sum(x["duration_s"] for x in cohort),
        "manifest SHA256",
        digest(LIST),
    )
