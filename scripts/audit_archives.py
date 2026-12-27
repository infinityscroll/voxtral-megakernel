#!/usr/bin/env python3
"""Read-only integrity check of private tar members, without extracting or executing them."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(ok, description):
    if not ok:
        raise ValueError(description)


def verify(base, name, include_results):
    require(re.fullmatch("[a-z0-9-]+", name), "invalid snapshot name")
    manifest = base / (name + ".manifest")
    index = json.loads((base / (name + ".verified.json")).read_text())
    require(sha(manifest) == index["manifest_sha256"], "changed machine digest list")
    rows = index["files"]
    expected = [(r["path"], r["sha256"]) for r in rows]
    hashes = [(line[66:], line[:64]) for line in manifest.read_text().splitlines()]
    require(
        len(rows) == len(set(p for p, _ in expected)) == index["verified"] and expected == hashes,
        "incomplete or duplicate snapshot paths",
    )
    archives = defaultdict(dict)
    for r in rows:
        name = r["archive"]
        require(
            re.fullmatch("[a-z0-9-]+[.]tgz", name) and not (base / name).is_symlink(),
            "invalid archive name",
        )
        require(re.fullmatch("[0-9a-f]{64}", r["sha256"]), "invalid digest")
        archives[name][r["path"]] = r["sha256"]
    # The archive hashes bind the original bytes. Only the portable copies of
    # these two inventories omit the physical device UUID after validation.
    sanitized = {}
    inventories = {
        "repo/.runs/release/control-inventory.json",
        "retest/.runs/file-retest/control-inventory.json",
    }
    parts = []
    for arc, wanted in sorted(archives.items()):
        path = base / arc
        digest = sha(path)
        require(
            path.with_suffix(".sha256").read_text().split() == [digest, arc],
            "archive digest mismatch: " + arc,
        )
        parts.append(
            dict(file=arc, sha256=digest, bytes=path.stat().st_size, verified_members=len(wanted))
        )
        seen = set()
        with tarfile.open(path, "r|gz") as tar:
            for m in tar:
                if m.name not in wanted:
                    continue
                # The calibration snapshot was built from overlapping log globs.
                # GNU tar appends a zero-byte reference to the exact member it
                # already wrote. Accept only that redundant self-link, *after*
                # the original regular file has passed the byte digest.
                if m.islnk() and m.size == 0 and m.linkname == m.name and m.name in seen:
                    continue
                require(m.isfile() and m.name not in seen, "unexpected tar member or duplicate")
                seen.add(m.name)
                with tar.extractfile(m) as stream:
                    if m.name in inventories:
                        original = stream.read()
                        require(hashlib.sha256(original).hexdigest() == wanted[m.name], m.name)
                        record = json.loads(original)
                        if "uuid" in record["hardware"]:
                            del record["hardware"]["uuid"]
                            public = (json.dumps(record, indent=2, allow_nan=False) + "\n").encode()
                            sanitized[m.name] = hashlib.sha256(public).hexdigest()
                    else:
                        require(
                            hashlib.file_digest(stream, "sha256").hexdigest() == wanted[m.name], m.name
                        )
        require(seen == set(wanted), "missing members: " + str(set(wanted) - seen))
    matches = Counter()
    if include_results:
        by_path = dict(expected)
        for label, prefix in (("pro", "repo/.runs/release/"), ("retest", "retest/.runs/file-retest/")):
            folder = ROOT / "results" / label
            if not folder.is_dir():
                continue
            for p in sorted(folder.rglob("*")):
                if not p.is_file():
                    continue
                key = prefix + p.relative_to(folder).as_posix()
                if p.name.endswith(".json.gz"):
                    key = key[:-3]
                    with gzip.open(p, "rb") as stream:
                        local = hashlib.file_digest(stream, "sha256").hexdigest()
                else:
                    local = sha(p)
                require(
                    sanitized.get(key, by_path.get(key)) == local,
                    "public record differs from original: " + key,
                )
                matches[label] += 1
            identity = json.loads((folder / "environment.json").read_text())
            require(
                any(n.endswith(".so") and d == identity["binary_sha256"] for n, d in expected),
                "missing measured library: " + label,
            )
    return dict(
        scope="Private, off-machine device archives. Only aggregate counts and digests are included here, not the underlying machine manifest or profiler exports.",
        manifest_sha256=index["manifest_sha256"],
        verified_files=len(expected),
        matched_results=dict(matches),
        archives=parts,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory", type=Path, default=ROOT / ".artifacts/device")
    ap.add_argument("--snapshot", default="final")
    ap.add_argument("--archive-only", action="store_true")
    ap.add_argument("--write-index", action="store_true")
    a = ap.parse_args()
    if not (a.directory / (a.snapshot + ".verified.json")).exists():
        ap.error(
            "the private raw archive bundle is required for this check; use bench.report for the public evidence"
        )
    summary = verify(a.directory, a.snapshot, not a.archive_only)
    target = ROOT / "results/archives.json"
    if a.write_index:
        require(
            a.snapshot == "final" and not a.archive_only, "only a complete final snapshot may be indexed"
        )
        target.write_text(json.dumps(summary, indent=2) + "\n")
    elif target.exists() and a.snapshot == "final" and not a.archive_only:
        require(json.loads(target.read_text()) == summary, "published archive index mismatch")
    print(
        summary["verified_files"],
        "files verified in",
        len(summary["archives"]),
        "archives;",
        summary["matched_results"],
    )
