"""Fresh public-source Voxtral file replication. No prebuilt extensions or prior runs accepted."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile

if __name__ == "__main__":  # Entry point uses python -I, including from outside the checkout.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench import cohort, evidence, replica_metrics as gate, retest_metrics
from bench.evidence import require
from vox.assets import FILES, ROOT, digest, load, save
from vox.contract import REV, verify_configs

# SHA-256 of sorted path -> SHA-256 JSON for the five exported source directories.
# Can be rechecked offline without executing anything from the output directory.
DIRS = ("bench", "cuda", "manifests", "scripts", "vox")
SOURCES = {
    "first": (gate.FIRST, "137d2bc2cb6467cb2c264b8b24b6ba51cf14a55eb65048c0de2656b402f1fe4e"),
    "candidate": (gate.CANDIDATE, "20a1834d4da1c8f1d6a97a20164dbe1f7da4d8943b5fc9828cbef6f9c46e7fb6"),
}
DRIVER = (
    "scripts/replicate.sh",
    "bench/replica.py",
    "bench/replica_metrics.py",
    "bench/replica_worker.py",
    "bench/cohort.py",
    "bench/evidence.py",
    "bench/metrics.py",
    "bench/retest_metrics.py",
    "vox/assets.py",
    "vox/contract.py",
    "vox/stream.py",
)


def unpack(source, revision):
    try:
        raw = subprocess.check_output(
            ["git", "--no-replace-objects", "archive", revision, "--", *DIRS],
            cwd=ROOT,
            env=dict(PATH=os.environ["PATH"], GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL=""),
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"need local commit {revision}; use a full Git clone") from exc
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        require(archive.pax_headers.get("comment") == revision, "wrong Git archive")
        require(all(m.isdir() or m.isfile() for m in archive), "non-file archive member")
        archive.extractall(source, filter="data")
    (source / ".revision").write_text(revision + "\n")


def check_sources(root):
    for role, (revision, expected) in SOURCES.items():
        source = root / role
        require((source / ".revision").read_text() == revision + "\n", "wrong source revision")
        files = {}
        for name in DIRS:
            folder = source / name
            require(folder.resolve() == folder, "redirected source directory")
            for path in folder.iterdir():
                require(path.is_file() and not path.is_symlink(), "unexpected source entry")
                files[str(path.relative_to(source))] = digest(path)
        actual = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        require(actual == expected, f"{role} source or manifest differs from public commit")
        for name in ("study.json", "audio.json", "linux.lock", "file-retest.json", "retest-audio.json"):
            if role == "candidate" or "retest" not in name:
                require(
                    files["manifests/" + name] == digest(ROOT / "manifests" / name),
                    "changed input: " + name,
                )
    require(
        evidence.STUDY["revision"] == REV and evidence.STUDY["hash_sha256"] == FILES["model.safetensors"],
        "wrong checkpoint",
    )
    cohort.frozen()


def plan(root, started, dry):
    check_sources(root)
    return dict(
        protocol="vx.file-replica.1",
        dry_run=dry,
        started_utc=started,
        device=gate.DEVICE,
        sources={k: dict(revision=v, source_sha256=h) for k, (v, h) in SOURCES.items()},
        driver_sha256={name: digest(ROOT / name) for name in DRIVER},
        stages=[
            "setup both",
            "verify public inputs",
            "first: build + qualify",
            "candidate: build four",
            "register new design and cohort",
            "candidate: select + qualify",
            "bind both proofs",
            "verify dev-other",
            "seven-arm file timings",
            "score and verify",
        ],
        speakers=32,
        warmup_files=224,
        timed_files=1120,
        order_seed=gate.ORDER_SEED,
    )


def preflight():
    require(
        platform.system() == "Linux"
        and platform.machine() == "x86_64"
        and sys.version_info[:2] == (3, 12),
        "run needs Linux x86-64 and Python 3.12; use plan for a CPU dry run",
    )
    tools = "uv nvcc cuobjdump c++ timeout nsys ncu compute-sanitizer nvidia-smi sha256sum"
    for name in tools.split():
        require(shutil.which(name), "missing tool: " + name)
    require(
        "2025.6.3.541" in subprocess.check_output(["nsys", "--version"], text=True),
        "the historical trace verifier requires Nsight Systems 2025.6.3.541",
    )
    require("V13.2.86" in subprocess.check_output(["nvcc", "--version"], text=True), "need CUDA 13.2.2")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True)
    require(gpu.strip() == gate.DEVICE, "need one dedicated desktop RTX 5090")


def stage(root, data, role, label, *command):
    # Do not inherit VOX_*, PYTHONPATH, prior trial flags, profiler injection or shell startup scripts.
    keep = ("HOME", "PATH", "LANG", "TMPDIR", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "CUDA_HOME")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    source = root / role
    env.update(
        VOX_DATA=str(data),
        VOX_RUN=str(source / "run"),
        VOX_BASE_PYTHON=sys.executable,
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
    )
    if command[0] == "python":
        command = ("bash", "-c", 'source scripts/env.sh; exec "$@"', "replica", *command)
    log = root / f"{role}-{label}.log"
    print(f"{role}: {label} (log: {log})", flush=True)
    with log.open("x") as stream:
        subprocess.run(command, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def portable_build_links(root):
    # Historical builds create absolute symlinks. Retain their exact targets when copying the run off-host.
    for role in SOURCES:
        source = root / role
        slots = ["current"] + (["trial-" + p for p in gate.POLICIES] if role == "candidate" else [])
        for slot in slots:
            link = source / ".build" / slot
            path, _ = gate.library(source, slot)
            temp = link.with_suffix(".relative")
            temp.symlink_to(path.parent.name)
            temp.replace(link)


def evaluate(root, cache):
    data = cache or root / "data"
    for role in SOURCES:
        stage(root, data, role, "setup", "scripts/setup.sh")
    if not cache:
        for kind in ("model", "audio"):
            stage(root, data, "first", kind, "python", "-m", "vox.assets", kind)
    verify_configs(data / "model")
    for name, sha in FILES.items():
        require(digest(data / "model" / name) == sha, "wrong model input: " + name)
    for clip in evidence.AUDIO["clips"]:
        require(digest(data / clip["file"]) == clip["sha256"], "wrong dev-clean input: " + clip["id"])
    if cache:
        # No held-out bytes enter either build or calibration. The timer checks each hash before use.
        for clip in cohort.frozen()["clips"]:
            require((cache / clip["file"]).is_file(), "missing dev-other input: " + clip["id"])
    stage(root, data, "first", "qualify", "scripts/qualify.sh")
    retest = "scripts/file-retest.sh"
    stage(root, data, "candidate", "build", retest, "build")
    design = gate.registration(root)
    save(root / "design.json", design)
    save(root / "cohort.json", gate.bound_cohort(root))
    print("registered before calibration:", digest(root / "design.json"), flush=True)
    stage(root, data, "candidate", "select", retest, "select")
    report = retest_metrics.selection(root / "candidate/run")
    gate.check_selection(report, design)
    stage(root, data, "candidate", "qualify", retest, "qualify")
    check_sources(root)
    meta = gate.comparison(root)
    files = root / "files"
    files.mkdir()
    save(files / "manifest.json", meta)
    if not cache:
        stage(root, data, "candidate", "cohort", "python", "-m", "bench.cohort")
    stage(
        root,
        data,
        "candidate",
        "files",
        "python",
        "-u",
        str(ROOT / "bench/replica_worker.py"),
        digest(files / "manifest.json"),
    )
    portable_build_links(root)
    save(files / "metrics.json", reconstruct(root))


def reconstruct(root):
    recorded = load(root / "plan.json")
    require(recorded == plan(root, recorded["started_utc"], False), "dry run or changed plan")
    files = root / "files"
    meta = gate.comparison(root)
    require(load(files / "manifest.json") == meta, "comparison does not match qualifications")
    stamp = digest(files / "manifest.json")
    runtime = load(files / "runtime.json")
    capture = runtime["graph_capture_ms"]
    require(
        runtime["manifest_sha256"] == stamp
        and 0 < runtime["peak_allocated_bytes"] <= runtime["peak_reserved_bytes"]
        and set(capture) == {"graph", "graph-layer", "graph-compact"}
        and all(
            ms > 0
            for ms in (*capture.values(), runtime["load_and_verify_ms"], runtime["pack_and_allocate_ms"])
        ),
        "wrong runtime",
    )
    telemetry = evidence.lines(files / "telemetry.jsonl")
    require(
        [t["clip_id"] for t in telemetry] == [c["id"] for c in cohort.frozen()["clips"]]
        and all(t["sample"] for t in telemetry),
        "incomplete or reordered telemetry",
    )
    rows = files / "timings.jsonl"
    return dict(
        gate.score(evidence.lines(rows), meta, stamp),
        timings_sha256=digest(rows),
        telemetry_sha256=digest(files / "telemetry.jsonl"),
        runtime_sha256=digest(files / "runtime.json"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "run", "verify"), help="only run builds or uses the GPU"
    )
    parser.add_argument(
        "output", type=Path, help="outside this checkout; must not exist except for verify"
    )
    parser.add_argument(
        "--data", type=Path, help="run only: complete existing, read-only public input cache"
    )
    args = parser.parse_args()
    root = args.output.resolve()
    require(
        not root.is_relative_to(ROOT) and not args.output.is_symlink(),
        "use a real path outside the checkout",
    )
    cache = args.data.resolve(strict=True) if args.data else None
    require(
        not cache or (args.action == "run" and cache.is_dir() and not root.is_relative_to(cache)),
        "--data needs a separate complete directory and run",
    )
    if args.action != "verify":
        require(not root.exists(), "choose a fresh output path; refusing reuse")
        if args.action == "run":
            require(
                not any(c.isspace() or c == ":" for c in str(root)),
                "build path cannot contain spaces or ':'",
            )
            preflight()
        root.mkdir(mode=0o700)
        for role, (revision, _) in SOURCES.items():
            unpack(root / role, revision)
        setup = plan(root, datetime.now(timezone.utc).isoformat(), args.action == "plan")
        save(root / "plan.json", setup)
        if args.action == "plan":
            print("CPU dry run only; no builds, downloads or measurements. See", root / "plan.json")
            return
        evaluate(root, cache)
    result = reconstruct(root)
    require(load(root / "files/metrics.json") == result, "wrong file summary")
    print(
        f"Verified replica. Primary win: {result['primary_win']}; lowest median: {result['lowest_median']}"
    )
    for mode, arm in result["arms"].items():
        edits = f"{arm['word_errors']}/{arm['reference_words']}"
        print(f"{mode}: {arm['file_median_ms']:.3f} ms; WER {arm['wer']:.2%} ({edits})")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"replica stopped: {exc}") from exc
