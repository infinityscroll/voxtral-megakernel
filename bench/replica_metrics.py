"""Independent file replica: CPU-only registration, proof binding and scoring.

Do not call the archive's matrix gate with substituted digests or synthetic rotations.
"""

from dataclasses import asdict
import math
import random
from statistics import median

from bench import cohort, evidence, retest_metrics
from bench.evidence import require
from bench.metrics import normalize
from vox.assets import FILES, digest, load
from vox.contract import DELAY, EOS, REAL, REV, prompt
from vox.stream import word_error_rate

FIRST = "e40d57a20d716ab6bf08d4491f5f0abe2b62565a"
CANDIDATE = "9e7adab5accd2596de669c04cb08e30653a9db59"
DEVICE = "NVIDIA GeForce RTX 5090"
FACTOR = 3
ORDER_SEED = 20261227
TEMPLATE = cohort.DESIGN
POLICIES = TEMPLATE["candidates"]


def schedule():
    """One warmup + five measured permutations per speaker, including pass boundaries.

    Each nonzero stride visits all seven arms and returns to the same anchor. Thus
    every arm, even the first in a measured pass, follows its stride predecessor.
    Spread the six omitted (warmup) strides as evenly as possible across speakers.
    """
    rng = random.Random(ORDER_SEED)
    labels = TEMPLATE["arms"].copy()
    rng.shuffle(labels)
    anchors = [i % 7 for i in range(32)]
    omitted = [1 + i % 6 for i in range(32)]
    rng.shuffle(anchors)
    rng.shuffle(omitted)
    result = []
    for anchor, warmup in zip(anchors, omitted):
        steps = [s for s in range(1, 7) if s != warmup]
        rng.shuffle(steps)
        result.append([[labels[(anchor + j * s) % 7] for j in range(1, 8)] for s in [warmup] + steps])
    return result


def library(source, slot="current"):
    """Only accept the one extension produced under this archive's own build root."""
    build = source / ".build"
    folder = (build / slot).resolve(strict=True)
    require(folder.parent == build and folder.name.startswith("cubin."), "foreign build directory")
    paths = list(folder.glob("_vox*.so"))
    require(len(paths) == 1, f"expected one extension in {folder}")
    path = paths[0]
    require(path.is_file() and not path.is_symlink(), "foreign extension")
    sha = digest(path)
    require((folder / "digest").read_text().split()[:1] == [sha], "extension changed since build")
    return path, sha


def check_plan(cap, policy):
    require(
        cap["device"] == DEVICE
        and cap["sm"] == 120
        and cap["cooperative"]
        and cap["grid"] == cap["sm_count"] * FACTOR > 0
        and cap["active_per_sm"] >= FACTOR
        and cap["phases"] == 0
        and cap.get("file_policy", -1) == policy
        and (cap["matrix_packets"], cap["partial_head"], cap["stripe"], cap["short_limit"])
        == (1, 2, 1, 128),
        "unexpected device, grid, layout, instrumentation or file policy",
    )


def proof(root, role, policy=-1):
    folder = root / role / "run"
    binary, sha = library(root / role)
    meta, checks = evidence.qualification(folder)
    revision = FIRST if role == "first" else CANDIDATE
    require(
        meta
        == dict(device=DEVICE, revision=revision, model_revision=REV, binary_sha256=sha, factor=FACTOR),
        "unqualified executable or model",
    )
    check_plan(checks["capacity"], policy)
    require(("graph-compact" in checks["controls"]) == (role == "candidate"), "wrong proof scope")
    evidence.online(folder, meta)
    evidence.activity(folder, meta)
    evidence.profile(folder, meta)
    env = load(folder / "environment.json")
    require(
        env["torch"] == evidence.STUDY["torch"]
        and env["toolkit"] == "13.2"
        and env["transformers"] == evidence.STUDY["transformers"]
        and env["attention"] == env["audio_attention"] == "eager"
        and not env["tf32"]
        and not env["bf16_reduced_precision_reduction"],
        "wrong stack",
    )
    inventory = load(folder / "control-inventory.json")
    hardware = inventory["hardware"]
    require(
        hardware.get("uuid")
        and hardware["name"] == DEVICE
        and hardware["sm_count"] == checks["capacity"]["sm_count"],
        "wrong trace hardware",
    )
    for mode, trace in inventory["modes"].items():
        for suffix, key in (("sqlite", "sqlite_sha256"), ("nsys-rep", "raw_sha256")):
            require(digest(folder / "traces" / f"{mode}.{suffix}") == trace[key], "trace changed")
    return dict(
        library=str(binary.relative_to(root)),
        binary_sha256=sha,
        environment_sha256=digest(folder / "environment.json"),
        inventory_sha256=digest(folder / "control-inventory.json"),
        correctness_sha256=digest(folder / "correctness.json"),
    )


def registration(root):
    first = proof(root, "first")
    trials = {name: library(root / "candidate", "trial-" + name)[1] for name in POLICIES}
    require(len(set(trials.values()) | {first["binary_sha256"]}) == 5, "duplicate builds")
    # The historical calibration subroutine still records its own untouched template hash.
    design = dict(
        TEMPLATE,
        protocol="vx.file-replica.1",
        kind="public rebuild; previously seen speakers",
        date=load(root / "plan.json")["started_utc"],
        plan_sha256=digest(root / "plan.json"),
        original_binary_sha256=first["binary_sha256"],
        incumbent=first,
        candidate_revision=CANDIDATE,
        trial_sha256=trials,
        calibration_template_sha256=digest(retest_metrics.PROTOCOL),
        secondary="Report all six controls, including the newly qualified first build.",
        order="Seeded stride permutations; warmup first, then five measured passes per speaker.",
        order_seed=ORDER_SEED,
        schedule=schedule(),
        factor=FACTOR,
        device=DEVICE,
        model_revision=REV,
        model_files=FILES,
        shape=asdict(REAL),
        delay_ticks=DELAY,
    )
    return design


def bound_cohort(root):
    return dict(
        cohort.frozen(), schema="vx.file-replica.audio.1", protocol_sha256=digest(root / "design.json")
    )


def check_output(row, clip):
    ids = row["ids"]
    evidence.validate_ids(ids)
    # Offline padding: left 32 + rounded input + delay + 1 + 10 right ticks.
    prefix = len(prompt())
    bound = (clip["samples"] + 1279) // 1280 + 10
    require(
        isinstance(row["text"], str)
        and row["audio_rows"] == prefix + bound
        and row["cached_steps"] == len(ids) - 1
        and row["positions"] == list(range(prefix, prefix + len(ids) - 1))
        and EOS not in ids[:-1]
        and len(ids) <= bound
        and row["stop"] == ("eos" if ids[-1] == EOS else "audio-cap")
        and (ids[-1] == EOS or len(ids) == bound),
        "wrong shape, position or stop",
    )


def check_selection(report, design):
    require(
        report["revision"] == CANDIDATE
        and report["factor"] == FACTOR
        and report["design"] == design["calibration_template_sha256"],
        "wrong calibration identity",
    )
    (clip,) = (c for c in cohort.PRIMARY["clips"] if c["split"] == "calibration")
    check_output(report["stock"], clip)
    for policy, name in enumerate(POLICIES):
        trial = report["binaries"][name]
        require(trial["sha256"] == design["trial_sha256"][name], "trial changed since registration")
        check_plan(trial["capacity"], policy)
    return report["binaries"][report["selected"]]


def comparison(root):
    design = registration(root)
    require(load(root / "design.json") == design, "registration changed")
    require(load(root / "cohort.json") == bound_cohort(root), "cohort changed")
    folder = root / "candidate/run"
    report = retest_metrics.selection(folder)  # Recompute the choice, not just the winner's hash.
    winner = check_selection(report, design)
    candidate = proof(root, "candidate", POLICIES.index(report["selected"]))
    incumbent = design["incumbent"]
    env = load(folder / "environment.json")
    selected, _ = library(root / "candidate", "trial-" + report["selected"])
    require(
        candidate["binary_sha256"] == winner["sha256"]
        and env["capacity"] == winner["capacity"]
        and selected == root / candidate["library"],
        "unqualified calibration winner",
    )
    old = load(root / "first/run/environment.json")
    varying = {
        "revision",
        "binary_sha256",
        "capacity",
        "graph_capture_ms",
        "load_and_verify_ms",
        "pack_and_allocate_ms",
    }
    require(
        {k: v for k, v in env.items() if k not in varying}
        == {k: v for k, v in old.items() if k not in varying},
        "different qualification stacks",
    )
    hardware = load(folder / "control-inventory.json")["hardware"]
    require(
        hardware.get("uuid") and hardware == load(root / "first/run/control-inventory.json")["hardware"],
        "missing or different physical device",
    )
    return dict(
        protocol=design["protocol"],
        device=DEVICE,
        factor=FACTOR,
        model_revision=REV,
        original_revision=FIRST,
        revision=CANDIDATE,
        file_policy=report["selected"],
        runner_binary=candidate["binary_sha256"],
        incumbent_binary=incumbent["binary_sha256"],
        candidate=candidate,
        incumbent=incumbent,
        design_sha256=digest(root / "design.json"),
        cohort_sha256=digest(root / "cohort.json"),
        selection_sha256=digest(folder / "selection.json"),
    )


def score(rows, meta, manifest_sha256):
    """Validate actual execution order, including warmups, before computing any effects."""
    clips = cohort.frozen()["clips"]
    modes = TEMPLATE["arms"]
    expected = (
        (i, rep, j, mode)
        for i, passes in enumerate(schedule())
        for rep, order in enumerate(passes, -1)
        for j, mode in enumerate(order)
    )
    samples = {mode: [[] for _ in clips] for mode in modes}
    outputs = {}
    for row, (i, rep, j, mode) in zip(rows, expected, strict=True):
        clip = clips[i]
        require(
            type(row["rep"]) is type(row["order"]) is int
            and (row["clip_id"], row["rep"], row["order"], row["mode"]) == (clip["id"], rep, j, mode)
            and row["sha256"] == clip["sha256"],
            "wrong speaker, pass or arm order",
        )
        require(
            row["manifest_sha256"] == manifest_sha256
            and row["binary_sha256"] == retest_metrics.arm_binary(meta, mode),
            "wrong engine or manifest",
        )
        ms = row["latency_ms"]
        require(type(ms) in (int, float) and 0 < ms < math.inf, "invalid time")
        check_output(row, clip)
        output = (row["ids"], row["text"])
        require(outputs.setdefault(i, output) == output, "changed IDs or text; do not retune")
        if rep >= 0:
            samples[mode][i].append(ms)
    quality = word_error_rate(
        (normalize(c["text"]), normalize(outputs[i][1])) for i, c in enumerate(clips)
    )
    seconds = sum(c["duration_s"] for c in clips)
    arms = {}
    for name, speaker_times in samples.items():
        times = list(map(median, speaker_times))
        arms[name] = dict(
            per_clip_ms=times,
            file_median_ms=median(times),
            real_time_factor=sum(times) / (1000 * seconds),
            **quality,
        )
    effects = evidence.clip_intervals(dict(arms=arms), draws=TEMPLATE["bootstrap"], seed=TEMPLATE["seed"])
    for name, item in effects.items():
        item["speedup"] = arms[name]["file_median_ms"] / arms["full"]["file_median_ms"]
        pairs = zip(arms["full"]["per_clip_ms"], arms[name]["per_clip_ms"], strict=True)
        item["full_faster_clips"] = sum(x < y for x, y in pairs)
    return dict(
        manifest_sha256=manifest_sha256,
        arms=arms,
        effects=effects,
        parity="PASS",
        seconds=seconds,
        timed_files=sum(len(v) for group in samples.values() for v in group),
        primary_win=effects[TEMPLATE["primary_control"]]["paired_95"][0] > 0,
        lowest_median=all(item["reduction"] > 0 for item in effects.values()),
    )
