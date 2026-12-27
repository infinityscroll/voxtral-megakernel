"""CPU-side file and proof checks. Never turn incomplete benchmark rows into a win."""

import math
import re
from statistics import median
import unicodedata

from vox.assets import load
from vox.stream import word_error_rate, quantiles


def normalize(text):
    # Declared English convention, *not* the Whisper normalizer: preserve numeric
    # spelling and internal apostrophes. Keep per-utterance boundaries for WER.
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)*", text))


def validate_gate(folder, meta):
    extra = ["graph-compact"] if (folder / "trace-graph-compact.json").is_file() else []
    for label in ["correctness", "trace-full", "trace-layerwise", "trace-graph", "trace-graph-layer"] + [
        f"trace-{a}" for a in extra
    ]:
        r = load(folder / (label + ".json"))
        if any(r.get(k) != v for k, v in meta.items()):
            raise ValueError("unbound evidence: " + label)
        if label == "correctness":
            if (
                r["status"] != "PASS"
                or r.get("position_guard") != "PASS"
                or r["failures"]
                or len(r["chain"]) != 32
                or len(r["greedy"]) < 2
            ):
                raise ValueError("incomplete correctness gate")
            if len(r["records"]) != 124 + 31 * len(extra) or [d["p"] for d in r["chain"]] != list(
                range(39, 71)
            ):
                raise ValueError("missing replay records")
            for d in r["chain"] + r["records"]:
                if (
                    d["failed"]
                    or d["selected"] != d["teacher"]
                    or not 0 <= d["logits"]["max_abs"] <= 0.5
                    or any(
                        not 0 <= d[k]["rel_l2"] <= 0.02
                        for k in ("key", "value", "kv", "hidden", "logits")
                    )
                ):
                    raise ValueError("numeric gate")
            for delay in (6, 30):
                for mode in ["full", "layerwise", "graph", "graph-layer"] + extra:
                    observed = {
                        d["p"] for d in r["records"] if d.get("delay") == delay and d["mode"] == mode
                    }
                    if (
                        not {
                            0,
                            127,
                            1023,
                            4095,
                            8190,
                            8191,
                            8192,
                            8193,
                            16383,
                            16384,
                            16385,
                            131070,
                            131071,
                        }
                        <= observed
                    ):
                        raise ValueError("missing wraparound coverage")
        elif label == "trace-full":
            if r["status"] != "PASS" or r["kernels"] != r["steps"] or not r["direct"] or r["steps"] < 2:
                raise ValueError("not a direct launch trace")
        elif r["status"] != "REJECTED_CONTROL" or r["direct"]:
            raise ValueError("negative control accepted")
    ops = load(folder / "ops.json")
    if (
        ops.get("status") != "PASS"
        or ops.get("device") != meta["device"]
        or len(ops["dense"]) != 7
        or [r["length"] for r in ops["attention"]] != list(range(1, 8193))
        or any(r["different"] for r in ops["dense"])
        or any(r["mismatches"] for r in ops["totals"].values())
    ):
        raise ValueError("incomplete primitive check")
    if extra and (
        [row["length"] for row in ops["local_attention"]] != list(range(1, 129))
        or any(row["different"] for row in ops["local_attention"])
    ):
        raise ValueError("compact attention primitive")
    devices = load(folder / "device-smoke.json")
    if (
        devices.get("status") != "PASS"
        or not devices.get("two_streams")
        or not devices.get("reset")
        or devices.get("tied_id") != 0
        or len(devices.get("rejections", [])) != 8
        or any(devices.get(k) != v for k, v in meta.items() if k != "factor")
    ):
        raise ValueError("synthetic device qualification")
    inventory = load(folder / "control-inventory.json")
    independent = load(folder / "cupti.json")
    for proof in (inventory, independent):
        if proof.get("status") != "PASS" or any(proof.get(k) != v for k, v in meta.items()):
            raise ValueError("unbound activity proof")
    if not inventory.get("binary_verified"):
        raise ValueError("unverified executable")
    if bool(extra) != (devices["hardware"].get("file_policy", -1) >= 0):
        raise ValueError("wrong compact proof scope")
    for name, n in [("full", 1), ("layerwise", 26), ("graph", 159), ("graph-layer", 26)] + [
        (m, 133) for m in extra
    ]:
        inv = inventory["modes"][name]
        cue = independent["modes"][name]
        trace = load(folder / f"trace-{name}.json")
        if (
            inv["kernels_per_step"] != n
            or cue["ids"] != inventory["ids"]
            or [d["p"] for d in cue["steps"]] != inventory["positions"]
            or any(
                d["kernels"] != n
                or d["child"]
                or d["copies"]
                or d["memsets"]
                or d["dropped"]
                or d["uncorrelated"]
                for d in cue["steps"]
            )
            or any(inv[key] != trace[key] for key in ("token_sha256", "sqlite_sha256", "raw_sha256"))
        ):
            raise ValueError("trace mismatch " + name)
    for tool in ("memcheck", "synccheck", "production-memcheck", "production-synccheck"):
        if "ERROR SUMMARY: 0 errors" not in (folder / (tool + ".log")).read_text():
            raise ValueError("missing sanitizer gate: " + tool)


def validate_files(records, study, manifest, meta):
    modes = study["arms"]
    clips = [c for c in manifest["clips"] if c["split"] == "validation"]
    by_id = {c["id"]: c for c in clips}
    if len(clips) != 32 or len({c["speaker"] for c in clips}) != 32:
        raise ValueError("incomplete validation set")
    rows = {}
    for r in records:
        if any(r.get(k) != v for k, v in meta.items()):
            raise ValueError("mixed output identity")
        name, cid, rep = r["mode"], r["clip_id"], r["rep"]
        k = (name, cid, rep)
        if (
            name not in modes
            or cid not in by_id
            or k in rows
            or type(rep) is not int
            or not 0 <= rep < study["file_passes"]
            or not 0 < r["latency_ms"] < math.inf
            or r["sha256"] != by_id[cid]["sha256"]
            or normalize(by_id[cid]["text"]) != r["reference"]
            or normalize(r["text"]) != r["normalized"]
            or r["order"] != (modes.index(name) - list(by_id).index(cid) - rep) % len(modes)
        ):
            raise ValueError("invalid timing row")
        if (
            r["positions"] != list(range(39, 39 + r["cached_steps"]))
            or len(r["ids"]) != r["cached_steps"] + 1
        ):
            raise ValueError("inconsistent steps")
        rows[k] = r
    if len(rows) != len(modes) * 32 * study["file_passes"]:
        raise ValueError("missing passes")
    issues = []
    summaries = {}
    for name in modes:
        cases = []
        samples = []
        for cid in by_id:
            original = rows["stock", cid, 0]
            current = [rows[name, cid, r] for r in range(study["file_passes"])]
            for r in current:
                if r["ids"] != original["ids"] or r["text"] != original["text"]:
                    issues.append([name, cid, r["rep"], "transcript or ID change"])
            cases.append((current[0]["reference"], current[0]["normalized"]))
            samples.append(median(r["latency_ms"] for r in current))
        summaries[name] = dict(
            file_median_ms=median(samples), nearest_rank_ms=quantiles(samples), **word_error_rate(cases)
        )
    return dict(**meta, arms=summaries, status="FAIL" if issues else "PASS", errors=issues)
