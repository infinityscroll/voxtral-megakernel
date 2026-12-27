"""Render one local paced summary or report as Markdown, without opening replay logs."""

import argparse
import hashlib
import html
import json
import math
from pathlib import Path
import sys


SMOKE = "DEVELOPMENT_SMOKE"
FULL = "FOUR_PASS_PAIRED"
STOCK = "eager/stock"
DELAYS = [480, 400, 320, 240]


def require(ok):
    if not ok:
        raise ValueError("inconsistent evidence")


def check_status(data):
    if data.get("status") == "FAILED":
        raise RuntimeError("FAILED")
    require(data.get("status", "COMPLETE") == "COMPLETE" and not data.get("failure"))
    require(data.get("clock", "paced") == "paced")
    require(data.get("complete", True) is True and not data.get("incomplete_reasons"))
    require(not any(data.get(k) for k in ("dropped", "unconsumed_samples", "early_receipts")))


def label(value):
    require(isinstance(value, str) and value.strip())
    return html.escape(" ".join(value.split())).translate({ord(c): f"&#{ord(c)};" for c in "|\\`*_[]!"})


def number(x, places=1):
    require(type(x) in (float, int) and math.isfinite(x))
    return f"{x:.{places}f}"


def count(x):
    require(type(x) is int and x >= 0)
    return x


def stats(data, keys="p50 p95 p99"):
    if data is None:
        return "—"
    return " / ".join(number(data[key]) for key in keys.split())


def gate(value):
    require(value is None or type(value) is bool)
    return "not assessed" if value is None else "pass" if value else "fail"


def table(title, headers, rows, heading="###"):
    def row(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return [heading + " " + title, "", row(headers), row(["---"] * len(headers)), *map(row, rows), ""]


def measures(arms, sessions):
    quality, visits, tails = [], [], []
    for name, t in arms.items():
        arm = label(name)
        w = t["words"]
        check_status(t)
        check_status(w)
        require(t["sessions"] == sessions and t["late_deliveries"] <= t["scheduled_to_delivery_ms"]["n"])
        if sessions == 1:
            require(w["complete"] is True and w["unconsumed_samples"] == 0)
        matched, ref = count(w["timed_matches"]), count(w["reference_words"])
        ends = count(w["endpoint_words"])
        require(ref > 0 and matched <= ends <= ref)
        coverage = number(100 * matched / ends) if ends else "—"
        require(w["missing_endpoints"] == w["endpoint_words"] - matched)
        require((w["latency_ms"] is None) == (matched == 0))
        require(w["reference_coverage"] == matched / ref and w["wer"] == w["word_errors"] / ref)
        edits = [count(w[k]) for k in ("substitutions", "insertions", "deletions")]
        require(sum(edits) == w["word_errors"])
        quality.append(
            [
                arm,
                stats(w["latency_ms"]),
                number(100 * w["wer"], 2),
                " / ".join(map(str, edits)),
                f"{matched}/{ref} ({number(100*matched/ref)}%)",
                coverage,
                count(w["missing_endpoints"]),
                gate(t.get("speaker_gate")),
            ]
        )
        partial = t["first_partial_ms"]
        seen = 0 if partial is None else count(partial["n"])
        require(seen <= sessions)
        visits.append(
            [
                arm,
                stats(partial, "p50 p95"),
                sessions - seen,
                stats(t["first_committed_word_ms"], "p50 p95"),
                stats(t["finalization_ms"], "p95 max"),
                stats(t["session_setup_ms"], "p50 p95"),
                count(t["missing_telemetry"]),
            ]
        )
        ids, delivery = t["scheduled_to_id_ms"], t["scheduled_to_delivery_ms"]
        n, late = count(ids["n"]), count(t["late_ticks"])
        require(n == delivery["n"] and 0 < n and late <= n and t["late_fraction"] == late / n)
        tails.append(
            [
                arm,
                f"{late}/{n} ({number(100*late/n, 4)}%)",
                stats(ids, "p95 p99 max"),
                count(t["late_deliveries"]),
                stats(delivery, "p95 p99 max"),
                count(t["max_backlog"]),
            ]
        )
    return [
        *table(
            "Committed words · latency in ms",
            [
                "Arm",
                "p50 / p95 / p99",
                "WER %",
                "S / I / D",
                "Timed / reference",
                "End coverage %",
                "Missed ends",
                "Speaker gate",
            ],
            quality,
        ),
        *table(
            f"Requests · {sessions} per arm · ms",
            [
                "Arm",
                "First partial p50 / p95",
                "No partial",
                "First committed word p50 / p95",
                "Finalization p95 / max",
                "Setup p50 / p95",
                "No telemetry",
            ],
            visits,
        ),
        *table(
            "Steady ticks · from scheduled availability · ms",
            [
                "Arm",
                "Late IDs / ticks",
                "ID p95 / p99 / max",
                "Late deliveries",
                "Delivery p95 / p99 / max",
                "Max backlog",
            ],
            tails,
        ),
    ]


def interval(effect, key, scale):
    lo, hi = effect["paired_95"][key]
    require(lo <= hi)
    return "{} ({}, {})".format(*(number(x * scale, 2) for x in (effect[key], lo, hi)))


def block(d, primary=None):
    check_status(d)
    delay, mode = count(d["delay_ms"]), d["mode"]
    arms, setup, cost = d["arms"], d["setup"], d["cost"]
    require(delay in DELAYS and STOCK in arms and len(arms) >= 2)
    require(mode in (SMOKE, FULL, "ONE_PASS_DIAGNOSTIC"))
    require(d["speakers"] == (1 if mode == SMOKE else 27) and d["passes"] == (4 if mode == FULL else 1))
    require(all((a["speaker_gate"] is not None) == (mode == FULL) for a in arms.values()))
    if mode == SMOKE:
        require(all(a["packet_jitter_ms"]["n"] == 800 for a in arms.values()))
    cohort = "1 speaker" if mode == SMOKE else "27 speakers"
    passes = "4 passes" if mode == FULL else "1 pass"
    lines = [
        f"## {delay} ms model delay · {cohort} × {passes}",
        "",
        *measures(arms, d["speakers"] * d["passes"]),
    ]
    for key, title in (("vs_stock", "stock at this delay"), ("vs_480", "the same arm at 480 ms")):
        effects = d[key]
        expected = set(arms) - {STOCK} if key == "vs_stock" else set(arms) if delay != 480 else set()
        require(set(effects) == (set() if mode == SMOKE else expected))
        rows = []
        for arm, e in effects.items():
            check_status(e)
            require(e["units"] == d["speakers"] and e["repeats"] == d["passes"])
            require(e["candidate"] == arms[arm]["words"])
            if key == "vs_stock":
                require(e["baseline"] == arms[STOCK]["words"])
            else:
                if primary is not None:
                    require(e["baseline"] == primary["arms"][arm]["words"])
                require((e["delay_gate"] is not None) == (mode == FULL))
            rows.append(
                [
                    label(arm),
                    interval(e, "p95_saving_ms", 1),
                    interval(e, "wer_delta", 100),
                    count(e["common_endpoints"]),
                    gate(e.get("delay_gate")) if key == "vs_480" else "—",
                ]
            )
        if rows:
            lines += table(
                "Paired differences vs " + title + " · estimate (95% interval)",
                ["Arm", "p95 saved (ms)", "WER change (points)", "Shared ends", "Delay gate"],
                rows,
            )
    mismatches = []
    for arm, results in arms.items():
        m = results["stock_mismatches"]
        mismatches.append(
            f"{label(arm)} " + " / ".join(str(len(m[k])) for k in ("ids", "final_text", "stop_reason"))
        )
    lines += [
        "Speakers differing from stock (IDs / final text / stop reason): " + "; ".join(mismatches) + ".",
        "",
    ]
    warm = "; ".join(f"{label(a)} {number(setup['warmup'][a]['ms'])}" for a in arms)
    return lines + [
        f"**Block timing (ms):** resident init {number(setup['resident_init_ms'])}; "
        f"burst warmup: {warm}; teardown {number(cost['teardown_ms'])}. "
        f"Whole block {number(cost['block_wall_ms'])} (includes setup; do not add).",
        "",
    ]


def speakers(data, path):
    summary = "by_delay" in data
    reports = data["by_delay"] if summary else {str(data["delay_ms"]): data}
    require(not summary or set(reports) in ({"480"}, set(map(str, DELAYS))))
    plan = path.parent / "plan.json"
    if summary and plan.exists():
        raw = plan.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == data["plan_sha256"])
        plan_data = json.loads(raw)
        require(set(map(str, plan_data["delays"])) == set(reports))
        require(plan_data["mode"] == data["mode"] and set(plan_data["arms"]) == reports["480"]["arms"].keys())
    device = (
        label(data["device"]) if summary else "device not reported · isolated block, study completion unknown"
    )
    mode = data["mode"]
    scope = {
        SMOKE: "16 s development slice only · no protected study result",
        FULL: "27 accented speakers · paired study",
        "ONE_PASS_DIAGNOSTIC": "27 accented speakers · diagnostic only",
    }
    lines = [
        f"**{scope[mode]}** · {label(data['role'])} · {device}",
        "",
        f"Plan SHA-256: {label(data['plan_sha256'])}",
        "",
    ]
    if summary:
        s = data["startup"]
        lines += [
            f"{label(s['date_utc'])} UTC · preflight {number(s['preflight_ms'])} ms · "
            f"corpus verification and staging {number(s['corpus_verification_and_staging_ms'])} ms",
            "",
        ]
    else:
        lines += ["Study preflight and staging not reported.", ""]
    if mode != SMOKE:
        lines += [
            "Paired speaker bootstrap: positive savings favor the candidate; positive WER change is worse. "
            "Each arm uses its own timed matches, one median per word across passes.",
            "",
        ]
    primary = reports.get("480")
    if mode != FULL or not summary or len(reports) == 1:
        lines += ["**No shorter-delay decision from this file.** Default: 480 ms.", ""]
    else:
        lines += [
            "**Delay decision:** only a passing delay gate admits that arm at that delay. "
            "Otherwise retain 480 ms. No automatic selection or release claim.",
            "",
        ]
        require(all(a["speaker_gate"] is True for a in primary["arms"].values()))
        decisions = []
        for arm in primary["arms"]:
            admitted = [str(ms) for ms in DELAYS[1:] if reports[str(ms)]["vs_480"][arm]["delay_gate"]]
            decisions.append([label(arm), ", ".join(admitted) or "none · retain 480"])
        lines += table("Reported delay gates", ["Arm", "Admitted shorter delays (ms)"], decisions, "##")
    for key in sorted(reports, key=int, reverse=True):
        d = reports[key]
        require(str(d["delay_ms"]) == key and all(d[k] == data[k] for k in ("mode", "role", "plan_sha256")))
        require(primary is None or d["arms"].keys() == primary["arms"].keys())
        lines += block(d, primary)
    return lines


def visit(data):
    t = data["timing"]
    slot, pos = count(data["slot"]), count(data["last_position"])
    packets = count(t["packet_jitter_ms"]["n"])
    require(slot < 4 and ((packets == 800 and pos < 8192) or (packets == 45000 and pos >= 8192)))
    scope = "16 s development only" if packets == 800 else "900 s AMI channel · proxy word ends"
    return [
        f"## Single soak visit {slot} · {scope}",
        "",
        f"{packets} paced 20 ms packets · {data['words']['unconsumed_samples']} unconsumed samples.",
        "",
        "No population interval, delay decision or four-visit audit. Device, model delay and cold startup "
        "not in visit report. Visit setup includes initialization and burst warmup, unlike speaker setup.",
        "",
        f"Attempt SHA-256: {label(data['raw_sha256'])}",
        "",
        *measures({data["arm"]: dict(t, words=data["words"])}, 1),
        f"Trailing edits after last exact match: {count(data['words']['tail_errors'])}. "
        f"Last position {pos} · input origin to final {number(data['elapsed_input_to_final_ms'])} ms · "
        f"allocated / reserved drift (bytes) {number(data['allocated_drift_bytes'], 0)} / "
        f"{number(data['reserved_drift_bytes'], 0)}",
        "",
    ]


def render(path):
    roots = [path.parent]
    if path.parent.name.isdecimal():
        roots.append(path.parent.parent)
    for root in roots:
        for name in ("FAILED", "INCOMPLETE", "failure.json"):
            marker = root / name
            if marker.exists() or marker == path:
                if name == "failure.json":
                    check_status(json.loads(marker.read_bytes()))
                raise RuntimeError("FAILED" if name == "FAILED" else "INCOMPLETE")
    data = json.loads(path.read_bytes())
    check_status(data)
    lines = visit(data) if "slot" in data else speakers(data, path)
    return "\n".join(
        [
            "# Local paced speech · word delivery and accuracy",
            "",
            *lines,
            "## Reading the measurements",
            "",
            "Word latency is signed client receipt of the final committed part minus annotated word end, "
            "including model delay. First events start at input origin; finalization starts at input end. "
            "A dash means unavailable or not applicable, never zero.",
            "",
            "WER = (substitutions + insertions + deletions) / reference words. Missed ends are "
            "eligible reference ends without an exact match. End coverage excludes words without timing. "
            "Late means over 80 ms, excluding prefill and drain. Backlog is in ticks.",
            "",
            "Input drops: the producer requires every packet and zero unconsumed samples before scoring. "
            "No independent drop count or raw-log verification here. Local only; no network or external ranking.",
            "",
        ]
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="new Markdown file (default: stdout)")
    args = parser.parse_args(argv)
    failed = False
    try:
        text = render(args.input)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RuntimeError) as exc:
        failed = True
        status = "FAILED" if str(exc) == "FAILED" else "INCOMPLETE"
        text = f"# {status} · no score\n\nMissing, failed or inconsistent evidence. No delay decision.\n"
    if args.output:
        if args.input.resolve() == args.output.resolve():
            parser.error("output must differ from input")
        try:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except OSError as exc:
            parser.error(str(exc))
    else:
        sys.stdout.write(text)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
