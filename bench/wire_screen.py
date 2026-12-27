"""Reconstruct the Board B vLLM choice and two pre-study loopback visits offline."""

import json
from pathlib import Path

from . import wire_audit as audit, word_score
from .evidence import require
from .wire_pair import digest, load, PLAN, STUDY, speakers, validate_server, visits, wire

BOARD = Path(__file__).resolve().parents[1] / "results/live/board-b"
CHOICE = "88aafb9d241ea01ecc1eacfd4e68fce1dc48578f8f855880b9877c3ef2f02333"


def select(rows):
    require([x["mode"] for x in rows] == PLAN["modes"], "missing graph setting")
    best = rows[0]
    require(best["complete"], "missing combined mode")
    for candidate in rows[1:]:
        if (
            candidate["complete"]
            and candidate["p95"] <= best["p95"] - 10
            and candidate["errors"] <= best["errors"]
            and candidate["deletions"] <= best["deletions"]
        ):
            best = candidate
    return best["mode"]


def inspect(root=BOARD):
    folder = root / "vllm"
    lock = root / "chosen/lock.json"
    reference = folder / "reference.json"
    ref = load(reference)
    require(
        len(ref) == 45
        and digest(reference) == "36a7d0beaa0cf0851584165cb0a9f6382de306da066d21add23bc84e22ceffea",
        "wrong slice",
    )
    choice = folder / "mode-selection.json"
    require(digest(choice) == CHOICE, "different selection receipt")
    rows = []
    for name in ("combined", "FULL_DECODE_ONLY", "PIECEWISE-fresh"):
        path = folder / name / "slice.json"
        row = load(path)
        server = load(path.with_name("vllm-server.json"))
        if name == "combined":
            # Recorded before optional profiler support. Bind only this specific receipt
            # and check the original argv. It is never accepted for a current visit.
            require(
                row["server_sha256"]
                == "9f088627379aae546355489fe2c7e0de7c52921d262e9e9a7054ebb92d1c7631"
                and server["launcher_sha256"]
                == "ee67f3e290dec3888f32f63d86f9c67fbaa82198c6df02a25534b06ed2e9ba1c"
                and "trace" not in server
                and server["argv"] == wire.server_args(server),
                "different historical combined record",
            )
        else:
            wire.check_launch(server)
            require(server["trace"] is False, "profiled development run")
        require(
            row["server"] == server
            and row["server_sha256"] == digest(path.with_name("vllm-server.json"))
            and server["performance_mode"] == "interactivity"
            and not server["metrics"]
            and server["model_sha256"] == wire.NATIVE
            and server["versions"]["vllm"] == "0.36.0"
            and server["hardware_role"] == "development"
            and row["samples"] == 256_000
            and row["decoded_f32le_sha256"] == row["pcm_f32le_sha256"] == speakers.DEV_PCM
            and row["delay_ms"] == 480
            and row["complete"]
            and not row["dropped_samples"]
            and row["usage"]["completion_tokens"] == 210
            and row["reference_sha256"] == digest(reference),
            "wrong development server, PCM or clock",
        )
        score = word_score.score(ref, row["events"], row["origin_ns"], row["final_text"], row["samples"])
        audit.same(row["score"], score, "changed graph screen score")
        rows.append(
            dict(
                mode=server["graph_request"],
                p95=score["latency_ms"]["p95"],
                errors=score["word_errors"],
                deletions=score["deletions"],
                complete=score["complete"],
                sha256=digest(path),
            )
        )
    selected = select(rows)
    audit.same(
        load(choice),
        dict(
            selected=selected,
            visits=rows,
            driver=digest(audit.pair.__file__),
            plan=digest(STUDY),
            vox_lock=digest(lock),
        ),
        "mode selection changed",
    )
    output = {}
    sample = dict(id="ami-IN1001-A", samples=256_000, pcm_f32le_sha256=speakers.DEV_PCM)
    for slot, name in enumerate(visits()[:2]):
        base = root / "wire/debug" / str(slot)
        server = load(base / "server.json")
        validate_server(server, name, lock)
        if name == audit.VLLM:
            require(server["graph_request"] == selected, "wrong pilot mode")
        d = base / "wire"
        receipt = load(d / "receipt.json")
        require(
            receipt["server"] == server
            and receipt["arm"] == name
            and receipt["visit"] == slot
            and receipt["short"]
            and receipt["plan"] == digest(STUDY)
            and receipt["status"] == "COMPLETE",
            "wrong pilot visit",
        )
        (item,) = receipt["records"]
        path = d / "ami-IN1001-A.json.gz"
        require(item["file"] == path.name and item["sha256"] == digest(path), "pilot record drift")
        warm = audit.read(d / "warm.json.gz")
        audit.request(warm, audit.WARM, name, server, None)
        run = audit.read(path)
        audit.chain(
            receipt["start"],
            warm["connect_ns"],
            warm["final_ns"],
            run["connect_ns"],
            run["final_ns"],
            receipt["end"],
        )
        times = audit.request(run, sample, name, server, ref)
        output[name] = dict(
            committed_ms=run["score"]["latency_ms"],
            errors=run["score"]["word_errors"],
            deletions=run["score"]["deletions"],
            wire_ordinal_ms=wire.describe(times),
            over_80_ms=sum(t > 80 for t in times),
        )
    return dict(
        selected=selected,
        development_screen=rows,
        loopback=output,
        scope="One 16 s development slice. No native ID, release or replay inference from wire logs.",
    )


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2, allow_nan=False))
