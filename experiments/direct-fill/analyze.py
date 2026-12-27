import json, os, statistics as st, collections, hashlib, csv
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "results/live/board-b/chosen"


def read(name):
    b = (root / name).read_bytes()
    print(name, hashlib.sha256(b).hexdigest())
    return json.loads(b)


times = read("resident/summary.json")["timings"]
width = [min(753, 156 + 4 * t) for t in range(1, 201)]
unit = 2 * 32 * 32 * 64 * 2  # K,V; layers, heads, lanes; BF16 bytes
for phase, ws in [("fill", width[:149]), ("full", width[149:])]:
    print(
        phase,
        "gather read+write B",
        2 * unit * sum(ws),
        "append read+write B",
        2 * unit * 4 * len(ws),
        "gather MiB/tick",
        2 * unit * st.mean(ws) / 2**20,
    )
print(
    "Per-tick means ms: encoder GPU union, encoder kernels time, encoder memset time, encoder host, decoder GPU union, phase wall per tick. Counts = encoder kernels:frequency."
)
import argparse

parser = argparse.ArgumentParser(
    description="Verify the two recorded profiles and create a new tick CSV"
)
parser.add_argument("output", type=Path)
with parser.parse_args().output.open("x", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        "encoder tick cols graph_id encoder_gpu_union_ns encoder_kernels gather_payload_read_plus_write_bytes".split()
    )
    for a in ("exact", "fused"):
        p = read(f"trace/live-{a}-full-cached.profile.json")
        audio = read(f"trace/live-{a}-full-cached.json")["audio"]
        assert p["status"] == "OK" and not p["issues"]
        assert (
            audio["prefix_positions"],
            audio["captures"],
            audio["fill_replays"],
            audio["ring_bytes"],
        ) == (156, 150, 149, unit * 753)
        assert read(f"{a}/audio-graph-trace.json")["kernel_nodes_per_replay"] == (
            867 if a == "fused" else 1802
        )
        t = times[a + "/full/cached"]
        print(
            "resident median block means (ms), fill/full", t["median_first149_ms"], t["median_last51_ms"]
        )
        rows = [d for d in p["decisions"] if d["section"] == "steady"]
        assert len(rows) == 200
        enc = [r["phases"]["encoder"] for r in rows]
        ids = []
        for i, (c, e) in enumerate(zip(width, enc), 1):
            (gid,) = e["graph_ids"]
            ids.append(gid)
            assert e["graph_launches"] == 1 and e["memsets"] == 64
            writer.writerow((a, i, c, gid, e["gpu_union_ns"], e["kernels"], 2 * unit * c))
        assert len(set(ids[:149])) == 149 and len(set(ids[149:])) == 1 and ids[-1] not in ids[:149]
        for phase, q in p["steady_by_encoder_window"].items():
            e = q["phases"]["encoder"]
            g = e["gpu"]
            n = q["decisions"]
            sub = enc[q["first"] - 1 : q["last"]]
            assert n == len(sub) and sum(v["gpu_union_ns"] for v in sub) == g["union_ns"]
            assert g["copy_bytes"] == {"H2D": 2048 * n}
            print(
                a,
                phase,
                *[
                    round(x / n / 1e6, 6)
                    for x in (
                        g["union_ns"],
                        g["union_by_kind_ns"]["kernel"],
                        g["union_by_kind_ns"]["memset"],
                        e["host_ns"],
                        q["phases"]["decoder"]["gpu"]["union_ns"],
                        q["wall_ns"],
                    )
                ],
                dict(collections.Counter(v["kernels"] for v in sub)),
            )
        for k in [0, 1, 2, 3, "8n", "8n+4", "752", "753"]:
            sub = [
                e
                for c, e in zip(width, enc)
                if (isinstance(k, int) and c < 753 and (c - 160) // 152 == k)
                or (k == "8n" and c < 752 and c % 8 == 0)
                or (k == "8n+4" and c % 8 == 4)
                or str(c) == k
            ]
            print(
                k,
                len(sub),
                round(st.mean(e["gpu_union_ns"] for e in sub) / 1e6, 6),
                dict(collections.Counter(e["kernels"] for e in sub)),
            )
