"""Independent 13-call control. Do not add these bytes to the historical comparison."""

import argparse
import ctypes as ct
from pathlib import Path
import torch

from vox.assets import cases, identity, save, load, digest
from vox.runtime import Native, Study, encode, prefill, CACHED, prompt, time_vector, pack
from bench.count import flush
from bench.evidence import qualification, require
from bench.validate import check_state, cyclic_source, fill


class WithPairs(Native):
    @property
    def extra(self):
        return super().extra + ("layer-pair", "graph-pair")


@torch.inference_mode()
def verify(proof, dest):
    meta, _ = qualification(proof)
    require(dict(**identity(), factor=3) == meta, "build identity")
    if dest.exists():
        raise FileExistsError(dest)
    s = Study(3)
    model = s.model
    x = encode(model, s.processor, next(cases("debug"))[1])
    teacher = s.run("stock", projected=x)["ids"]
    doc = dict(**meta, driver=digest(Path(__file__)), status="INCOMPLETE", records=[], counts={})
    save(dest, doc)
    # Independent forced histories. Reuse the original per-tensor gate, old/future
    # bit guards and debug/release comparisons for both new partitions as well.
    for delay in (6, 5, 4, 3):
        tc = time_vector(model, delay)
        if delay == 6:
            weights = s.weights
        else:
            gain = s.weights[2].clone()
            for k, layer in enumerate(model.model.language_model.layers):
                gain[3 * k + 2].copy_((1 + layer.ada_rms_norm(tc))[0])
            weights = (*s.weights[:2], gain, s.weights[3])
        tapped = WithPairs(weights, 3, True)
        release = WithPairs(weights, 3)
        for e in (tapped, release):
            for mode in ("graph", "graph-layer", "graph-compact", "graph-pair"):
                e.capture(mode)
        start = 0
        state = None
        for p in [len(prompt(delay)), 127, 128] + ([1023, 8191, 8192, 8193] if delay == 6 else []):
            state = fill(model, x, teacher, p, tc, delay, start, state)
            ids, rows = cyclic_source(x, teacher, p, 1, delay)
            current = []
            state = check_state(
                p,
                int(ids[0, 0]),
                rows[0, 0],
                state,
                tc,
                tapped,
                release,
                weights,
                dict(model=model, records=current),
            )
            for r in current:
                r["delay"] = delay
            doc["records"] += current
            save(dest, doc)
            if any(r["failed"] for r in current):
                raise ValueError(f"failed at delay={delay}, p={p}")
            start = p + 1
            print("verified", delay, p, flush=True)
        del tapped, release
    s.native.capture("graph-pair")
    prefix = prefill(model, x, s.t_cond)
    lib = ct.CDLL(str(proof / "count.so"))
    require(lib.init_count() == 0, "failed to enable CUPTI")
    doc["cupti_sha256"] = digest(proof / "count.so")
    for mode in ("layer-pair", "graph-pair"):
        s.native.start(prefix.cache, teacher[0], CACHED)
        replay = mode == "graph-pair"
        steps = []
        ids = [teacher[0]]
        for p in range(CACHED, CACHED + len(teacher) - 1):
            s.native.stage(x[0, p])
            flush(lib)
            s.native.step(mode, p)
            c = flush(lib)
            ids.append(int(s.native.ctrl[0]))
            require(
                c["vox_step"] == c["kernels"] == 13
                and c["graph_api"] == int(replay)
                and c["cooperative_api"] == 13 * int(not replay)
                and c["graph_nodes"] == 13 * int(replay)
                and (replay or c["cooperative"] == 13)
                and c["device"] == 0
                and c["union_ns"] > 0
                and not any(c[k] for k in ("copies", "memsets", "dropped", "child", "uncorrelated")),
                "bad CUPTI count",
            )
            steps.append(dict(p=p, **c))
        require(ids == teacher and len(steps) > 1, "token drift")
        doc["counts"][mode] = dict(ids=ids, steps=steps)
    doc["status"] = "PASS"
    save(dest, doc)
    print(
        "PASS", len(doc["records"]), "checks, controls", list(doc["counts"]), len(steps), "speech ticks"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--proof", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    verify(a.proof, a.out)
