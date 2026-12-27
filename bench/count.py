"""Direct CUPTI cross-check of the profiler exports. Not a timing run."""

import argparse
import ctypes as c
import torch
from vox.assets import ROOT, RUN, identity, load, save
from vox.runtime import CACHED, Study, encode, prefill
from vox.assets import cases


class Counts(c.Structure):
    _fields_ = [
        (k, c.c_uint64)
        for k in (
            "kernels",
            "cooperative",
            "vox_step",
            "graph_nodes",
            "child",
            "copies",
            "memsets",
            "dropped",
            "stream",
            "context",
            "device",
            "cooperative_api",
            "graph_api",
            "union_ns",
            "uncorrelated",
        )
    ]


def flush(lib):
    torch.cuda.synchronize()
    out = Counts()
    rc = lib.flush_count(c.byref(out))
    if rc:
        raise RuntimeError(f"CUPTI flush error {rc}")
    return {k: getattr(out, k) for k, _ in out._fields_}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--factor", type=int, required=True)
    args = parser.parse_args()
    s = Study(args.factor)
    s.capture()
    clip, path = next(cases("debug"))
    projected = encode(s.model, s.processor, path)
    state = prefill(s.model, projected, s.t_cond)
    first = int(state.logits.argmax())
    engine = s.native
    torch.cuda.synchronize()
    lib = c.CDLL(str(RUN / "count.so"))
    if rc := lib.init_count():
        raise RuntimeError(f"CUPTI start error {rc}")
    doc = dict(
        **identity(),
        factor=args.factor,
        clip=clip["id"],
        clip_sha256=clip["sha256"],
        modes={},
        status="INCOMPLETE",
        scope="separate synchronized per-step capture, Toolkit CUPTI activity API",
    )
    dest = RUN / "cupti.json"
    if dest.exists():
        raise FileExistsError(dest)
    checks = [("full", 1), ("layerwise", 26), ("graph", 159), ("graph-layer", 26)]
    if engine.extra:
        checks.append(("graph-compact", 133))
    for mode, n in checks:
        trace = load(RUN / "traces" / (mode + ".json"))
        if any(
            doc[k] != trace[k]
            for k in ("device", "revision", "binary_sha256", "model_revision", "factor", "clip_sha256")
        ):
            raise ValueError("Nsight log mismatch")
        engine.start(state.cache, first, CACHED)
        rows = []
        ids = [first]
        graph = mode.startswith("graph")
        doc["modes"][mode] = dict(ids=ids, steps=rows)
        for p in trace["positions"]:
            engine.stage(projected[0, p])
            flush(lib)
            engine.step(mode, p)
            count = flush(lib)
            ids.append(int(engine.ctrl[0]))
            rows.append(dict(p=p, **count))
            if (
                count["kernels"] != n
                or count["graph_api"] != int(graph)
                or count["cooperative_api"] != (0 if graph else n)
                or count["graph_nodes"] != (n if graph else 0)
                or count["vox_step"] != (0 if mode in ("graph", "graph-compact") else n)
                or (not graph and count["cooperative"] != n)
                or count["child"]
                or count["uncorrelated"]
                or count["copies"]
                or count["memsets"]
                or count["dropped"]
            ):
                save(dest, doc)
                raise AssertionError((mode, p, count))
        if ids != trace["ids"] or not rows:
            raise AssertionError("cross-check token mismatch")
        print(
            mode, len(rows), sum(r["kernels"] for r in rows), "kernels; no dropped records", flush=True
        )
        save(dest, doc)
    doc["status"] = "PASS"
    save(dest, doc)


if __name__ == "__main__":
    main()
