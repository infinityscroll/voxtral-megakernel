"""File timer. Launched only by replicate.sh in the archived candidate environment."""

import copy
from pathlib import Path
import subprocess
import sys
import time

import torch

from bench import cohort
from bench.compare import append, telemetry
from bench.evidence import require
from bench.retest import extension
from bench.retest_metrics import arm_binary
from vox.assets import ROOT, RUN, digest, identity, load, save
from vox.runtime import Study


@torch.inference_mode()
def measure(stamp):
    root = ROOT.parent
    dest = root / "files"
    require(
        ROOT == Path.cwd() == root / "candidate"
        and RUN == ROOT / "run"
        and Path(sys.prefix) == ROOT / ".venv",
        "not in the isolated candidate environment",
    )
    require(digest(dest / "manifest.json") == stamp, "comparison changed")
    meta = load(dest / "manifest.json")
    require(
        digest(root / "design.json") == meta["design_sha256"]
        and digest(root / "cohort.json") == meta["cohort_sha256"],
        "registration changed",
    )
    design = load(root / "design.json")
    for role, label in (("first", "incumbent"), ("candidate", "candidate")):
        proof = meta[label]
        (path,) = (root / role / ".build/current").glob("_vox*.so")
        require(
            path.resolve(strict=True) == root / proof["library"]
            and digest(path) == proof["binary_sha256"],
            "executable changed",
        )
        require(
            digest(root / role / "run/environment.json") == proof["environment_sha256"], "plan changed"
        )
    import _vox

    require(
        Path(_vox.__file__).resolve() == root / meta["candidate"]["library"]
        and identity()
        == dict(
            device=meta["device"],
            binary_sha256=meta["runner_binary"],
            revision=meta["revision"],
            model_revision=meta["model_revision"],
        ),
        "wrong live executable, model or device",
    )
    uuid = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    require(
        uuid.strip() == "GPU-" + load(RUN / "control-inventory.json")["hardware"]["uuid"],
        "device changed since qualification",
    )
    inputs = list(cohort.clips())
    require([clip for clip, _ in inputs] == load(root / "cohort.json")["clips"], "different audio")
    study = Study(meta["factor"])
    study.capture()
    selected = study.native
    # Match the historical file boundary: same model, packing, controller and allocations.
    incumbent = copy.copy(selected)
    incumbent.plan = extension(root / meta["incumbent"]["library"], "incumbent", meta["factor"])
    incumbent.graphs = {}
    incumbent.graph_limit = 0
    for role, engine in (("first", incumbent), ("candidate", selected)):
        require(
            engine.plan.info() == load(root / role / "run/environment.json")["capacity"],
            "loaded plan differs from qualification",
        )
    for (clip, path), passes in zip(inputs, design["schedule"], strict=True):
        sample = telemetry()
        require(sample, "missing device telemetry")
        append(dest / "telemetry.jsonl", dict(clip_id=clip["id"], sample=sample))
        reference = None
        for rep, order in enumerate(passes, -1):
            for j, mode in enumerate(order):
                study.native = incumbent if mode == "incumbent" else selected
                code = "full" if mode == "incumbent" else mode
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                row = study.run(code, path)
                torch.cuda.synchronize()
                ms = (time.perf_counter_ns() - start) * 1e-6
                require(row["mode"] == code, "wrong execution mode")
                row.update(
                    mode=mode,
                    manifest_sha256=stamp,
                    binary_sha256=arm_binary(meta, mode),
                    clip_id=clip["id"],
                    sha256=clip["sha256"],
                    rep=rep,
                    order=j,
                    latency_ms=ms,
                )
                append(dest / "timings.jsonl", row)
                output = (row["ids"], row["text"], row["stop"], row["positions"], row["audio_rows"])
                if reference is None:
                    reference = output
                require(output == reference, f"parity failed on {clip['id']} at pass {rep}, arm {mode}")
        print("completed", clip["id"], flush=True)
    save(
        dest / "runtime.json",
        dict(
            manifest_sha256=stamp,
            graph_capture_ms=study.capture_ms,
            load_and_verify_ms=study.load_and_verify_ms,
            pack_and_allocate_ms=study.pack_and_allocate_ms,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        ),
    )


if __name__ == "__main__":
    measure(sys.argv[1])
