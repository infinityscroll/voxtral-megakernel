"""Opt-in Linux GPU build of the stock audio.cpp CLI and a local BF16 GGUF."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import struct
import subprocess
import time

from vox.assets import FILES, MODEL_DIR, ROOT, check_model, digest, load, save
from vox.contract import REV

MANIFEST = ROOT / "manifests/competitors.json"
PIN = load(MANIFEST)["sources"]["audio-cpp"]
CLI = "build/bin/audiocpp_cli"
CONVERTER = "build/bin/audiocpp_gguf"
GGUF = "voxtral-bf16.gguf"


def gpu():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("requires Linux x86_64 and one approved SM120 GPU")
    keys = "name,compute_cap,uuid,driver_version,memory.used,memory.total,temperature.gpu,clocks.sm,clocks.mem,power.draw"
    lines = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + keys, "--format=csv,noheader"], text=True, timeout=20
    ).splitlines()
    if len(lines) != 1:
        raise RuntimeError("one physical GPU required")
    info = dict(zip(keys.split(","), next(csv.reader(lines, skipinitialspace=True)), strict=True))
    if info["compute_cap"] != "12.0" or info["name"] not in (
        "NVIDIA GeForce RTX 5090", "NVIDIA RTX PRO 6000 Blackwell Server Edition"
    ):
        raise RuntimeError(f"unsupported GPU: {info['name']}")
    return info


def verify_tensors(weights, gguf):
    """Compare every BF16 payload by *logical* name, not GGUF's short physical aliases.

    Only the GGUF v3 subset emitted by the pinned converter. Both inputs are local,
    after check_model() and conversion; this is not a reader for arbitrary models.
    """
    with weights.open("rb") as src, gguf.open("rb") as dst:
        header = json.loads(src.read(int.from_bytes(src.read(8), "little")))
        header.pop("__metadata__", None)
        base = src.tell()

        def number(size=4):
            return int.from_bytes(dst.read(size), "little")

        def string():
            return dst.read(number(8)).decode()

        magic, version, count, fields = struct.unpack("<4sIQQ", dst.read(24))
        if (magic, version, count) != (b"GGUF", 3, len(header)) or not count:
            raise ValueError("GGUF v3 tensor count mismatch")
        names, ranks, shapes = [], [], []
        for _ in range(fields):
            key, kind, n = string(), number(), 1
            if kind == 9:  # array
                kind, n = number(), number(8)
            if kind == 8:  # string
                values = [string() for _ in range(n)]
                if key == "audiocpp.tensor_names":
                    names = values
            elif key == "audiocpp.tensor_ranks" and kind == 5:
                ranks = [number() for _ in range(n)]
            elif key == "audiocpp.tensor_shapes" and kind == 11:
                shapes = [number(8) for _ in range(n)]
            else:
                dst.seek(n * {0: 1, 4: 4, 10: 8}[kind], 1)
        if len(names) != count or set(names) != header.keys():
            raise ValueError("logical GGUF names differ from safetensors")
        if ranks != [len(header[k]["shape"]) for k in names] or shapes != [d for k in names for d in header[k]["shape"]]:
            raise ValueError("logical GGUF shapes differ from safetensors")
        offsets = {}
        for name in names:
            string()  # physical alias
            dims = [number(8) for _ in range(number())]
            # ggml reverses axes and drops trailing singleton dimensions.
            shape = header[name]["shape"] or [1]
            dims += [1] * (len(shape) - len(dims))
            if number() != 30 or header[name]["dtype"] != "BF16" or dims[::-1] != shape:
                raise ValueError(f"wrong type or shape: {name}")
            offsets[name] = number(8)
        start = (dst.tell() + 31) // 32 * 32
        for name, offset in offsets.items():
            item = header[name]
            lo, hi = item["data_offsets"]
            if hi - lo != 2 * math.prod(item["shape"]):
                raise ValueError(f"wrong tensor length: {name}")
            src.seek(base + lo)
            dst.seek(start + offset)
            while lo < hi:
                size = min(8 << 20, hi - lo)
                raw = src.read(size)
                if len(raw) != size or raw != dst.read(size):
                    raise ValueError(f"GGUF tensor bytes changed: {name}")
                lo += size
        return count


def build(work, jobs):
    work.mkdir(parents=True)
    src, out, sidecars = work / "src", work / "build", work / "sidecars"
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")).resolve()
    record = dict(status="INCOMPLETE", source=PIN["revision"], model_revision=REV,
                  manifest_sha256=digest(MANIFEST), builder_sha256=digest(__file__), commands=[])
    started = time.monotonic()
    with (work / "build.log").open("x") as log:
        def run(*args, capture=False):
            cmd = list(map(str, args))
            record["commands"].append(cmd)
            print("+", shlex.join(cmd), flush=True)
            print("+", shlex.join(cmd), file=log, flush=True)
            result = subprocess.run(cmd, check=True, cwd=work, text=True, stderr=log,
                                    stdout=subprocess.PIPE if capture else log,
                                    env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
            if capture:
                print(result.stdout, file=log, flush=True)
                return result.stdout.strip()

        try:
            record["gpu"] = gpu()
            check_model()
            record["input_sha256"] = FILES
            cc = shutil.which("gcc-13") or shutil.which("gcc")
            cxx = shutil.which("g++-13") or shutil.which("g++")
            if not cc or not cxx or any(run(c, "-dumpversion", capture=True) != "13" for c in (cc, cxx)):
                raise RuntimeError("install GCC and G++ 13")
            record["nvcc"] = run(cuda / "bin/nvcc", "--version", capture=True)
            if "release 13.2," not in record["nvcc"]:
                raise RuntimeError("set CUDA_HOME to the CUDA 13.2 toolkit")
            run("cmake", "--version")
            run("git", "init", "-q", src)
            run("git", "-C", src, "fetch", "--depth=1", PIN["repo"] + ".git", PIN["revision"])
            run("git", "-C", src, "checkout", "-q", "--detach", "FETCH_HEAD")
            if run("git", "-C", src, "rev-parse", "HEAD", capture=True) != PIN["revision"]:
                raise ValueError("wrong source revision")
            run("git", "-C", src, "diff", "--quiet", "HEAD", "--")
            for path, sha in PIN["source_sha256"].items():
                if digest(src / path) != sha:
                    raise ValueError("source mismatch: " + path)
            run("cmake", "-S", src, "-B", out, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
                f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}", f"-DCMAKE_CUDA_HOST_COMPILER={cxx}",
                f"-DCMAKE_CUDA_COMPILER={cuda}/bin/nvcc", f"-DCUDAToolkit_ROOT={cuda}",
                "-DCMAKE_CUDA_ARCHITECTURES=120", "-DENGINE_ENABLE_CUDA=ON", "-DENGINE_ENABLE_CUDA_GRAPHS=ON",
                "-DAUDIOCPP_MODEL_SET=custom", "-DAUDIOCPP_MODELS=voxtral_realtime",
                "-DAUDIOCPP_DEPLOYMENT_BUILD=ON", f"-DAUDIOCPP_VERSION={PIN['tag']}",
                "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON")
            if not any("sm_120a" in row["command"] and "GGML_CUDA_USE_GRAPHS" in row["command"]
                       for row in load(out / "compile_commands.json")):
                raise ValueError("missing sm_120a / graph compile flags")
            run("cmake", "--build", out, "--parallel", jobs, "--target", "audiocpp_cli", "audiocpp_gguf")
            record["version"] = run(work / CLI, "--version", capture=True)
            if not all(s in record["version"] for s in ("git: " + PIN["revision"][:7],
                                                         "build: Release, gcc 13.", "backends: cpu,cuda")):
                raise ValueError("unexpected CLI build identity")
            run("ldd", work / CLI)
            # --root embeds files recursively. Never point it at an arbitrary cache.
            sidecars.mkdir()
            for name in FILES:
                if name.endswith(".json"):
                    shutil.copyfile(MODEL_DIR / name, sidecars / name)
            weights = MODEL_DIR / "model.safetensors"
            conversion = time.monotonic()
            run(work / CONVERTER, "--input", weights, "--root", sidecars, "--type", "bf16",
                "--family", "voxtral_realtime", "--model-spec", src / "model_specs/voxtral_realtime.json",
                "--output", work / GGUF)
            record["conversion_s"] = time.monotonic() - conversion
            record["inspect"] = run(work / CONVERTER, "--inspect", work / GGUF, capture=True)
            if not {"embedded_sidecar_count=5", "model_spec_family=voxtral_realtime"}.issubset(record["inspect"].splitlines()):
                raise ValueError("missing GGUF spec or sidecars")
            record["verified_bf16_tensors"] = verify_tensors(weights, work / GGUF)
            record["sha256"] = {f: digest(work / f) for f in (CLI, CONVERTER, GGUF, "build/compile_commands.json", "build/CMakeCache.txt")}
            record["status"] = "BUILT"
        except BaseException as exc:
            record["failure"] = repr(exc)
            raise
        finally:
            record["elapsed_s"] = time.monotonic() - started
            save(work / "build.json", record)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path, help="new directory outside the checkout")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    if args.jobs < 1:
        ap.error("--jobs must be positive")
    build(args.work.resolve(), args.jobs)
