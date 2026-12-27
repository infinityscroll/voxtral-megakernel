"""Pin accumulation order to the observed PyTorch build, one primitive at a time."""

import argparse
import ctypes as c
import torch
import torch.nn.functional as nn
from vox.runtime import B, H, K, R, V, W, F, D, Q, configure, permute_matrix
from vox.assets import RUN, save, digest


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--skip-dense", action="store_true")
    ap.add_argument(
        "--all-lengths", action="store_true", help="one synthetic case per valid history length"
    )
    opt = ap.parse_args()
    configure()
    torch.manual_seed(2602)
    lib = RUN / (opt.tag + ".so")
    loader = c.CDLL(str(lib))
    for f in (loader.dense_ops, loader.attn_ops):
        f.argtypes = [c.c_void_p] * 3 + [c.c_int] * 2
        f.restype = None

    def rnd(*shape):
        return torch.randn(shape, device="cuda", dtype=B)

    log = dict(
        device=torch.cuda.get_device_name(),
        binary=digest(lib),
        dense=[],
        attention=[],
        local_attention=[],
        seed=2602,
    )

    def summary(x, y):
        return dict(
            elements=x.numel(),
            different=int((x != y).sum()),
            max_abs=(x.float() - y.float()).abs().max().item(),
        )

    for m, n in [] if opt.skip_dense else [(D, 0), (Q, D), (K, D), (D, Q), (F, D), (D, F), (F, -1)]:
        mat = rnd(m, n) if n > 0 else rnd(m)
        packed = permute_matrix(mat) if n > 0 else mat
        test = []
        ref = []
        for _ in range(125):
            x = rnd(1, 1, n if n > 0 else m)
            if n > 0:
                r = nn.linear(x, mat)
            elif n == -1:
                r = nn.silu(x)
            else:
                r = (
                    x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1.0e-5)
                ).bfloat16() * mat
            y = torch.empty_like(r)
            inp = permute_matrix(x) if n > 0 else x
            loader.dense_ops(packed.data_ptr(), inp.data_ptr(), y.data_ptr(), m, n)
            test.append(y)
            ref.append(r)
        record = dict(m=m, n=n, **summary(torch.cat(test), torch.cat(ref)))
        log["dense"].append(record)
        print("dense", record, flush=True)
    kv = rnd(2, W, K)
    buf = rnd(D + Q + 2 * K + Q + F)
    scores = rnd(H, W)
    v = kv[1].view(K // 8, W, 8).transpose(0, 1).reshape(W, K)
    arg = (buf.data_ptr(), kv.data_ptr(), scores.data_ptr())
    out = buf[D + Q + 2 * K : D + 2 * Q + 2 * K]
    samples = (1, 38, 39, 40, 48, 59, 60, 61, 64, 68, 69, 71, 128, 129, 500, 1024, 4096, 8191, 8192)
    for length in range(1, W + 1) if opt.all_lengths else samples:
        keys = kv[0, :length].view(length, 8, R).transpose(0, 1).repeat_interleave(4, 0).unsqueeze(0)
        values = v[:length].view(length, 8, R).transpose(0, 1).repeat_interleave(4, 0).unsqueeze(0)
        test = [[], [], []]
        ref = [[], [], []]
        for _ in range(1 if opt.all_lengths else 32 if length <= 128 else 5):
            q = rnd(1, H, 1, R)
            s = (q @ keys.transpose(2, 3)) * (R**-0.5)
            p = nn.softmax(s, dim=-1, dtype=torch.float32).to(B)
            y = p @ values
            buf[D : D + Q].copy_(q.flatten())
            if length <= 128:
                loader.attn_ops(*arg, length - 1, 2)
                log["local_attention"].append(
                    dict(length=length, **summary(permute_matrix(out, inverse=True), y.flatten()))
                )
            loader.attn_ops(*arg, length - 1, 1)
            test[0].append(scores[:, :length].clone())
            ref[0].append(s.view(H, length))
            loader.attn_ops(*arg, length - 1, 0)
            test[1].append(permute_matrix(out, inverse=True))
            ref[1].append(y.flatten())
            scores[:, :length].copy_(s.view(H, length))
            loader.attn_ops(*arg, length - 1, 0)
            test[2].append(permute_matrix(out, inverse=True))
            ref[2].append(y.flatten())
        row = dict(length=length)
        for key, a, b in zip(("scores", "attention", "context_on_reference_scores"), test, ref):
            row[key] = summary(torch.cat(a), torch.cat(b))
        log["attention"].append(row)
        if not opt.all_lengths or not length % 1024:
            print(length, *(row[k]["different"] for k in list(row)[1:]), flush=True)
    log["totals"] = {
        key: dict(
            elements=sum(a[key]["elements"] for a in log["attention"]),
            mismatches=sum(a[key]["different"] for a in log["attention"]),
            lengths_with_mismatch=sum(a[key]["different"] != 0 for a in log["attention"]),
            worst_abs=max(a[key]["max_abs"] for a in log["attention"]),
        )
        for key in ("scores", "attention", "context_on_reference_scores")
    }
    print(log["totals"], flush=True)
    matched = all(row["different"] == 0 for row in log["dense"] + log["local_attention"]) and all(
        row["mismatches"] == 0 for row in log["totals"].values()
    )
    log["status"] = "PASS" if matched else "FAIL"
    save(RUN / (opt.tag + ".json"), log)
    if not matched:
        raise AssertionError("primitive mismatch on this stack; inspect the recorded lengths and shapes")


if __name__ == "__main__":
    main()
