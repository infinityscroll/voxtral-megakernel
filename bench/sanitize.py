"""Real specialization under instrumentation at short and wrapped positions; no checkpoint."""

import os
import torch
from vox.runtime import B, D, L, V, K, Q, F, R, Native, configure


@torch.inference_mode()
def main():
    configure()
    torch.manual_seed(2602)

    def random(*shape):
        return torch.empty(shape, device="cuda", dtype=B).normal_(0, 0.003)

    weights = (
        random(V, D),
        random(L, D * (2 * Q + 2 * K + 3 * F)),
        torch.ones(3 * L + 1, D, device="cuda", dtype=B),
        random(131072, R),
    )
    engine = Native(weights, int(os.environ.get("VOX_FACTOR", 1)))
    print(engine.plan.info(), flush=True)
    for p in (39, 64, 126, 127, 128, 8193):
        engine.kv.zero_()
        engine.set_cursor(12, p)
        engine.stage(random(D))
        engine.step("full", p)
        torch.cuda.synchronize()
        assert engine.logits.isfinite().all() and int(engine.ctrl[1]) == p + 1
        assert engine.kv_row(p % 8192).count_nonzero()
        print("synthetic production shape", p, int(engine.ctrl[0]), flush=True)


if __name__ == "__main__":
    main()
