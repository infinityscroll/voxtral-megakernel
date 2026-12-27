"""Pinned model, useful-payload and host-work accounting. No checkpoint access."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

MODEL = "mistralai/Voxtral-Mini-4B-Realtime-2602"
REV = "8160ae27f7475eb76809dc4ac296817a05fc60e8"
CONFIG_SHA256 = {
    "config.json": "96582f5809ad179531d47f9f89d76c696058fbdeff608d6611dcb7e076ea7e93",
    "params.json": "2ace010ebf7f0b62c60747d91c6d140e3c7238632d3e9c63d60a2bd2065ea301",
    "generation_config.json": "1fabdbadf2e0ea9e2c36e2a8460a53caa694c1324136e4158032b0a32ff6beec",
    "processor_config.json": "5fbc4247e0b3b72c1b501b872c4fd6432b1f0fcc1939dcdf1fa5142c6d2ce070",
}
TICK_MS = 80
DELAY = 6
LEFT = 32
BOS, EOS, PAD, STREAM_PAD = 1, 2, 11, 32


@dataclass(frozen=True)
class Shape:
    layers: int = 26
    width: int = 3072
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    ffn: int = 9216
    vocab: int = 131072
    window: int = 8192
    ada: int = 32
    max_position: int = 131072

    def __post_init__(self):
        if any(type(x) is not int or x <= 0 for x in asdict(self).values()):
            raise ValueError("positive integer dimensions required")
        if self.width % 2 or self.head_dim % 2 or self.heads % self.kv_heads:
            raise ValueError("even time and RoPE widths, integral GQA groups required")

    @property
    def q(self):
        return self.heads * self.head_dim

    @property
    def kv(self):
        return self.kv_heads * self.head_dim


REAL = Shape()
TINY = Shape(layers=2, width=8, heads=4, kv_heads=2, head_dim=4, ffn=12,
             vocab=37, window=4, ada=3, max_position=128)


def prompt(delay=DELAY):
    if type(delay) is not int or delay < 0:
        raise ValueError("delay is an integer count of audio ticks")
    return [BOS] + [STREAM_PAD] * (LEFT + delay)


def can_generate(last_id, total_length, audio_tokens, max_length=REAL.max_position):
    """HF offline bound: total_length includes the prompt AND already sampled IDs."""
    return last_id != EOS and total_length < min(audio_tokens, max_length)


def verify_configs(folder):
    """Check exact bytes, then compare the fields used in the traffic calculation."""
    configs = {}
    for name, digest in CONFIG_SHA256.items():
        raw = (Path(folder) / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{name}: not the pinned revision's exact bytes")
        configs[name] = json.loads(raw)
    cfg, params = configs["config.json"], configs["params.json"]
    t = cfg["text_config"]
    source = Shape(t["num_hidden_layers"], t["hidden_size"], t["num_attention_heads"],
                   t["num_key_value_heads"], t["head_dim"], t["intermediate_size"],
                   t["vocab_size"], t["sliding_window"], params["ada_rms_norm_t_cond_dim"],
                   t["max_position_embeddings"])
    gen = configs["generation_config.json"]
    if not (source == REAL and cfg["dtype"] == "bfloat16" and t["tie_word_embeddings"]
            and cfg["default_num_delay_tokens"] == DELAY and params["n_layers"] == REAL.layers
            and params["ada_rms_norm_t_cond"] and params["rope_theta"] == 1e6
            and params["norm_eps"] == 1e-5 and not params["use_biases"]
            and (gen["bos_token_id"], gen["eos_token_id"], gen["pad_token_id"]) == (BOS, EOS, PAD)):
        raise ValueError("implementation does not match model contract")


def traffic(position, s=REAL):
    """BF16 logical bytes at zero-based absolute position. Not physical DRAM counters."""
    if type(position) is not int or not 0 <= position < s.max_position:
        raise ValueError("position outside model limit")
    matrices = 2 * s.layers * s.width * (2 * (s.q + s.kv) + 3 * s.ffn)
    head = 2 * s.vocab * s.width
    append = 2 * s.layers * 2 * s.kv
    read = min(position + 1, s.window) * append
    return {"block_matrices": matrices, "tied_head": head, "kv_read": read,
            "kv_write": append, "total": matrices + head + read + append}


def scheduling(ticks):
    """Idealized one new feature per step, no preemption. Counts, not timing."""
    if type(ticks) is not int or ticks < 0:
        raise ValueError("invalid tick count")
    return {"ticks": ticks, "revisit_all": ticks * (ticks + 1) // 2,
            "incremental": ticks, "last_step_visits": ticks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-dir", type=Path, help="directory of four original HF JSONs")
    parser.add_argument("--position", type=int, default=REAL.window - 1)
    parser.add_argument("--minutes", type=int, default=15)
    args = parser.parse_args()
    if args.verify_dir:
        verify_configs(args.verify_dir)
    print(json.dumps({"model": MODEL, "revision": REV, "checked_local_json": bool(args.verify_dir),
                      "shape": asdict(REAL), "prefix_tokens": len(prompt()),
                      "absolute_position": args.position, "logical_BF16_bytes": traffic(args.position),
                      "hypothetical_feature_visits": scheduling(args.minutes * 60000 // TICK_MS)},
                     indent=2))


if __name__ == "__main__":
    main()
