"""One-request real-time Voxtral runtime. CPU utilities do not import this module."""

from contextlib import nullcontext
import os
from dataclasses import dataclass
import importlib.metadata as md
import inspect
import platform
import subprocess
import time

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration
from transformers.models.voxtral_realtime import modeling_voxtral_realtime as hf

from .assets import MODEL_DIR, ROOT, RUN, check_model, digest, identity, require_gpu, save
from .contract import REAL, prompt, can_generate, DELAY, EOS

B = torch.bfloat16
L, D, H, R, K, Q, F, V, W = (
    REAL.layers,
    REAL.width,
    REAL.heads,
    REAL.head_dim,
    REAL.kv,
    REAL.q,
    REAL.ffn,
    REAL.vocab,
    REAL.window,
)
CACHED = len(prompt())
MODES = ("stock", "graph", "graph-layer", "layerwise", "full")


def configure():
    require_gpu()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False
    if md.version("transformers") != "5.27.1" or md.version("mistral-common") != "1.13.1":
        raise RuntimeError("unexpected processor or reference implementation")
    if digest(hf.__file__) != "d26e2f3761a34623500474cefef2b8220614a69fc7169061fd63fe80157577c4":
        raise RuntimeError("unexpected Transformers model source")


def processor():
    p = AutoProcessor.from_pretrained(str(MODEL_DIR), local_files_only=True, trust_remote_code=False)
    if p.num_delay_tokens != DELAY or p.raw_audio_length_per_tok != 1280:
        raise ValueError("audio clock or delay mismatch")
    return p


def load_model(audio_attention="eager"):
    configure()
    check_model()
    if audio_attention not in ("eager", "sdpa"):
        raise ValueError("unsupported audio attention")
    attention = {"": "eager", "text_config": "eager", "audio_config": audio_attention}
    m = VoxtralRealtimeForConditionalGeneration.from_pretrained(
        str(MODEL_DIR),
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        use_kernels=False,
        dtype=B,
        attn_implementation=attention,
        device_map={"": "cuda:0"},
    ).eval()
    text = m.model.language_model
    if (
        m.model.audio_tower.config._attn_implementation != audio_attention
        or text.config._attn_implementation != "eager"
        or len(text.layers) != L
        or text.embed_tokens.weight.shape != (V, D)
        or m.lm_head.weight.data_ptr() != text.embed_tokens.weight.data_ptr()
        or any(param.dtype != B or not param.is_cuda for param in m.parameters())
    ):
        raise ValueError("wrong precision, attention, vocabulary or weight tying")
    return m


def pcm(file):
    audio, rate = sf.read(str(file), dtype="float32")
    if rate != 16000 or audio.ndim != 1 or not len(audio):
        raise ValueError("expected nonempty mono 16 kHz audio")
    return audio


def input_features(proc, audio):
    batch = proc(audio, sampling_rate=16000, return_tensors="pt")
    if batch["input_ids"].tolist() != [prompt()] or int(batch["num_delay_tokens"]) != DELAY:
        raise ValueError("tokenizer prefix or delay changed")
    return batch


def time_vector(model, delay=DELAY):
    weight = model.model.language_model.embed_tokens.weight
    return model.model.time_embedding(torch.full((1,), delay, dtype=weight.dtype, device=weight.device))[
        None, :
    ]


def encode(model, proc, path):
    """One audio encoder forward in the controlled offline file experiment."""
    return encode_pcm(model, proc, pcm(path))


def encode_pcm(model, proc, samples):
    """Apply the original processor and causal encoder to one complete waveform."""
    batch = input_features(proc, samples)
    m = model.model
    feats = batch.input_features.to(device=m.device, dtype=m.dtype)
    projected = m.get_audio_features(
        input_features=feats, use_cache=False, return_dict=True
    ).pooler_output
    if projected.shape[1] != feats.shape[-1] // 8 or feats.shape[-1] % 8:
        raise ValueError("projected tick count mismatch")
    return projected


@dataclass
class TextState:
    cache: object
    logits: torch.Tensor
    hidden: torch.Tensor


def reference(model, tokens, audio, t_cond, cache=None):
    """Stock HF text path. No custom linear, attention, norm, or cache implementation."""
    text = model.model.language_model
    x = text.embed_tokens(tokens) + audio
    out = text(inputs_embeds=x, cache=cache, use_cache=True, t_cond=t_cond, return_dict=True)
    h = out.last_hidden_state[:, -1:]
    return TextState(out.cache, model.lm_head(h)[0, 0], h)


def prefill(model, projected, t_cond, delay=DELAY):
    ids = prompt(delay)
    if projected.shape[1] < len(ids):
        raise ValueError("incomplete prompt audio")
    tokens = torch.tensor([ids], device=projected.device, dtype=torch.long)
    out = reference(model, tokens, projected[:, : len(ids)], t_cond)
    if out.cache.get_seq_length() != len(ids):
        raise ValueError("unexpected prefill length")
    return out


def permute_matrix(tensor, *, inverse=False):
    """Group a pair of k64 tiles into aligned fragments (no precision change)."""
    if tensor.shape[-1] % 128:
        raise ValueError("incomplete packet group")
    if inverse:
        return tensor.reshape(-1, 2, 2, 4, 2, 2, 2).permute(0, 2, 1, 4, 5, 3, 6).reshape_as(tensor)
    return tensor.reshape(-1, 2, 2, 2, 2, 4, 2).permute(0, 2, 1, 5, 3, 4, 6).reshape_as(tensor)


def permute_head(tensor, *, inverse=False):
    """Four adjacent vocabulary rows, eight interleaved reduction lanes."""
    if tuple(tensor.shape) != (V, D):
        raise ValueError("wrong tied table")
    if inverse:
        return tensor.view(V // 4, D // 64, 4, 8, 8).permute(0, 2, 1, 4, 3).reshape_as(tensor)
    return tensor.view(V // 4, 4, D // 64, 8, 8).permute(0, 2, 1, 4, 3).reshape_as(tensor)


def set_trial_weights(engine, study, cache):
    """Calibration only. Share the rotary and modulation tensors."""
    source = study.native.plan.info()
    target = engine.plan.info()
    table, mat, gain, rope = study.weights
    if bool(source.get("matrix_packets")) != bool(target.get("matrix_packets")):
        if "mat" not in cache:
            other = torch.empty_like(mat)
            for i in range(L):
                other[i].copy_(permute_matrix(mat[i], inverse=bool(source.get("matrix_packets"))))
            cache["mat"] = other
        mat = cache["mat"]
    if (source.get("partial_head") == 2) != (target.get("partial_head") == 2):
        if "head" not in cache:
            cache["head"] = permute_head(table, inverse=source.get("partial_head") == 2)
        table = cache["head"]
    engine.weights = (table, mat, gain, rope)
    engine.args = (*engine.weights, *engine.args[4:])


def pack(model, delay=DELAY):
    import _vox

    use_packets = bool(_vox.Plan(1).info().get("matrix_packets"))
    text = model.model.language_model
    table = text.embed_tokens.weight.detach()
    mat = torch.empty((L, D * (2 * Q + 2 * K + 3 * F)), device="cuda", dtype=B)
    gain = torch.empty((3 * L + 1, D), device="cuda", dtype=B)
    t = time_vector(model, delay)
    for i, layer in enumerate(text.layers):
        att = layer.self_attn
        ff = layer.mlp
        offset = 0
        for module, shape in (
            (att.q_proj, (Q, D)),
            (att.k_proj, (K, D)),
            (att.v_proj, (K, D)),
            (att.o_proj, (D, Q)),
            (ff.gate_proj, (F, D)),
            (ff.up_proj, (F, D)),
            (ff.down_proj, (D, F)),
        ):
            if module.bias is not None or module.weight.shape != shape:
                raise ValueError("projection layout")
            flat = module.weight.detach().flatten()
            if use_packets:
                flat = permute_matrix(flat)
            mat[i, offset : offset + flat.numel()].copy_(flat)
            offset += flat.numel()
        if offset != mat.size(1):
            raise ValueError("packing offset")
        gain[3 * i].copy_(layer.input_layernorm.weight)
        gain[3 * i + 1].copy_(layer.post_attention_layernorm.weight)
        gain[3 * i + 2].copy_((1 + layer.ada_rms_norm(t))[0])
    gain[-1].copy_(text.norm.weight)
    # Materialize the pinned model's own rounded rotary table once. The GPU
    # uses absolute position to select its row, not the ring slot number.
    cos, sin = text.rotary_emb(table, torch.arange(REAL.max_position, device="cuda")[None])
    rope = torch.cat((cos[0, :, : R // 2], sin[0, :, : R // 2]), -1).contiguous()
    if _vox.Plan(1).info().get("partial_head") == 2:
        table = permute_head(table)
    return table, mat, gain, rope


class Native:
    """One resident workspace. Captures contain only device pointers, never a fixed position."""

    def __init__(self, weights, factor=1, tap=False):
        import _vox

        self.plan = _vox.Plan(factor)

        def empty(*shape):
            return torch.empty(shape, device="cuda", dtype=B)

        self.weights = weights
        self.audio = empty(D)
        self.kv = empty(L, 2, W, K)
        self.ctrl = torch.zeros(2, dtype=torch.int32, device="cuda")
        self.logits = empty(V)
        self.scratch = empty(D + Q + 2 * K + Q + F)
        self.scores = empty(H, W)
        self.tap = empty(L, D) if tap else None
        self.args = (
            *weights,
            self.audio,
            self.kv,
            self.scratch,
            self.scores,
            self.logits,
            self.ctrl,
            self.tap,
        )
        self.graphs = {}
        self.graph_limit = 0
        self.position = None

    @property
    def extra(self):
        return ("graph-compact",) if self.plan.info().get("file_policy", -1) >= 0 else ()

    def capture(self, mode):
        if mode == "graph-compact" and self.extra:
            # Both variants captured once. Positions 128+ use exactly the
            # ordinary 159-node graph, never a new capture at the boundary.
            if "graph" not in self.graphs:
                self._record("graph", 2)
            self.graph_limit = self.plan.info()["short_limit"]
            self._record("short-graph", 3)
        elif mode in ("graph", "graph-layer", "graph-pair"):
            self._record(mode, {"graph": 2, "graph-layer": 1, "graph-pair": 4}[mode])
        else:
            raise ValueError(mode)

    def _record(self, mode, code):
        # One-time capture and warmup only. No use of a captured state for the
        # real request: the prefill prefix is restored after capture.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.ctrl.zero_()
            self.audio.zero_()
            for i in range(3):
                self.plan.launch(self.args, code, i)
        side.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            self.plan.launch(self.args, code, 3)
        self.graphs[mode] = graph
        self.position = None

    def planes(self, storage=None):
        """Logical [layer, slot, tile, column] views, no transpose kernel."""
        s = self.kv if storage is None else storage
        keys = s[:, 0].view(L, W, K // 8, 8)
        if self.plan.info().get("stripe", 0):
            values = s[:, 1].view(L, K // 8, W, 8).transpose(1, 2)
        else:
            values = s[:, 1].view(L, W, K // 8, 8)
        return keys, values

    def slot(self, plane, time):
        if plane and self.plan.info().get("stripe") == 2:
            return (time % 4) * (W // 4) + time // 4
        return time

    def kv_row(self, slot):
        # Validation only. Never invoked by the step or in a timing range.
        return torch.stack(
            [a[:, self.slot(j, slot)].reshape(L, K) for j, a in enumerate(self.planes())], dim=1
        )

    def start(self, cache, token, p):
        if not 0 <= p < REAL.max_position or not 0 <= token < V or cache.get_seq_length() != p:
            raise ValueError("invalid prefix")
        length = min(p, W - 1)
        offset = p - length
        slices = []
        if length:
            first = offset % W
            n = min(W - first, length)
            slices = [(first, n, 0)]
            if n < length:
                slices.append((0, length - n, n))
        planes = self.planes()
        for i, layer in enumerate(cache.layers):
            for j, value in enumerate((layer.keys, layer.values)):
                if value.shape != (1, 8, length, R):
                    raise ValueError(f"cache tensor {value.shape} at {p}")
                src = value[0].transpose(0, 1)
                for first, n, left in slices:
                    step = 4 if j and self.plan.info().get("stripe") == 2 else 1
                    for delta in range(min(n, step)):
                        start = self.slot(j, first + delta)
                        chunk = src[left + delta : left + n : step].unflatten(-1, (R // 8, 8))
                        size = chunk.size(0)
                        dst = planes[j][i, start : start + size].view(size, 8, R // 8, 8)
                        dst.copy_(chunk)
        self.set_cursor(token, p)

    def set_cursor(self, token, p):
        if type(p) is not int or not 0 <= p < REAL.max_position or not 0 <= token < V:
            raise ValueError("invalid cursor")
        self.ctrl[0].fill_(token)
        self.ctrl[1].fill_(p)
        self.position = p

    def stage(self, audio):
        if audio.shape != (D,) or audio.dtype != B or not audio.is_cuda:
            raise ValueError("audio row")
        self.audio.copy_(audio)

    def step(self, mode, p):
        if type(p) is not int or p != self.position or not 0 <= p < REAL.max_position:
            raise ValueError("out-of-order or exhausted position")
        if mode in ("graph", "graph-layer", "graph-pair"):
            self.graphs[mode].replay()
        elif mode == "layer-pair":
            self.plan.launch(self.args, 4, p)
        elif mode == "graph-compact" and self.graph_limit:
            self.graphs["short-graph" if p < self.graph_limit else "graph"].replay()
        elif mode in ("full", "layerwise"):
            self.plan.launch(self.args, int(mode == "layerwise"), p)
        else:
            raise ValueError("unknown native mode; fallback forbidden")
        self.position += 1
        return self.logits


class Study:
    def __init__(self, factor=1, *, audio_attention="eager"):
        t = time.perf_counter_ns()
        self.model = load_model(audio_attention)
        self.processor = processor()
        self.audio_attention = audio_attention
        torch.cuda.synchronize()
        now = time.perf_counter_ns()
        self.load_and_verify_ms = (now - t) * 1e-6
        self.t_cond = time_vector(self.model)
        self.weights = pack(self.model)
        self.native = Native(self.weights, factor)
        torch.cuda.synchronize()
        self.pack_and_allocate_ms = (time.perf_counter_ns() - now) * 1e-6
        self.capture_ms = {}

    def capture(self):
        for mode in ("graph", "graph-layer") + self.native.extra:
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            self.native.capture(mode)
            torch.cuda.synchronize()
            self.capture_ms[mode] = (time.perf_counter_ns() - start) * 1e-6

    def text(self, ids):
        return self.processor.batch_decode([ids], skip_special_tokens=True)[0].strip()

    def stock(self, path):
        batch = input_features(self.processor, pcm(path))
        inputs = {
            k: v.to(device="cuda", dtype=B if k == "input_features" else torch.long)
            for k, v in batch.items()
            if k != "num_delay_tokens"
        }
        ids = self.model.generate(**inputs, num_delay_tokens=DELAY, do_sample=False)[0, CACHED:].tolist()
        return dict(mode="hf-generate", ids=ids, text=self.text(ids))

    def run(self, mode, path=None, *, projected=None, trace=False, limit=None):
        if mode not in MODES and mode not in self.native.extra:
            raise ValueError(mode)
        if projected is None:
            projected = encode(self.model, self.processor, path)
        end = min(projected.size(1), REAL.max_position)
        if limit is not None:
            end = min(end, CACHED + limit + 1)
        state = prefill(self.model, projected, self.t_cond)
        choice = state.logits.argmax()
        token = int(choice.item())
        ids = [token]
        p = CACHED
        if mode != "stock":
            self.native.start(state.cache, token, p)
        if trace:
            torch.cuda.synchronize()
            torch.cuda.profiler.start()
        try:
            while can_generate(ids[-1], CACHED + len(ids), end):
                row = projected[0, p]
                if mode == "stock":
                    state = reference(
                        self.model, choice.view(1, 1), row.view(1, 1, -1), self.t_cond, state.cache
                    )
                    choice = state.logits.argmax()
                    token = int(choice.item())
                else:
                    self.native.stage(row)
                    with torch.cuda.nvtx.range(f"vox.step.{p}") if trace else nullcontext():
                        self.native.step(mode, p)
                    token = int(self.native.ctrl[0].item())
                if not 0 <= token < V:
                    raise RuntimeError("invalid model output")
                ids.append(token)
                p += 1
        finally:
            if trace:
                torch.cuda.synchronize()
                torch.cuda.profiler.stop()
        return dict(
            mode=mode,
            ids=ids,
            positions=list(range(CACHED, p)),
            cached_steps=len(ids) - 1,
            stop="eos" if ids[-1] == EOS else "probe" if limit else "audio-cap",
            audio_rows=projected.size(1),
            text=self.text(ids),
        )


def details(study):
    def version(*cmd):
        return subprocess.check_output(cmd, text=True).strip()

    save(
        RUN / "environment.json",
        dict(
            **identity(),
            python=platform.python_version(),
            torch=torch.__version__,
            toolkit=torch.version.cuda,
            nvcc=version("nvcc", "--version"),
            nsys=version("nsys", "--version"),
            driver=version(
                "nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit", "--format=csv"
            ),
            capacity=study.native.plan.info(),
            graph_capture_ms=study.capture_ms,
            transformers=md.version("transformers"),
            processor=md.version("mistral-common"),
            model_source=digest(hf.__file__),
            precision="BF16, FP32 reductions, TF32 off",
            load_and_verify_ms=study.load_and_verify_ms,
            pack_and_allocate_ms=study.pack_and_allocate_ms,
            attention="eager",
            audio_attention=study.audio_attention,
            lock=digest(ROOT / "manifests/linux.lock"),
            os=platform.platform(),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            torch_threads=torch.get_num_threads(),
            bf16_reduced_precision_reduction=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            tf32=torch.backends.cuda.matmul.allow_tf32,
            cublas=md.version("nvidia-cublas"),
            compiler=version("c++", "--version").splitlines()[0],
            ncu=version("ncu", "--version"),
            sanitizer=version("compute-sanitizer", "--version"),
            pybind11=md.version("pybind11"),
        ),
    )
