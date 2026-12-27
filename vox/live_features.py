"""Optional steady-state STFT frontends. The prefill stays on the pinned processor."""

from types import SimpleNamespace
import torch
from .incremental import process_window


class Features:
    def __init__(self, processor, kind):
        if kind not in ("cached", "cuda"):
            raise ValueError("not a cached frontend")
        self.processor = processor
        f = processor.feature_extractor
        if (
            f.n_fft,
            f.win_length,
            f.hop_length,
            f.feature_size,
            f.sampling_rate,
            f.global_log_mel_max,
            processor.num_samples_per_audio_chunk,
        ) != (400, 400, 160, 128, 16000, 1.5, 1680):
            raise ValueError("unsupported frontend contract")
        self.cuda = kind == "cuda"
        device = "cuda" if self.cuda else "cpu"
        self.window = torch.hann_window(400, device="cpu", dtype=torch.float32).to(device)
        self.filters = torch.from_numpy(f.mel_filters).to(device=device, dtype=torch.float32).T
        self.mel = torch.empty((1, 128, 8), device=device, dtype=torch.float32)
        if self.cuda:
            self.host = torch.empty((1, 1680), pin_memory=True, dtype=torch.float32)
            self.input = torch.empty_like(self.host, device=device)
            self.reusable = torch.cuda.Event()
            self.pending = False

    def __call__(self, raw, first):
        if first:
            return process_window(self.processor, raw, True)
        if len(raw) != 1680:
            raise ValueError("wrong incremental window")
        x = torch.from_numpy(raw)[None]
        if self.cuda:
            if self.pending and not self.reusable.query():
                self.reusable.synchronize()
            self.host.copy_(x)
            self.input.copy_(self.host, non_blocking=True)
            self.reusable.record()
            self.pending = True
            x = self.input
        spectrum = torch.stft(x, 400, 160, window=self.window, return_complex=True, center=False)
        power = spectrum[..., :-1].abs().square_()
        torch.matmul(self.filters, power, out=self.mel)
        self.mel.clamp_min_(1e-10).log10_().clamp_min_(-6.5).add_(4).mul_(0.25)
        return SimpleNamespace(input_features=self.mel)
