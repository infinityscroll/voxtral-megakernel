"""Resident single-utterance inference. This is not the paced streaming harness."""

import os
from threading import Lock

MAX_SAMPLES = 30 * 16000


def _open():
    import torch
    from .runtime import Study, encode_pcm

    with torch.inference_mode():
        study = Study(factor=3)
        if study.native.plan.info().get("phases"):
            raise RuntimeError("use a non-instrumented extension for inference")

    @torch.inference_mode()
    def decode(samples):
        projected = encode_pcm(study.model, study.processor, samples)
        return study.run("full", projected=projected)["text"]

    return decode


class Transcriber:
    """Own one model and workspace. Each call starts a fresh transcription."""

    def __init__(self):
        self._lock = Lock()
        self._decode = _open()

    def transcribe(self, samples, *, sample_rate=16000) -> str:
        """Accept a mono float32 NumPy buffer, 16 kHz, at most 30 seconds."""
        import numpy as np

        if (
            sample_rate != 16000
            or not isinstance(samples, np.ndarray)
            or samples.dtype != np.float32
            or samples.ndim != 1
        ):
            raise ValueError("expected mono float32 NumPy samples at 16000 Hz")
        if not 0 < samples.size <= MAX_SAMPLES:
            raise ValueError("one nonempty audio window of at most 30 seconds required")
        if not np.isfinite(samples).all():
            raise ValueError("audio contains nonfinite samples")
        with self._lock:
            return self._decode(np.require(samples, requirements=["C", "A", "W"]))

    def transcribe_file(self, path) -> str:
        """Read a local mono 16 kHz recording. Never truncate or resample."""
        import soundfile as sf

        # Read one extra frame to reject oversize input without decoding it all.
        samples, rate = sf.read(os.fspath(path), frames=MAX_SAMPLES + 1, dtype="float32")
        return self.transcribe(samples, sample_rate=rate)
