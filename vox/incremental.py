"""Shared, causal Voxtral windowing and reference incremental audio execution."""

from .runtime import B


def process_window(proc, raw, first):
    expected = proc.num_samples_first_audio_chunk if first else proc.num_samples_per_audio_chunk
    if len(raw) != expected:
        raise ValueError("incomplete processor window")
    return proc(
        raw, sampling_rate=16000, is_streaming=True, is_first_audio_chunk=first, return_tensors="pt"
    )


def chunk(proc, audio, index):
    if index < 0:
        raw = audio[: proc.num_samples_first_audio_chunk]
    else:
        frame = proc.num_mel_frames_first_audio_chunk + index * proc.audio_length_per_tok
        start = frame * proc.feature_extractor.hop_length - proc.feature_extractor.win_length // 2
        raw = audio[start : start + proc.num_samples_per_audio_chunk]
        if len(raw) != proc.num_samples_per_audio_chunk:
            raise ValueError("incomplete frame")
    return process_window(proc, raw, index < 0)


def encoded(model, batch, previous=None):
    x = batch.input_features.to(device=model.device, dtype=B)
    out = model.model.get_audio_features(
        input_features=x,
        cache=previous.cache if previous else None,
        padding_cache=previous.padding_cache if previous else None,
        use_cache=True,
        return_dict=True,
    )
    return out
