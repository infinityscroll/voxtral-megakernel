"""Opt-in, synchronous 16 kHz pull source for a fresh Voxtral live Session."""


def capture(session, read, *, sample_rate):
    """Feed aligned packets; the caller owns the session and source lifetimes.

    read(limit) blocks and returns (first_sample, mono_float32, eof). Offsets
    start at zero. Report overruns by raising, never by synthesizing silence.
    A short read is not EOF. The final read must set eof=True, even if empty.
    """
    if type(sample_rate) is not int or sample_rate != 16000 or session.layout.delay_ms != 480:
        raise ValueError("expected 16 kHz and the 480 ms layout")
    state = session.get_result()
    if state.samples or state.final:
        raise RuntimeError("start with a fresh or reset session")

    # As in clocked.py: steady windows end at 200 mod 320. On a short read,
    # keep the same endpoint and let Session own the only pending PCM buffer.
    offset, remaining = 0, 200
    while True:
        if session.stop_reason is not None:
            raise RuntimeError(f"session stopped before source EOF: {session.stop_reason}")
        if session.available < remaining:
            raise BufferError("insufficient session capacity for the next packet")
        first, pcm, eof = read(remaining)
        if type(first) is not int or first != offset:
            raise ValueError("missing, overlapping or unclocked samples")
        if type(eof) is not bool:
            raise ValueError("expected an explicit EOF flag")
        count = len(pcm)
        if count > remaining or (not count and not eof):
            raise ValueError("oversized read or empty read without EOF")
        # Session validates rank, float32 format and finiteness before copying.
        if session.accept_audio(pcm, sample_rate) != count:
            raise RuntimeError("incomplete PCM acceptance")
        del pcm
        offset += count
        remaining -= count
        if not remaining or eof:
            session.decode()
            remaining = 320
        if eof:
            break

    result = session.finish()
    if (
        result.stop_reason not in ("audio-cap", "eos", "empty")
        or result.samples != offset
        or result.unconsumed_samples
    ):
        raise RuntimeError(f"incomplete capture: {result.stop_reason}")
    return result
