"""Checked application presets. Research APIs retain their original defaults."""

import os


def load_live(*, delay_ms=480, decoder="full", audio=None, frontend=None):
    """Load the resident live client after verifying the actual plan and host.

    Only the 480 ms direct path on the development PRO has a measured preset.
    If the caller chooses any other schedule, omitted components use the
    original incremental implementation. A missing extension is an error.
    """
    from .doctor import diagnose

    build = diagnose(role=os.environ.get("VOX_ROLE", "release"))
    if (
        build["role"] == "development"
        and delay_ms == 480
        and decoder == "full"
        and audio is None
        and frontend is None
    ):
        audio, frontend = "fused", "cached"
    if audio == "fused":
        from .audio_ops import Ops

        # Fail before loading the checkpoint if the selected extension is stale.
        Ops()
    from .online import LiveTranscriber

    return LiveTranscriber(
        delay_ms=delay_ms,
        decoder=decoder,
        audio="eager" if audio is None else audio,
        frontend="processor" if frontend is None else frontend,
        factor=build["factor"],
    )
