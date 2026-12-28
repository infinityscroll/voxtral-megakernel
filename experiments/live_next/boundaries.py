"""Opt-in append-only separator consumer for vox.live.Session; see WORDS.md."""

from dataclasses import replace
from typing import Callable

from vox.live import Update


def _boundary(text: str, start: int) -> int:
    # Only literal ASCII barriers. Require an ASCII letter before the ambiguous
    # marks: neither '3.' nor '３,' nor a leading '.' certifies a decimal end.
    for i in range(len(text) - 1, start - 1, -1):
        if text[i] in "!?" or (
            text[i] in ".,;:" and i and text[i - 1].isascii() and text[i - 1].isalpha()
        ):
            return i + 1
    return 0


class Boundaries:
    """Use as on_text for a single stream. Reset alongside the session."""

    def __init__(
        self, downstream: Callable[[Update], None], *, cancelled: Callable[[], bool] = lambda: False
    ):
        self.downstream = downstream
        self._cancelled = cancelled
        self.reset()

    def reset(self) -> None:
        self._tail = ""  # Most recent full upstream partial, not just its visible suffix.
        self._sent = 0  # Characters of that tail already committed downstream.
        self._parts = []  # References to upstream deltas for one exact final check.
        self._done = False

    def __call__(self, event: Update) -> None:
        if self._done:
            raise ValueError("event after final; reset before reuse")
        text = event.text
        if event.kind == "final":
            # Session always flushes Words before final except on cancellation.
            # In that case the *upstream* final discards even the certified prefix.
            if "".join(self._parts).strip() != text:
                raise ValueError("final disagrees with upstream commits")
            cancelled = self._cancelled()
            if self._tail and not cancelled:
                raise ValueError("unflushed partial at final without explicit cancellation")
            self._done = True
            self._parts.clear()
            if not cancelled:
                self.downstream(event)
            elif self._sent < len(self._tail):
                # Clear only the preview. Cancellation isn't a completed transcript.
                self.downstream(replace(event, kind="partial", text=""))
            return

        if event.kind not in ("partial", "commit") or not text or not text.startswith(self._tail):
            raise ValueError("expected a nonempty extension of the current Words tail")
        if event.kind == "commit":
            self._parts.append(text)
            delta = text[self._sent :]
            self._tail, self._sent = "", 0
            if delta:
                self.downstream(replace(event, text=delta))
            return

        if text == self._tail:
            return
        end = _boundary(text, len(self._tail))
        self._tail = text
        if end:
            delta = text[self._sent : end]
            self._sent = end
            self.downstream(replace(event, kind="commit", text=delta))
        if self._sent < len(text):
            self.downstream(replace(event, text=text[self._sent :]))
