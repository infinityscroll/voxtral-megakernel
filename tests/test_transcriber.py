"""Check the optional client interface without importing the GPU runtime."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from vox import transcriber as api

try:
    import numpy as np
except ImportError:
    np = None


class TranscriberTests(unittest.TestCase):
    def test_local_file_is_bounded_and_preserves_rate(self):
        read = Mock(return_value=(b"frames", 8000))
        with patch.object(api, "_open"), patch.dict(
            "sys.modules", {"soundfile": SimpleNamespace(read=read)}
        ):
            engine = api.Transcriber()
            with patch.object(engine, "transcribe", return_value="words") as decode:
                self.assertEqual(engine.transcribe_file(Path("short.flac")), "words")
                read.assert_called_once_with("short.flac", frames=480001, dtype="float32")
                decode.assert_called_once_with(b"frames", sample_rate=8000)

    @unittest.skipUnless(np is not None, "optional application test needs NumPy")
    def test_buffer_and_reuse(self):
        backend = Mock(side_effect=["one", "two", RuntimeError("device error")])
        with patch.object(api, "_open", return_value=backend) as factory:
            engine = api.Transcriber()
            source = np.arange(128, dtype=np.float32) / 128
            audio = source[::-2]
            audio.setflags(write=False)
            before = source.copy()
            self.assertEqual(engine.transcribe(audio), "one")
            pcm = backend.call_args.args[0]
            self.assertTrue(pcm.flags.c_contiguous and pcm.flags.writeable)
            np.testing.assert_array_equal(pcm, audio)
            np.testing.assert_array_equal(source, before)
            self.assertEqual(engine.transcribe(np.zeros(480000, np.float32)), "two")
            with self.assertRaisesRegex(RuntimeError, "device error"):
                engine.transcribe(audio)
            self.assertEqual(backend.call_count, 3)
            factory.assert_called_once_with()

    @unittest.skipUnless(np is not None, "optional application test needs NumPy")
    def test_never_truncates_or_casts(self):
        with patch.object(api, "_open") as factory:
            engine = api.Transcriber()
            with self.assertRaises(ValueError):
                engine.transcribe(np.zeros(10, np.float32), sample_rate=44100)
            for x in [
                np.zeros(0, np.float32),
                np.zeros(480001, np.float32),
                np.array([np.inf], np.float32),
                np.zeros(2, np.int16),
                np.zeros((1, 32), np.float32),
                "file.wav",
            ]:
                with self.assertRaises(ValueError):
                    engine.transcribe(x)
            factory.return_value.assert_not_called()


if __name__ == "__main__":
    unittest.main()
