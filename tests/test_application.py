"""Check the application policy with a mock plan; no torch or CUDA needed."""

import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from vox.application import load_live


class Application(unittest.TestCase):
    def setUp(self):
        self.check = self.enterContext(patch("vox.doctor.diagnose"))
        self.check.side_effect = lambda *, role: {"role": role, "factor": 3}
        self.ops = self.enterContext(patch("vox.audio_ops.Ops"))
        self.construct = Mock(side_effect=lambda **kwargs: kwargs)
        self.enterContext(
            patch.dict(sys.modules, {"vox.online": SimpleNamespace(LiveTranscriber=self.construct)})
        )
        self.enterContext(patch.dict(os.environ, VOX_ROLE="development"))

    def test_development_and_desktop_choose_different_paths(self):
        pro = load_live()
        self.check.assert_called_once_with(role="development")
        self.ops.assert_called_once_with()
        self.assertEqual(
            pro, dict(audio="fused", frontend="cached", factor=3, decoder="full", delay_ms=480)
        )
        del os.environ["VOX_ROLE"]
        desktop = load_live()
        self.check.assert_called_with(role="release")
        self.assertEqual(desktop, dict(pro, audio="eager", frontend="processor"))
        self.ops.assert_called_once_with()

    def test_explicit_components_and_alternate_clocks(self):
        self.assertEqual(load_live(audio="graph")["audio"], "graph")
        self.assertEqual(load_live(audio="exact")["frontend"], "processor")
        self.assertEqual(load_live(frontend="cached")["audio"], "eager")
        self.assertEqual(load_live(delay_ms=320)["audio"], "eager")
        self.assertEqual(load_live(decoder="stock")["frontend"], "processor")
        self.ops.assert_not_called()
        both = load_live(delay_ms=320, audio="fused", frontend="cached", decoder="graph-layer")
        self.assertEqual(
            both, dict(delay_ms=320, audio="fused", frontend="cached", decoder="graph-layer", factor=3)
        )
        self.ops.assert_called_once_with()

    def test_no_fallback_on_bad_build(self):
        self.check.side_effect = RuntimeError("illegal residency")
        with self.assertRaisesRegex(RuntimeError, "illegal residency"):
            load_live()
        self.ops.assert_not_called()
        self.construct.assert_not_called()

    def test_no_fallback_on_missing_fusion(self):
        self.ops.side_effect = FileNotFoundError("build audio ops")
        with self.assertRaisesRegex(FileNotFoundError, "build audio ops"):
            load_live()
        self.construct.assert_not_called()
        self.assertEqual(load_live(audio="eager")["audio"], "eager")
