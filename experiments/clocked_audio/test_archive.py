"""Check the chain linking the installed client to the actual paced run."""
from pathlib import Path
import shutil
import tempfile
import unittest

from . import verify as v


class Archive(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(temp) / 'record'
        shutil.copytree(v.ROOT, self.root)

    def test_incomplete_or_unindexed_record(self):
        v.inventory(self.root)
        (self.root / 'incomplete.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'different packet experiment'):
            v.inventory(self.root)

    def test_rehashed_premature_reference_stop(self):
        proof = self.root / 'proof.json'
        data = v.load(proof)
        data['checked_continuations'] = 479
        proof.write_text(v.c.compact(data))
        demo = self.root / 'demo.json'
        data = v.load(demo)
        data['proof_sha256'] = v.c.file_hash(proof)
        demo.write_text(v.c.compact(data))
        plan = v.c.plan(v.c.file_hash(demo), v.DECODER, v.AUDIO)
        (self.root / 'clocked/plan.json').write_text(v.c.compact(plan))
        with self.assertRaisesRegex(ValueError, 'reference-check mismatch'):
            v.installed_check(self.root)

    def test_different_decoder_explicitly_refused(self):
        plan = v.c.plan(v.c.file_hash(self.root / 'demo.json'), '0' * 64, v.AUDIO)
        (self.root / 'clocked/plan.json').write_text(v.c.compact(plan))
        with self.assertRaisesRegex(ValueError, 'wrong source, demo or binaries'):
            v.installed_check(self.root)


if __name__ == '__main__':
    unittest.main()
