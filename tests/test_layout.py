"""CPU checks of production packet addressing, not evidence of a GPU pass."""

import itertools
import unittest

from vox.contract import REAL


def physical(i):
    return (i & ~127) | ((i & 32) << 1) | ((i & 64) >> 1) | ((i & 6) << 2) | ((i & 24) >> 2) | (i & 1)


class Packets(unittest.TestCase):
    def test_pack_matches_axis_permutation(self):
        # Independent construction of vox.runtime.permute_matrix without torch.
        original = list(itertools.product(range(2), range(2), range(2), range(2), range(4), range(2)))
        packed = sorted(original, key=lambda x: (x[1], x[0], x[4], x[2], x[3], x[5]))
        self.assertEqual([packed[physical(i)] for i in range(128)], original)
        for width in (REAL.width, REAL.ffn, REAL.q):
            self.assertEqual(sorted(physical(i) for i in range(width)), list(range(width)))

    def test_all_split_diagonals_once(self):
        for width, splits in ((3072, 16), (3072, 6), (4096, 6), (9216, 8)):
            visited = []
            for base in range(0, width, 64 * splits):
                for split in range(splits):
                    for sub in range(4):
                        packet = base + (split // 2) * 128 + (split & 1) * 32 + sub * 8
                        for half in range(2):
                            for inner in range(8):
                                offset = packet + half * 64 + inner
                                if offset >= width:
                                    continue
                                logical = base + split * 64 + half * 32 + (inner // 4) * 16
                                logical += ((inner // 2) % 2) * 8 + 2 * sub + inner % 2
                                self.assertEqual(physical(logical), offset)
                                visited.append(logical)
            self.assertEqual(sorted(visited), list(range(width)))

    def test_tied_head_embedding_inverse(self):
        # Four output rows per warp; eight lanes hold one serial chain apiece.
        for row in (0, 1, 2, 3, 4, REAL.vocab - 1):
            addresses = []
            for i in range(REAL.width):
                packet = (row // 4) * 4 * REAL.width + (i // 64) * 256
                lane = (row % 4) * 8 + i % 8
                at = packet + lane * 8 + (i // 8) % 8
                self.assertTrue(0 <= at < REAL.width * REAL.vocab)
                addresses.append(at)
            self.assertEqual(len(set(addresses)), REAL.width)
            self.assertEqual(max(addresses) + 1, (row // 4 + 1) * (REAL.width * 4) - (3 - row % 4) * 64)

    def test_packet_reduction_coverage(self):
        # Group assignment must neither reuse nor skip a position, including
        # the case where a four-row packet straddles the physical wrap.
        for length in (1, 19, 61, 128, 442, 1023, 1024, 1456, 2021, 8191, 8192):
            for groups, chunk in ((32, 4), (16, 1), (16, 64), (8, 1), (4, (length + 3) // 4)):
                seen = [
                    t
                    for group in range(groups)
                    for r in range(group * chunk, length, groups * chunk)
                    for t in range(r, min(r + chunk, length))
                ]
                self.assertEqual(sorted(seen), list(range(length)))
                first = 8192 - length // 2
                self.assertEqual(len({(first + t) % 8192 for t in seen}), length)

    def test_prefetch_ranges_and_grid_waits(self):
        for blocks in (1, 177, 340, 564, 800):
            n = min(blocks * 128 * 64, REAL.width * REAL.q // 3)
            for span in (n, n // 2 // 64 * 64):
                self.assertEqual(span % 64, 0)
                self.assertLessEqual(3 * span, REAL.width * REAL.q)
        for phases in (5, 6):
            full = 2 + phases * REAL.layers
            layers = sum(
                (phases - 1) + (i == 0) + 2 * (i == REAL.layers - 1) for i in range(REAL.layers)
            )
            self.assertEqual(full - layers, REAL.layers - 1)
