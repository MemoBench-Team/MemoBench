"""CPU regressions for Motion Smoothness. No RAFT weights are downloaded."""

import math
import unittest
from unittest.mock import patch

import numpy as np
import torch

from evaluation.automated.io.frames import FrameReader
from evaluation.automated.metrics import temporal


def constant_flow(dx=0, dy=0):
    def estimate(a, b):
        field = a.new_zeros((1, 2, *a.shape[-2:]))
        field[:, 0] = dx
        field[:, 1] = dy
        return [torch.zeros_like(field), field]  # only the final refinement counts

    return estimate


class MotionSmoothnessTest(unittest.TestCase):
    def test_forward_flow_samples_the_second_frame(self):
        first = np.zeros((129, 137, 3), np.uint8)
        first[17:47, 30:51, 0] = 255
        second = np.roll(first, shift=(-2, 4), axis=(0, 1))
        for dx, dy, a, b in [(4, -2, first, second), (-4, 2, second, first)]:
            err = temporal._warp_error(constant_flow(dx, dy), "cpu", a, b)
            self.assertLess(err, 1e-6)
            wrong = temporal._warp_error(constant_flow(-dx, -dy), "cpu", a, b)
            self.assertGreater(wrong, 1e-3)

    def test_rgb_normalization_padding_and_error_scale(self):
        first = np.zeros((129, 137, 3), np.uint8)
        first[-1, -1, 2] = 255  # BGR red, replicated into the bottom-right padding
        second = np.full_like(first, 255)

        def estimate(a, b):
            self.assertEqual(a.shape, (1, 3, 136, 144))
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a[0, :, 0, 0].tolist(), [-1, -1, -1])
            self.assertEqual(a[0, :, -1, -1].tolist(), [1, -1, -1])
            self.assertTrue(torch.all(b == 1))
            return constant_flow()(a, b)

        error = temporal._warp_error(estimate, "cpu", first, second)
        self.assertAlmostEqual(error, 1 - 1 / first.size, places=6)

    @patch.object(temporal, "_load_raft")
    def test_phase_stride_and_minimum_sample_count(self, load):
        # Exercise the actual inclusive reader indexing without reading images.
        reader = FrameReader.__new__(FrameReader)
        reader._n = 12
        images = {i: np.full((8, 8, 3), x, np.uint8)
                  for i, x in [(3, 0), (7, 51), (11, 51)]}
        reader.get = images.__getitem__
        self.assertEqual(temporal.temporal_flow_score(reader, 3, 10), 0)
        load.assert_not_called()
        load.return_value = constant_flow(), "cpu"
        # Two pairwise errors (0.2 and 0) give a mean error of 0.1.
        score = temporal.temporal_flow_score(reader, 3, 11)
        self.assertAlmostEqual(score, math.exp(-0.1 / 0.15), places=6)


if __name__ == "__main__":
    unittest.main()
