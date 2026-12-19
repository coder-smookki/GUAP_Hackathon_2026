"""Flat and constant inputs of the synthetic-dream control curve stay finite."""
from __future__ import annotations

import unittest
import warnings

import numpy as np

from neuroart.dream import relative_theta


class RelativeThetaTest(unittest.TestCase):
    """relative_theta handles zero power without warnings and keeps regular values."""

    def test_flat_signal_is_zero(self):
        grid = np.linspace(1, 9, 50)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = relative_theta(np.zeros((10, 1250)), grid)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue((out == 0).all())

    def test_constant_signal_is_zero(self):
        grid = np.linspace(1, 9, 50)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = relative_theta(np.full((10, 1250), 3.5), grid)
        self.assertTrue((out == 0).all())

    def test_pure_theta_is_near_one(self):
        t = np.arange(1250) / 125
        x = np.tile(np.sin(2 * np.pi * 6 * t), (10, 1))
        out = relative_theta(x, np.linspace(2, 8, 20))
        self.assertGreater(out.min(), 0.9)
        self.assertLessEqual(out.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
