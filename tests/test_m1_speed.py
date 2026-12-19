"""Fast and reference paths of tasks 1.1 and 1.2 on artificial signals only.

The fast band powers must equal the reference within float64 rounding, the
fast mix must give the same PCM16 samples, the frame envelope must reproduce
``np.interp`` including both edges, and flat or constant inputs must not
divide by zero or emit RuntimeWarning.
"""
from __future__ import annotations

import contextlib
import unittest
import warnings

import numpy as np

from neuroart import m1_av, media
from neuroart.dream import relative_theta

FS = 125


def artificial(seed: int, channels: int = 10, n: int = 3750) -> np.ndarray:
    """Float32 microvolt-like signal: modulated 10 Hz and 20 Hz rhythms plus coloured noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / FS
    a = 1.0 + 0.8 * np.sin(2 * np.pi * t / rng.uniform(5, 12))
    b = 1.0 + 0.6 * np.cos(2 * np.pi * t / rng.uniform(3, 9))
    x = np.empty((channels, n))
    for c in range(channels):
        noise = np.cumsum(rng.normal(0, 1, n)) * 0.05 + rng.normal(0, 3, n)
        x[c] = 12 * a * np.sin(2 * np.pi * 10.3 * t + c) + 5 * b * np.sin(2 * np.pi * 21.7 * t + 2 * c) + noise
    return x.astype(np.float32)


@contextlib.contextmanager
def strict():
    """Turn every warning raised inside the block into an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


class FastPowersTest(unittest.TestCase):
    """Blocked band powers against the original computation."""

    def test_powers_equal_reference(self):
        """Several shapes, lengths not divisible by the step and every chunk size agree within 1e-12 relative."""
        for seed, (ch, n) in enumerate(((10, 3750), (1, 250), (3, 1001), (8, 2504))):
            x = artificial(seed, ch, n)
            s0, a0, b0 = m1_av.window_powers(x)
            for chunk in (1, 7, 32, 10000):
                s1, a1, b1 = m1_av.window_powers(x, method="fast", chunk=chunk)
                np.testing.assert_array_equal(s0, s1)
                np.testing.assert_allclose(a1, a0, rtol=1e-12, atol=0)
                np.testing.assert_allclose(b1, b0, rtol=1e-12, atol=0)
            ra, rb = m1_av.band_reference(x)
            fa, fb = m1_av.band_reference(x, method="fast")
            np.testing.assert_allclose(fa, ra, rtol=1e-12, atol=0)
            np.testing.assert_allclose(fb, rb, rtol=1e-12, atol=0)

    def test_powers_match_scipy_reference(self):
        """The fast path also agrees with the independent scipy periodogram reference."""
        x = artificial(11)
        ia, ib = m1_av.independent_reference(x)
        fa, fb = m1_av.band_reference(x, method="fast")
        np.testing.assert_allclose(fa, ia, rtol=1e-10, atol=0)
        np.testing.assert_allclose(fb, ib, rtol=1e-10, atol=0)

    def test_band_bins(self):
        """At 125 Hz the alpha and beta bins are 16:26 and 26:61; an impossible rate is refused."""
        self.assertEqual(m1_av.band_bins(125), (16, 26, 61))
        with self.assertRaises(ValueError):
            m1_av.band_bins(40)

    def test_unknown_method(self):
        """A misspelt method name is an error, not a silent fallback."""
        x = artificial(1, 2, 500)
        with self.assertRaises(ValueError):
            m1_av.band_reference(x, method="quick")
        with self.assertRaises(ValueError):
            m1_av.synth_audio(m1_av.make_params(*m1_av.band_reference(x)), method="quick")

    def test_short_signal_refused(self):
        """Both paths refuse signals shorter than one window."""
        for method in m1_av.METHODS:
            with self.assertRaises(ValueError):
                m1_av.window_powers(np.zeros((2, 100)), method=method)


class FastAudioTest(unittest.TestCase):
    """Periodic carriers and frame envelopes against the per-sample reference mix."""

    def test_carrier_period(self):
        """4800 samples hold whole cycles of 110, 165, 220 and 880 Hz and whole 960-sample frames."""
        per = m1_av.carrier_period()
        self.assertEqual(per, 4800)
        t = np.arange(per) / media.SR
        np.testing.assert_allclose(m1_av.chord_wave(t), m1_av.chord_wave(t + per / media.SR), atol=1e-9)
        with self.assertRaises(ValueError):
            m1_av.carrier_period((110.5,))

    def test_pcm16_identical(self):
        """Fast and reference mixes give the same PCM16 samples with and without marker tones."""
        for seed in (3, 4, 5):
            params = m1_av.make_params(*m1_av.band_reference(artificial(seed)))
            for markers in (False, True):
                yr = m1_av.synth_audio(params, markers=markers)
                yf = m1_av.synth_audio(params, markers=markers, method="fast")
                self.assertEqual(yr.shape, yf.shape)
                self.assertLess(float(np.abs(yr - yf).max()), 1e-9)
                np.testing.assert_array_equal(np.round(yr * 32767).astype("<i2"), np.round(yf * 32767).astype("<i2"))

    def test_odd_frame_count(self):
        """A frame count that is not a multiple of the 5-frame carrier block is handled."""
        params = {"chord": np.linspace(0.1, 0.5, 13), "brightness": np.linspace(0.18, 0.02, 13)}
        yr = m1_av.synth_audio(params, markers=False)
        yf = m1_av.synth_audio(params, markers=False, method="fast")
        self.assertEqual(yf.size, 13 * 960)
        self.assertLess(float(np.abs(yr - yf).max()), 1e-9)


class EnvelopeTest(unittest.TestCase):
    """Frame-wise linear envelope of the fast mix."""

    def test_edges(self):
        """Frame starts hold the frame values, midpoints are averages and the last frame stays constant."""
        e = m1_av.frame_envelope([1.0, 3.0, 2.0], 4)
        self.assertEqual(e.shape, (3, 4))
        self.assertEqual(e[0, 0], 1.0)
        self.assertEqual(e[1, 0], 3.0)
        self.assertEqual(e[0, 2], 2.0)
        self.assertEqual(e[1, 2], 2.5)
        np.testing.assert_array_equal(e[2], np.full(4, 2.0))

    def test_matches_interp(self):
        """The envelope equals np.interp at every sample, including the constant right edge."""
        rng = np.random.default_rng(8)
        v = rng.uniform(0, 1, 750)
        spf = 960
        t = np.arange(v.size * spf) / (25 * spf)
        ref = np.interp(t, np.arange(v.size) / 25, v)
        np.testing.assert_allclose(m1_av.frame_envelope(v, spf).ravel(), ref, rtol=0, atol=1e-13)

    def test_single_frame_and_empty(self):
        """One frame gives a constant envelope; an empty series is refused."""
        np.testing.assert_array_equal(m1_av.frame_envelope([0.25], 6), np.full((1, 6), 0.25))
        with self.assertRaises(ValueError):
            m1_av.frame_envelope([], 6)


class FlatInputTest(unittest.TestCase):
    """Flat signals and constant theta must not divide by zero."""

    def test_flat_powers(self):
        """Zero and constant signals give zero, finite powers on both paths without warnings."""
        for x in (np.zeros((10, 3750), np.float32), np.full((4, 1000), 7.5, np.float32)):
            with strict():
                for method in m1_av.METHODS:
                    a, b = m1_av.band_reference(x, method=method)
                    self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
                    self.assertEqual(float(np.abs(a).max()), 0.0)
                    self.assertEqual(float(np.abs(b).max()), 0.0)

    def test_flat_scaling_refused(self):
        """A zero range is reported as ValueError instead of producing inf or nan."""
        with strict():
            with self.assertRaises(ValueError):
                m1_av.make_params(np.zeros(750), np.zeros(750))
            with self.assertRaises(ValueError):
                m1_av.scale_positive(np.full(750, 3.0))

    def test_flat_measurements(self):
        """Silent audio and a black frame measure as zero without warnings."""
        with strict():
            chord, harm = m1_av.measure_audio_levels(np.zeros(24000), 25)
            self.assertEqual(float(np.abs(chord).max()), 0.0)
            self.assertEqual(float(np.abs(harm).max()), 0.0)
            amp, lum = media.measure_line(np.zeros((media.H, media.W), np.uint8), m1_av.MEASURE_ROWS, m1_av.MEASURE_COLS)
            self.assertEqual((amp, lum), (0.0, 0.0))

    def test_constant_theta(self):
        """A signal with constant theta share gives a finite theta series, a finite ring and a finite frame."""
        t = np.arange(3750) / FS
        x = np.tile(20 * np.sin(2 * np.pi * 6.0 * t), (10, 1))
        grid = m1_av.default_grid(x.shape[1])
        with strict():
            theta = relative_theta(x, grid)
            ring = (theta - theta.min()) / max(np.ptp(theta), 1e-12)
            self.assertTrue(np.isfinite(theta).all() and np.isfinite(ring).all())
            self.assertLess(float(np.ptp(theta)), 1e-9)
            params = {"time_s": grid, "width": np.full(grid.size, 80.0), "contrast": np.full(grid.size, 200.0)}
            frame = m1_av.TideRenderer(params, markers=False, ring=np.zeros(grid.size)).frame(0)
            self.assertEqual(frame.dtype, np.uint8)


if __name__ == "__main__":
    unittest.main()
