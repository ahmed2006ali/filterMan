"""Checks for the adaptive noise tracker (noise_tracking.py)."""

import os
import sys
import unittest

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from noise_tracking import _sliding_minimum, track_noise_magnitude  # noqa: E402
from pipeline import process_signal  # noqa: E402
from spectral_subtraction import make_spectral_subtractor  # noqa: E402
from stft import default_params, magnitude, stft  # noqa: E402


def _snr(clean, test):
    n = min(len(clean), len(test))
    err = test[:n] - clean[:n]
    return 10 * np.log10(np.sum(clean[:n] ** 2) / np.sum(err ** 2))


def _speech_like(fs, seconds, silence=0.35):
    """Tones switched on and off like syllables, after a short silence."""
    t = np.arange(int(fs * (seconds - silence))) / fs
    on = (np.sin(2 * np.pi * 2.5 * t) > -0.2).astype(float)
    tones = (0.35 * np.sin(2 * np.pi * 200 * t) + 0.25 * np.sin(2 * np.pi * 550 * t)
             + 0.15 * np.sin(2 * np.pi * 1100 * t))
    return np.concatenate([np.zeros(int(fs * silence)), on * tones])


class SlidingMinimumTests(unittest.TestCase):
    def test_matches_brute_force(self):
        rng = np.random.default_rng(0)
        for frames, window in [(1, 5), (7, 3), (50, 7), (121, 80), (300, 80), (10, 1)]:
            values = rng.random((4, frames))
            expected = np.stack(
                [values[:, max(0, m - window + 1):m + 1].min(axis=1) for m in range(frames)],
                axis=1)
            np.testing.assert_allclose(_sliding_minimum(values, window), expected)


class NoiseTrackerTests(unittest.TestCase):
    fs = 16000

    def setUp(self):
        self.params = default_params(self.fs)
        self.rng = np.random.default_rng(1)

    def _mag(self, x):
        return magnitude(stft(x, **self.params))

    def test_shape_and_nonnegative(self):
        mag = self._mag(self.rng.standard_normal(self.fs))
        noise = track_noise_magnitude(mag)
        self.assertEqual(noise.shape, mag.shape)
        self.assertTrue(np.all(noise >= 0))

    def test_follows_stationary_noise_level(self):
        noise = 0.1 * self.rng.standard_normal(3 * self.fs)
        mag = self._mag(noise)
        est = track_noise_magnitude(mag)
        ratio_db = 10 * np.log10(np.mean(est[:, 40:] ** 2) / np.mean(mag[:, 40:] ** 2))
        self.assertLess(abs(ratio_db), 1.5)

    def test_follows_noise_that_gets_louder(self):
        n = 6 * self.fs
        gain = np.ones(n)
        gain[n // 3:] = 3.0
        noise = 0.05 * self.rng.standard_normal(n) * gain
        mag = self._mag(noise)
        est = track_noise_magnitude(mag)
        late = slice(mag.shape[1] - 100, mag.shape[1])
        ratio_db = 10 * np.log10(np.mean(est[:, late] ** 2) / np.mean(mag[:, late] ** 2))
        self.assertLess(abs(ratio_db), 2.0)          # caught up with the louder noise

    def test_speech_does_not_leak_into_noise(self):
        clean = _speech_like(self.fs, 4.0)
        noise = 0.05 * self.rng.standard_normal(len(clean))
        est = track_noise_magnitude(self._mag(clean + noise))
        true_noise = self._mag(noise)
        bins = [round(f * self.params["n_fft"] / self.fs) for f in (200, 550, 1100)]
        ratio_db = 10 * np.log10(np.mean(est[bins] ** 2) / np.mean(true_noise[bins] ** 2))
        self.assertLess(ratio_db, 2.0)               # speech bins not taken as noise

    def test_adaptive_subtraction_beats_fixed_when_noise_jumps(self):
        clean = _speech_like(self.fs, 6.0)
        gain = np.ones(len(clean))
        gain[len(clean) // 3:] = 3.0
        noise = self.rng.standard_normal(len(clean)) * gain
        noise *= np.sqrt(np.mean(clean ** 2) / np.mean(noise ** 2) / 10 ** 0.5)  # 5 dB
        noisy = clean + noise
        fixed = process_signal(noisy, self.fs, modify_magnitude=make_spectral_subtractor())
        adaptive = process_signal(noisy, self.fs,
                                  modify_magnitude=make_spectral_subtractor(noise_mode="adaptive"))
        self.assertGreater(_snr(clean, adaptive), _snr(clean, fixed) + 1.0)
        self.assertGreater(_snr(clean, adaptive), _snr(clean, noisy) + 3.0)

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            track_noise_magnitude(np.ones(5))
        with self.assertRaises(ValueError):
            track_noise_magnitude(-np.ones((3, 3)))
        with self.assertRaises(ValueError):
            track_noise_magnitude(np.ones((3, 3)), speech_threshold=1.0)
        with self.assertRaises(ValueError):
            make_spectral_subtractor(noise_mode="magic")


if __name__ == "__main__":
    unittest.main()
