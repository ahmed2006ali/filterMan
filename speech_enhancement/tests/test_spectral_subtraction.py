"""Focused checks for Member 2's spectral subtraction implementation."""

import os
import sys
import unittest

import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from spectral_subtraction import (  # noqa: E402
    estimate_noise_magnitude,
    make_spectral_subtractor,
    spectral_subtraction,
)


class SpectralSubtractionTests(unittest.TestCase):
    def test_noise_estimate_averages_initial_frames(self):
        magnitude = np.array([[1.0, 3.0, 99.0], [2.0, 4.0, 99.0]])

        result = estimate_noise_magnitude(magnitude, noise_frames=2)

        np.testing.assert_allclose(result, [2.0, 3.0])

    def test_noise_estimate_uses_all_frames_when_recording_is_short(self):
        magnitude = np.array([[1.0, 3.0], [2.0, 4.0]])

        result = estimate_noise_magnitude(magnitude, noise_frames=10)

        np.testing.assert_allclose(result, [2.0, 3.0])

    def test_subtracts_shared_noise_profile_and_applies_gain_floor(self):
        magnitude = np.array([[10.0, 2.0], [5.0, 1.0]])
        original = magnitude.copy()

        result = spectral_subtraction(
            magnitude,
            noise_magnitude=np.array([2.0, 1.0]),
            oversubtraction_factor=1.5,
            spectral_floor=0.1,
        )

        np.testing.assert_allclose(result, [[7.0, 0.2], [3.5, 0.1]])
        np.testing.assert_array_equal(magnitude, original)
        self.assertTrue(np.all(result >= 0.0))

    def test_subtracts_time_varying_noise_profile(self):
        magnitude = np.array([[5.0, 5.0], [4.0, 4.0]])
        noise = np.array([[1.0, 3.0], [2.0, 1.0]])

        result = spectral_subtraction(
            magnitude,
            noise_magnitude=noise,
            oversubtraction_factor=1.0,
            spectral_floor=0.0,
        )

        np.testing.assert_allclose(result, [[4.0, 2.0], [2.0, 3.0]])

    def test_default_estimate_is_used_by_pipeline_callback(self):
        magnitude = np.array([[2.0, 10.0], [4.0, 8.0]])
        modifier = make_spectral_subtractor(
            noise_frames=1,
            oversubtraction_factor=1.0,
            spectral_floor=0.0,
        )

        result = modifier(magnitude)

        np.testing.assert_allclose(result, [[0.0, 8.0], [0.0, 4.0]])

    def test_explicit_profile_is_passed_through_pipeline_callback(self):
        magnitude = np.array([[10.0, 2.0], [5.0, 1.0]])
        modifier = make_spectral_subtractor(
            noise_magnitude=np.array([2.0, 1.0]),
            oversubtraction_factor=1.5,
            spectral_floor=0.1,
        )

        result = modifier(magnitude)

        np.testing.assert_allclose(result, [[7.0, 0.2], [3.5, 0.1]])

    def test_invalid_parameters_and_profiles_are_rejected(self):
        magnitude = np.ones((2, 3))

        with self.assertRaises(ValueError):
            estimate_noise_magnitude(magnitude, noise_frames=0)
        with self.assertRaises(ValueError):
            spectral_subtraction(magnitude, oversubtraction_factor=-1.0)
        with self.assertRaises(ValueError):
            spectral_subtraction(magnitude, spectral_floor=1.1)
        with self.assertRaises(ValueError):
            spectral_subtraction(magnitude, noise_magnitude=np.ones(3))
        with self.assertRaises(ValueError):
            spectral_subtraction(magnitude, noise_magnitude=np.ones((2, 2)))


if __name__ == "__main__":
    unittest.main()
