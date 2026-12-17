"""Magnitude-domain spectral subtraction for speech enhancement.

The function accepts the one-sided magnitude STFT produced by the shared
speech_enhancement pipeline. It does not alter phase; the pipeline recombines
the returned magnitude with the original phase before inverse STFT.
"""

import math
import numbers
import operator

import numpy as np

from noise_tracking import track_noise_magnitude


__all__ = [
    "estimate_noise_magnitude",
    "spectral_subtraction",
    "make_spectral_subtractor",
    "NOISE_MODES",
]


def _as_magnitude_matrix(magnitude):
    """Return a validated float64 (frequency bins x time frames) matrix."""
    values = np.asarray(magnitude)
    if np.iscomplexobj(values) or not np.issubdtype(values.dtype, np.number):
        raise TypeError("magnitude must be a real numeric 2-D array")
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("magnitude must have shape (frequency bins, time frames)")
    if values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("magnitude must contain at least one bin and one frame")
    if not np.all(np.isfinite(values)):
        raise ValueError("magnitude must contain only finite values")
    if np.any(values < 0):
        raise ValueError("magnitude values cannot be negative")
    return values


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("%s must be a positive integer" % name)
    try:
        result = operator.index(value)
    except TypeError as error:
        raise TypeError("%s must be a positive integer" % name) from error
    if result <= 0:
        raise ValueError("%s must be a positive integer" % name)
    return result


def _finite_real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise TypeError("%s must be a real number" % name)
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("%s must be finite" % name)
    return result


def estimate_noise_magnitude(magnitude, noise_frames=10):
    """Estimate a stationary noise magnitude profile from initial STFT frames.

    The estimate is the mean magnitude of the first ``noise_frames`` columns.
    If the recording has fewer frames, all available frames are used. This
    assumes the beginning contains a short noise-only or mostly-noise segment;
    pass an explicit profile to :func:`spectral_subtraction` when that
    assumption does not fit the recording.

    Args:
        magnitude: Nonnegative STFT magnitude with shape (bins, frames).
        noise_frames: Number of initial frames used for the noise estimate.

    Returns:
        A nonnegative one-dimensional profile with one value per frequency bin.
    """
    values = _as_magnitude_matrix(magnitude)
    count = min(_positive_integer(noise_frames, "noise_frames"), values.shape[1])
    return np.mean(values[:, :count], axis=1)


def _noise_profile(noise_magnitude, expected_shape):
    profile = np.asarray(noise_magnitude)
    if np.iscomplexobj(profile) or not np.issubdtype(profile.dtype, np.number):
        raise TypeError("noise_magnitude must be a real numeric array")
    profile = np.asarray(profile, dtype=np.float64)
    if profile.ndim == 1:
        if profile.shape[0] != expected_shape[0]:
            raise ValueError("1-D noise_magnitude must have one value per frequency bin")
        profile = profile[:, np.newaxis]
    elif profile.ndim == 2:
        if profile.shape != expected_shape:
            raise ValueError("2-D noise_magnitude must match the magnitude shape")
    else:
        raise ValueError("noise_magnitude must have shape (bins,) or (bins, frames)")
    if not np.all(np.isfinite(profile)) or np.any(profile < 0):
        raise ValueError("noise_magnitude must contain finite, nonnegative values")
    return profile


def spectral_subtraction(
    magnitude,
    *,
    noise_magnitude=None,
    noise_frames=10,
    oversubtraction_factor=1.5,
    spectral_floor=0.02,
):
    """Reduce an STFT magnitude using classical spectral subtraction.

    For each frequency bin ``k`` and frame ``m`` the output is

        max(Y[k, m] - alpha * N[k, m], beta * Y[k, m])

    where ``Y`` is the noisy magnitude, ``N`` is the estimated noise magnitude,
    ``alpha`` is ``oversubtraction_factor``, and ``beta`` is ``spectral_floor``.
    A 1-D noise profile is shared across frames. A 2-D profile can vary per
    frame, allowing an upstream noise tracker to represent changing noise.

    By default, ``N`` is estimated as the mean of the first ``noise_frames``
    magnitude columns. That uses only the noisy input and no separate reference
    recording. The initial segment should contain little or no speech for the
    best estimate. The original STFT phase is deliberately left to the caller.

    Args:
        magnitude: Nonnegative magnitude spectrogram shaped (bins, frames).
        noise_magnitude: Optional nonnegative profile shaped (bins,) or
            (bins, frames). If omitted, estimate it from the initial frames.
        noise_frames: Initial frame count for the default noise estimate.
        oversubtraction_factor: Noise subtraction strength; larger values
            remove more noise but can damage speech.
        spectral_floor: Fraction of the observed magnitude retained as a floor,
            from 0 (no floor) to 1 (no attenuation).

    Returns:
        A new nonnegative magnitude matrix with the same shape as the input.
    """
    observed = _as_magnitude_matrix(magnitude)
    factor = _finite_real(oversubtraction_factor, "oversubtraction_factor")
    floor = _finite_real(spectral_floor, "spectral_floor")
    if factor < 0:
        raise ValueError("oversubtraction_factor cannot be negative")
    if not 0.0 <= floor <= 1.0:
        raise ValueError("spectral_floor must be between 0 and 1")

    if noise_magnitude is None:
        noise = estimate_noise_magnitude(observed, noise_frames)[:, np.newaxis]
    else:
        noise = _noise_profile(noise_magnitude, observed.shape)

    return np.maximum(observed - factor * noise, floor * observed)


NOISE_MODES = ("fixed", "adaptive")


def make_spectral_subtractor(
    *,
    noise_magnitude=None,
    noise_frames=10,
    oversubtraction_factor=1.5,
    spectral_floor=0.02,
    noise_mode="fixed",
    tracker_options=None,
):
    """Create a configured ``modify_magnitude`` callback for the shared pipeline.

    Pass ``noise_magnitude`` when a noise profile is available separately. It
    can be a one-dimensional profile shared across time or a two-dimensional
    profile matching the spectrogram. If omitted, the callback estimates noise
    from the input itself, depending on ``noise_mode``:

    * ``"fixed"`` (default): mean of the first ``noise_frames`` frames, kept
      for the whole recording. Best for steady noise (fan) with a short
      noise-only start.
    * ``"adaptive"``: a noise estimate per frame from
      :func:`noise_tracking.track_noise_magnitude` (minimum tracking + simple
      VAD). Follows noise that changes over time and does not need a
      noise-only start. ``tracker_options`` is passed to that function.

    Example::

        modify_magnitude = make_spectral_subtractor(
            noise_frames=12, oversubtraction_factor=1.4, spectral_floor=0.02
        )
        enhance_file("noisy.wav", "enhanced.wav", modify_magnitude=modify_magnitude)
    """

    frames = _positive_integer(noise_frames, "noise_frames")
    factor = _finite_real(oversubtraction_factor, "oversubtraction_factor")
    floor = _finite_real(spectral_floor, "spectral_floor")
    if factor < 0:
        raise ValueError("oversubtraction_factor cannot be negative")
    if not 0.0 <= floor <= 1.0:
        raise ValueError("spectral_floor must be between 0 and 1")
    if noise_mode not in NOISE_MODES:
        raise ValueError("noise_mode must be one of %s" % (NOISE_MODES,))
    options = dict(tracker_options or {})

    def modify_magnitude(magnitude):
        noise = noise_magnitude
        if noise is None and noise_mode == "adaptive":
            noise = track_noise_magnitude(magnitude, **options)
        return spectral_subtraction(
            magnitude,
            noise_magnitude=noise,
            noise_frames=frames,
            oversubtraction_factor=factor,
            spectral_floor=floor,
        )

    modify_magnitude.__name__ = "spectral_subtraction_modifier"
    return modify_magnitude
