"""Adaptive noise estimation that follows noise which changes over time.

The fixed estimate in spectral_subtraction.py takes the mean of the first
frames and keeps it for the whole recording. That fails when the noise gets
louder or quieter later, or when the recording has no noise-only start.

This module tracks the noise in every frequency bin and every frame, using a
simplified version of minima-controlled recursive averaging (MCRA, Cohen and
Berdugo 2002). Everything is written with basic numpy array operations.

For each bin k and frame m:

1. Smooth the noisy power over time:
       S[k, m] = a_s * S[k, m-1] + (1 - a_s) * |Y[k, m]|^2
2. Track the minimum of S over the last ``window_frames`` frames, Smin[k, m].
   Speech comes and goes, but in a 1-2 s window every bin has some moment
   with no speech, so the minimum follows the noise floor.
3. Simple voice activity detection (VAD) per bin: speech is present when
       S[k, m] > delta * Smin[k, m]
4. Turn that decision into a speech presence probability that rises fast
   and falls slowly (hangover):
       speech:    p[k, m] = a_p * p[k, m-1] + (1 - a_p)
       no speech: p[k, m] = a_r * p[k, m-1]
5. Update the noise only as much as speech is absent:
       a_d' = a_d + (1 - a_d) * p[k, m]
       N[k, m] = a_d' * N[k, m-1] + (1 - a_d') * |Y[k, m]|^2
   While speech is present (p near 1) the noise estimate is frozen; in pauses
   it moves towards the current power. A bin is also frozen in any frame
   where speech is detected right now, or its power is more than delta times
   the current noise estimate, so word onsets do not leak into the noise.

The result is a noise magnitude with the same shape as the spectrogram, which
spectral_subtraction() accepts directly as a 2-D ``noise_magnitude``.

Default frame counts assume the project defaults (16 kHz, hop 200 = 12.5 ms):
window_frames=80 is 1 s.
"""

import numpy as np


__all__ = ["track_noise_magnitude"]


def _sliding_minimum(values, window):
    """Causal minimum over the last ``window`` frames for each row.

    out[:, m] = min(values[:, max(0, m - window + 1) : m + 1])

    Computed in blocks (van Herk / Gil-Werman idea): inside each block of
    ``window`` frames we keep a running minimum from the left and one from
    the right; the window minimum is the smaller of the two that cover it.
    That costs O(bins * frames) instead of O(bins * frames * window).
    """
    bins, frames = values.shape
    if window <= 1:
        return values.copy()
    pad = (-frames) % window
    padded = np.concatenate(
        [values, np.full((bins, pad), np.inf)], axis=1
    ) if pad else values
    blocks = padded.reshape(bins, -1, window)
    left = np.minimum.accumulate(blocks, axis=2).reshape(bins, -1)
    right = np.minimum.accumulate(blocks[:, :, ::-1], axis=2)[:, :, ::-1].reshape(bins, -1)

    out = np.empty_like(values)
    idx = np.arange(frames)
    start = idx - window + 1
    full = start >= 0
    # Windows that start before frame 0: minimum from frame 0 up to m.
    out[:, ~full] = np.minimum.accumulate(values[:, : max(1, window - 1)], axis=1)[:, idx[~full]]
    # Full windows [start, m]: right-min at start covers start..end of its
    # block, left-min at m covers block start..m.
    out[:, full] = np.minimum(right[:, start[full]], left[:, idx[full]])
    return out


def track_noise_magnitude(
    magnitude,
    *,
    window_frames=80,
    power_smoothing=0.7,
    speech_threshold=5.0,
    presence_smoothing=0.2,
    presence_release=0.9,
    noise_smoothing=0.95,
    init_frames=5,
):
    """Estimate a time-varying noise magnitude from the noisy magnitude only.

    Args:
        magnitude: Nonnegative STFT magnitude, shape (bins, frames).
        window_frames: Length of the minimum-tracking window in frames.
            Longer is safer during long words; shorter reacts faster when the
            noise level changes.
        power_smoothing: a_s, time smoothing of the noisy power (0..1).
        speech_threshold: delta, ratio S / Smin above which a bin counts as
            speech (5 is about 7 dB).
        presence_smoothing: a_p, how fast the speech presence probability
            rises when the VAD says speech (small = fast).
        presence_release: how slowly it falls again when the VAD says no
            speech (close to 1 = slow, a "hangover" after each word).
        noise_smoothing: a_d, how slowly the noise estimate moves in pauses.
        init_frames: Frames averaged to start the noise estimate.

    Returns:
        Noise magnitude with the same shape as ``magnitude``.
    """
    Y = np.asarray(magnitude, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[0] == 0 or Y.shape[1] == 0:
        raise ValueError("magnitude must have shape (frequency bins, time frames)")
    if not np.all(np.isfinite(Y)) or np.any(Y < 0):
        raise ValueError("magnitude must contain finite, nonnegative values")
    for name, value in (("power_smoothing", power_smoothing),
                        ("presence_smoothing", presence_smoothing),
                        ("presence_release", presence_release),
                        ("noise_smoothing", noise_smoothing)):
        if not 0.0 <= float(value) < 1.0:
            raise ValueError("%s must be in [0, 1)" % name)
    if speech_threshold <= 1.0:
        raise ValueError("speech_threshold must be greater than 1")
    window_frames = max(1, int(window_frames))
    init_frames = max(1, int(init_frames))

    power = Y ** 2
    bins, frames = power.shape

    # Step 1: recursive smoothing over time (needs a loop over frames).
    S = np.empty_like(power)
    S[:, 0] = power[:, 0]
    for m in range(1, frames):
        S[:, m] = power_smoothing * S[:, m - 1] + (1.0 - power_smoothing) * power[:, m]

    # Step 2: minimum of S over the last window_frames frames.
    S_min = _sliding_minimum(S, window_frames)

    # Steps 3-5: VAD, presence probability and noise update.
    eps = 1e-12
    speech_present = S > speech_threshold * (S_min + eps)
    noise = np.empty_like(power)
    n = np.mean(power[:, :init_frames], axis=1)
    p = np.zeros(bins)
    for m in range(frames):
        # Rise fast when speech appears, fall slowly after it stops
        # ("hangover"), so one missed frame inside a word does not let
        # speech leak into the noise estimate.
        present = speech_present[:, m]
        p = np.where(present,
                     presence_smoothing * p + (1.0 - presence_smoothing),
                     presence_release * p)
        a_d = noise_smoothing + (1.0 - noise_smoothing) * p
        # Never update a bin in a frame that looks like speech right now,
        # either by the smoothed test above or because its raw power is far
        # above the current noise estimate (catches word onsets, where the
        # smoothed power is still catching up).
        # The reference is the larger of the noise estimate and the tracked
        # minimum, so after a jump to louder noise the minimum catches up
        # within one window and the estimate is allowed to rise again.
        reference = np.maximum(n, S_min[:, m])
        frozen = present | (power[:, m] > speech_threshold * reference)
        a_d = np.where(frozen, 1.0, a_d)
        n = a_d * n + (1.0 - a_d) * power[:, m]
        noise[:, m] = n

    return np.sqrt(noise)
