# Member 2: Spectral Subtraction

This module reduces estimated background noise in the magnitude spectrogram
while keeping the noisy STFT phase for reconstruction. It uses NumPy only and
does not call a prebuilt speech enhancement or noise removal library.

## Method

For each frequency bin, estimate the noise magnitude by averaging the first few
STFT frames. The default uses 10 frames from the same noisy recording, so it
does not need a separate noise reference. This estimate works best when the
recording begins with a short pause or a mostly noise-only segment.

For noisy magnitude `Y` and noise estimate `N`, spectral subtraction computes:

    enhanced = max(Y - alpha * N, beta * Y)

`alpha` is the oversubtraction factor. Increasing it removes more noise but can
also weaken speech. `beta` is the spectral floor; it limits attenuation in each
time-frequency bin and can reduce isolated musical tones caused by subtraction.

The default noise estimate is stationary. For changing background noise, the
core function also accepts a time-varying noise profile shaped like the full
magnitude spectrogram. That profile can be supplied by a noise tracker built
from the same recording; no reference recording is required.

## Use with the shared pipeline

    from pipeline import enhance_file
    from spectral_subtraction import make_spectral_subtractor

    modify_magnitude = make_spectral_subtractor(
        noise_frames=10,
        oversubtraction_factor=1.5,
        spectral_floor=0.02,
    )
    original, enhanced, sample_rate = enhance_file(
        "noisy.wav", "enhanced.wav", modify_magnitude=modify_magnitude
    )

`enhance_file` performs STFT and inverse STFT. The callback changes only the
magnitude; the shared pipeline recombines it with the original phase.

## Public functions

- `estimate_noise_magnitude(magnitude, noise_frames=10)` returns the initial
  stationary noise estimate as a one-dimensional frequency profile.
- `spectral_subtraction(magnitude, ...)` performs the subtraction. An optional
  one-dimensional noise profile is shared across frames; a two-dimensional
  profile supplies a separate estimate for every frame.
- `make_spectral_subtractor(...)` returns a configured callback for
  `process_signal` or `enhance_file`. It can estimate noise from the first
  `noise_frames` of the recording, or accept an explicit `noise_magnitude`
  profile at construction time. The profile may be one-dimensional (shared
  over all frames) or match the full spectrogram shape.
