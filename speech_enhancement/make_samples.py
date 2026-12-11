"""
make_samples.py - Create small synthetic WAV files for testing Module 1.

These are NOT speech. They are test signals (tones, chirps, noise) with
known properties, so we can check loading, stereo->mono and reconstruction.
Real speech + fan-noise recordings come from the dataset member (Member 4).

Run:  python make_samples.py
"""

import os
import numpy as np

from audio_io import save_audio

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "samples")


def make_samples():
    os.makedirs(SAMPLES, exist_ok=True)
    rng = np.random.default_rng(0)

    # 1) 2 s mono, 16 kHz: a "speech-like" mix of tones that switch on and off
    fs = 16000
    t = np.arange(2 * fs) / fs
    envelope = (np.sin(2 * np.pi * 3 * t) > 0).astype(float)      # on/off 3 times per second
    tones = 0.3 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 660 * t)
    save_audio(os.path.join(SAMPLES, "tones_mono_16k.wav"), envelope * tones, fs)

    # 2) Same tones plus steady white noise (like a fan) -> noisy input for Member 2
    noisy = envelope * tones + 0.05 * rng.standard_normal(len(t))
    save_audio(os.path.join(SAMPLES, "tones_noisy_16k.wav"), noisy, fs)

    # 3) Stereo 44.1 kHz: left = 440 Hz, right = 880 Hz
    fs = 44100
    t = np.arange(int(1.5 * fs)) / fs
    left = 0.4 * np.sin(2 * np.pi * 440 * t)
    right = 0.4 * np.sin(2 * np.pi * 880 * t)
    save_audio(os.path.join(SAMPLES, "stereo_44k.wav"), np.column_stack([left, right]), fs)

    # 4) Odd length chirp (frequency sweeps 100 Hz -> 4 kHz), 8 kHz, 12345 samples
    fs = 8000
    n = 12345
    t = np.arange(n) / fs
    duration = n / fs
    chirp = 0.5 * np.sin(2 * np.pi * (100 * t + (4000 - 100) / (2 * duration) * t ** 2))
    save_audio(os.path.join(SAMPLES, "chirp_odd_8k.wav"), chirp, fs)

    # 5) Very short file: 150 samples (shorter than one 25 ms frame at 16 kHz)
    fs = 16000
    save_audio(os.path.join(SAMPLES, "short_150_samples.wav"),
               0.3 * rng.standard_normal(150), fs)

    print("Samples written to", SAMPLES)
    for name in sorted(os.listdir(SAMPLES)):
        print("  ", name)


if __name__ == "__main__":
    make_samples()
