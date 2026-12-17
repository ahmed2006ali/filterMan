"""
make_samples.py - Create small synthetic WAV files for testing Module 1.

These are NOT speech. They are test signals (tones, chirps, noise) with
known properties, so we can check loading, stereo->mono and reconstruction.
Sample 6 (speech_like_*) is a synthetic voice-like signal plus fan noise,
used by demo.py. A real speech recording can replace it: put the clean
recording in samples/ and pass it with --clean.

Run:  python make_samples.py
"""

import os
import numpy as np

from audio_io import save_audio

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "samples")


def make_speech_fan_pair(fs, duration, lead_in, snr_db, rng):
    """
    Voice-like signal (harmonics of a pitch that glides between 110 and 200 Hz,
    switched on and off like syllables) plus fan noise (60/120/180 Hz hum and
    low-passed "air" noise) mixed at snr_db. Returns (clean, noisy).
    """
    n = int(duration * fs)
    t = np.arange(n) / fs

    pitch = 155 + 45 * np.sin(2 * np.pi * 0.7 * t)          # Hz, slowly changing
    phase_acc = 2 * np.pi * np.cumsum(pitch) / fs
    voice = np.zeros(n)
    for h in range(1, 13):                                  # 12 harmonics, falling 1/h
        voice += np.sin(h * phase_acc) / h
    syllables = np.clip(np.sin(2 * np.pi * 2.2 * t), 0, None) ** 0.5
    clean = voice * syllables
    clean[t < lead_in] = 0.0

    hum = (0.6 * np.sin(2 * np.pi * 60 * t) + 0.35 * np.sin(2 * np.pi * 120 * t)
           + 0.2 * np.sin(2 * np.pi * 180 * t))
    white = rng.standard_normal(n + 16)
    c = np.cumsum(white)
    air = (c[16:] - c[:-16]) / 16                           # 16-sample moving average
    fan = hum + 1.5 * air

    p_clean = np.mean(clean ** 2)
    fan *= np.sqrt(p_clean / (10 ** (snr_db / 10)) / np.mean(fan ** 2))
    noisy = clean + fan
    scale = 0.9 / np.max(np.abs(noisy))
    return clean * scale, noisy * scale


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

    # 6) Demo pair for demo.py: speech-like signal, clean and with fan noise at 5 dB.
    #    The first 0.5 s has no "speech", so the noise can be estimated there.
    fs = 16000
    clean, noisy = make_speech_fan_pair(fs, duration=4.0, lead_in=0.5, snr_db=5.0, rng=rng)
    save_audio(os.path.join(SAMPLES, "speech_like_clean_16k.wav"), clean, fs)
    save_audio(os.path.join(SAMPLES, "speech_like_fan_noisy_16k.wav"), noisy, fs)

    print("Samples written to", SAMPLES)
    for name in sorted(os.listdir(SAMPLES)):
        print("  ", name)


if __name__ == "__main__":
    make_samples()
