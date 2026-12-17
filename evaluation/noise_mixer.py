import numpy as np


def generate_speech_like_signal(fs=16000, duration=3.0, silence_sec=0.35):
    total_samples = int(fs * duration)
    silence_samples = int(fs * silence_sec)
    speech_samples = total_samples - silence_samples

    t = np.arange(speech_samples) / fs
    envelope = (np.sin(2.0 * np.pi * 2.5 * t) > -0.2).astype(np.float64)
    formants = (
        0.35 * np.sin(2.0 * np.pi * 200.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 550.0 * t)
        + 0.15 * np.sin(2.0 * np.pi * 1100.0 * t)
    )
    speech = envelope * formants
    return np.concatenate([np.zeros(silence_samples, dtype=np.float64), speech])


def generate_noise(noise_type, num_samples, fs=16000, seed=42):
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples) / fs
    white = rng.standard_normal(num_samples)

    if noise_type == "white":
        return white

    if noise_type == "fan":
        hum = (
            0.6 * np.sin(2.0 * np.pi * 60.0 * t)
            + 0.35 * np.sin(2.0 * np.pi * 120.0 * t)
            + 0.2 * np.sin(2.0 * np.pi * 180.0 * t)
        )
        kernel_size = max(3, int(fs / 1000))
        kernel = np.ones(kernel_size) / kernel_size
        air_rush = np.convolve(white, kernel, mode="same")
        return hum + 1.5 * air_rush

    if noise_type == "jump":
        # Steady noise that suddenly gets 3x louder (about +9.5 dB) after the
        # first third, e.g. a fan switched to a higher speed or a truck
        # passing. A noise estimate taken only from the opening frames misses
        # the louder part.
        gain = np.ones(num_samples)
        gain[num_samples // 3:] = 3.0
        return white * gain

    if noise_type == "changing":
        modulation = 0.6 + 0.4 * np.sin(2.0 * np.pi * 0.5 * t)
        return white * modulation

    raise ValueError(f"Unknown noise type: {noise_type}")


def mix_at_snr(clean, noise, target_snr_db, eps=1e-12):
    clean = np.asarray(clean, dtype=np.float64).ravel()
    noise = np.asarray(noise, dtype=np.float64).ravel()

    if len(noise) < len(clean):
        repeats = int(np.ceil(len(clean) / len(noise)))
        noise = np.tile(noise, repeats)
    noise = noise[: len(clean)]

    clean_power = np.mean(clean ** 2)
    noise_power = np.mean(noise ** 2)
    target_noise_power = clean_power / (10.0 ** (target_snr_db / 10.0))
    scale = np.sqrt(target_noise_power / (noise_power + eps))
    scaled_noise = noise * scale
    noisy = clean + scaled_noise

    peak = np.max(np.abs(noisy))
    if peak > 0.99:
        factor = 0.99 / peak
        return clean * factor, noisy * factor
    return clean, noisy
