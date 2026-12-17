import numpy as np


def _align_signals(clean, test):
    clean = np.asarray(clean, dtype=np.float64).ravel()
    test = np.asarray(test, dtype=np.float64).ravel()
    length = min(len(clean), len(test))
    return clean[:length], test[:length]


def compute_snr(clean, test, eps=1e-12):
    clean, test = _align_signals(clean, test)
    noise = test - clean
    signal_power = np.sum(clean ** 2)
    noise_power = np.sum(noise ** 2)
    return float(10.0 * np.log10((signal_power + eps) / (noise_power + eps)))


def compute_snr_improvement(clean, noisy, enhanced):
    snr_before = compute_snr(clean, noisy)
    snr_after = compute_snr(clean, enhanced)
    return snr_before, snr_after, snr_after - snr_before


def compute_mse(clean, test):
    clean, test = _align_signals(clean, test)
    return float(np.mean((clean - test) ** 2))


def compute_segmental_snr(clean, test, fs, frame_ms=25.0, eps=1e-12):
    clean, test = _align_signals(clean, test)
    frame_len = max(1, int(round(fs * frame_ms / 1000.0)))
    num_frames = len(clean) // frame_len
    if num_frames == 0:
        return compute_snr(clean, test, eps=eps)

    seg_snrs = []
    for i in range(num_frames):
        start = i * frame_len
        end = start + frame_len
        c_frame = clean[start:end]
        n_frame = test[start:end] - c_frame
        c_pow = np.sum(c_frame ** 2)
        if c_pow < 1e-8:
            continue
        n_pow = np.sum(n_frame ** 2)
        frame_snr = 10.0 * np.log10((c_pow + eps) / (n_pow + eps))
        seg_snrs.append(np.clip(frame_snr, -10.0, 35.0))

    if not seg_snrs:
        return compute_snr(clean, test, eps=eps)
    return float(np.mean(seg_snrs))
