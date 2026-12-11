"""
tests/test_module1.py - Verification tests for Module 1.

numpy.fft, scipy.signal and soundfile are used HERE ONLY, to check our
from-scratch code. This is what the Milestone 1 rule allows.

Run either way:
    python tests/test_module1.py        (prints the numbers)
    python -m pytest tests -v           (if pytest is installed)
"""

import os
import sys
import tempfile
import time

import numpy as np

# Make the project folder importable when running this file directly.
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)

from fft import fft, ifft, dft, next_power_of_two                       # noqa: E402
from windows import hann, hamming, get_window                           # noqa: E402
from stft import (stft, istft, default_params, magnitude, phase,        # noqa: E402
                  combine_magnitude_phase, check_reconstruction,
                  frequency_axis)
from audio_io import load_audio, save_audio, to_mono                    # noqa: E402
from pipeline import process_signal, enhance_file                       # noqa: E402

RNG = np.random.default_rng(42)
TOL = 1e-9          # "equal up to floating-point rounding"
RESULTS = []        # (test name, number) pairs printed at the end


def report(name, value):
    RESULTS.append((name, value))


# ---------------------------------------------------------------- FFT ----

def test_fft_matches_numpy():
    worst = 0.0
    for N in [1, 2, 4, 8, 16, 64, 256, 512, 1024, 2048, 4096]:
        x = RNG.standard_normal(N) + 1j * RNG.standard_normal(N)
        error = np.max(np.abs(fft(x) - np.fft.fft(x)))
        assert error < TOL * N, "N=%d error %g" % (N, error)
        worst = max(worst, error)
    report("fft vs numpy.fft, worst error (N=1..4096)", worst)


def test_fft_matches_dft_formula():
    x = RNG.standard_normal(64)
    error = np.max(np.abs(fft(x) - dft(x)))
    assert error < TOL
    report("fft vs textbook DFT formula (N=64)", error)


def test_ifft_round_trip_and_numpy():
    x = RNG.standard_normal(1024)
    round_trip = np.max(np.abs(ifft(fft(x)) - x))
    X = RNG.standard_normal(1024) + 1j * RNG.standard_normal(1024)
    vs_numpy = np.max(np.abs(ifft(X) - np.fft.ifft(X)))
    assert round_trip < TOL and vs_numpy < TOL
    report("ifft(fft(x)) - x, max error (N=1024)", round_trip)
    report("ifft vs numpy.fft.ifft (N=1024)", vs_numpy)


def test_fft_on_many_frames_at_once():
    frames = RNG.standard_normal((50, 512))
    error = np.max(np.abs(fft(frames) - np.fft.fft(frames, axis=-1)))
    assert error < TOL
    report("fft on 50x512 matrix vs numpy, max error", error)


def test_fft_known_values():
    # A pure cosine at bin 3 of a 16-point FFT puts N/2 = 8 in bins 3 and 13.
    N = 16
    n = np.arange(N)
    X = fft(np.cos(2 * np.pi * 3 * n / N))
    expected = np.zeros(N)
    expected[3] = expected[13] = 8
    assert np.max(np.abs(X - expected)) < TOL
    # An impulse has a flat spectrum of ones.
    assert np.max(np.abs(fft(np.eye(1, 8)[0]) - 1)) < TOL


def test_fft_rejects_bad_length():
    try:
        fft(np.ones(400))
    except ValueError:
        return
    raise AssertionError("fft should reject length 400")


def test_next_power_of_two():
    assert [next_power_of_two(n) for n in [1, 2, 3, 400, 512, 513, 1102]] == \
           [1, 2, 4, 512, 512, 1024, 2048]


# ------------------------------------------------------------ windows ----

def test_windows_match_scipy():
    from scipy.signal import get_window as scipy_window
    worst = 0.0
    for N in [8, 400, 512, 1102]:
        worst = max(worst, np.max(np.abs(hann(N) - scipy_window("hann", N))))
        worst = max(worst, np.max(np.abs(hamming(N) - scipy_window("hamming", N))))
    assert worst < TOL
    report("hann/hamming vs scipy (periodic), max error", worst)


def test_hann_cola_at_50_percent():
    # Periodic Hann frames shifted by N/2 sum to exactly 1 (COLA).
    N = 400
    w = hann(N)
    total = w[: N // 2] + w[N // 2:]
    assert np.max(np.abs(total - 1)) < TOL


# --------------------------------------------------------------- STFT ----

def test_stft_shape_and_axis():
    fs = 16000
    params = default_params(fs)
    assert params == {"frame_len": 400, "hop": 200, "n_fft": 512, "window": "hann"}
    x = RNG.standard_normal(fs)                  # 1 s
    S = stft(x, **params)
    assert S.shape[0] == 257                     # 512/2 + 1 bins
    freqs = frequency_axis(512, fs)
    assert freqs[0] == 0 and freqs[-1] == fs / 2
    report("STFT shape for 1 s at 16 kHz (bins x frames)", "%d x %d" % S.shape)


def test_stft_matches_numpy_rfft_per_frame():
    # Build the same frames by hand and transform with numpy's rfft.
    frame_len, hop, n_fft = 400, 200, 512
    x = RNG.standard_normal(5000)
    S = stft(x, frame_len, hop, n_fft)
    pad = frame_len // 2
    padded = np.concatenate([np.zeros(pad), x, np.zeros(pad + frame_len)])
    w = hann(frame_len)
    worst = 0.0
    for m in range(S.shape[1]):
        frame = padded[m * hop: m * hop + frame_len] * w
        reference = np.fft.rfft(frame, n=n_fft)
        worst = max(worst, np.max(np.abs(S[:, m] - reference)))
    assert worst < TOL
    report("stft vs numpy rfft of each frame, max error", worst)


def test_stft_matches_scipy():
    from scipy.signal import stft as scipy_stft
    frame_len, hop, n_fft = 400, 200, 512
    x = RNG.standard_normal(8000)
    S = stft(x, frame_len, hop, n_fft)
    _, _, Z = scipy_stft(x, window="hann", nperseg=frame_len, noverlap=frame_len - hop,
                         nfft=n_fft, boundary="zeros", padded=True)
    Z = Z * np.sum(hann(frame_len))       # scipy divides by sum(window); undo it
    frames = min(S.shape[1], Z.shape[1])
    error = np.max(np.abs(S[:, :frames] - Z[:, :frames]))
    assert error < TOL
    report("stft vs scipy.signal.stft, max error", error)


def test_stft_finds_a_tone():
    fs = 16000
    params = default_params(fs)
    t = np.arange(fs) / fs
    x = np.sin(2 * np.pi * 1000 * t)
    mag = magnitude(stft(x, **params))
    peak_bin = int(np.argmax(mag[:, mag.shape[1] // 2]))
    peak_hz = frequency_axis(params["n_fft"], fs)[peak_bin]
    assert abs(peak_hz - 1000) <= fs / params["n_fft"]   # within one bin (31.25 Hz)
    report("1000 Hz tone detected at (Hz)", peak_hz)


# --------------------------------------------- reconstruction (iSTFT) ----

def test_round_trip_many_settings():
    cases = [
        # (fs, frame_ms, overlap, window, length)
        (16000, 25, 0.5, "hann", 16000),
        (16000, 25, 0.75, "hann", 16000),
        (16000, 25, 0.5, "hamming", 16000),
        (16000, 32, 0.5, "hann", 16000),      # frame_len 512 = n_fft, no zero-padding
        (44100, 25, 0.5, "hann", 44100),      # frame_len 1102 -> n_fft 2048
        (22050, 25, 0.5, "hann", 22050),      # odd frame_len 551
        (8000, 25, 0.5, "hann", 12345),       # odd signal length
        (16000, 25, 0.5, "hann", 150),        # shorter than one frame
        (16000, 25, 0.5, "hann", 1),          # a single sample
    ]
    worst_error, worst_snr = 0.0, np.inf
    for fs, frame_ms, overlap, window, length in cases:
        x = RNG.uniform(-1, 1, length)
        params = default_params(fs, frame_ms, overlap, window)
        y = istft(stft(x, **params), **params, length=length)
        assert len(y) == length
        result = check_reconstruction(x, y)
        assert result["max_error"] < 1e-10, (fs, frame_ms, overlap, window, length, result)
        worst_error = max(worst_error, result["max_error"])
        worst_snr = min(worst_snr, result["snr_db"])
    report("round trip over 9 settings, worst max error", worst_error)
    report("round trip over 9 settings, worst SNR (dB)", worst_snr)


def test_magnitude_phase_recombine():
    fs = 16000
    params = default_params(fs)
    x = RNG.uniform(-1, 1, fs)
    S = stft(x, **params)
    S2 = combine_magnitude_phase(magnitude(S), phase(S))
    y = istft(S2, **params, length=len(x))
    error = check_reconstruction(x, y)["max_error"]
    assert error < 1e-10
    report("magnitude+phase -> istft round trip, max error", error)


def test_modified_magnitude_changes_output():
    # Setting the magnitude to half must give half the signal (linearity).
    fs = 16000
    x = RNG.uniform(-1, 1, fs)
    y = process_signal(x, fs, lambda mag: 0.5 * mag)
    assert np.max(np.abs(y - 0.5 * x)) < 1e-10


def test_istft_rejects_wrong_n_fft():
    S = stft(RNG.standard_normal(1000), 400, 200, 512)
    try:
        istft(S, 400, 200, n_fft=1024)
    except ValueError:
        return
    raise AssertionError("istft should reject n_fft that does not match S")


# ------------------------------------------------------------ audio io ----

def test_load_all_pcm_bit_depths_vs_soundfile():
    import soundfile as sf
    fs = 16000
    x = 0.8 * np.sin(2 * np.pi * 440 * np.arange(1600) / fs)
    worst = {}
    with tempfile.TemporaryDirectory() as folder:
        for subtype, step in [("PCM_U8", 1 / 128), ("PCM_16", 1 / 32768),
                              ("PCM_24", 1 / 2 ** 23), ("PCM_32", 1 / 2 ** 31)]:
            path = os.path.join(folder, subtype + ".wav")
            sf.write(path, x, fs, subtype=subtype)
            ours, ours_fs = load_audio(path)
            reference, _ = sf.read(path, dtype="float64")
            assert ours_fs == fs
            error = np.max(np.abs(ours - reference))
            assert error <= step + 1e-12, (subtype, error)
            worst[subtype] = error
    report("load_audio vs soundfile, 8/16/24/32-bit max error",
           ", ".join("%s=%.1e" % kv for kv in worst.items()))


def test_stereo_becomes_mono_average():
    fs = 16000
    left = 0.5 * np.ones(100)
    right = -0.25 * np.ones(100)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "stereo.wav")
        save_audio(path, np.column_stack([left, right]), fs)
        signal, _ = load_audio(path)
    assert signal.ndim == 1 and len(signal) == 100
    assert np.max(np.abs(signal - 0.125)) < 1e-4
    assert np.allclose(to_mono(np.column_stack([left, right])), 0.125)


def test_save_load_round_trip_and_clipping():
    fs = 8000
    x = RNG.uniform(-1, 1, 1000)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "a.wav")
        save_audio(path, x, fs)
        y, fs2 = load_audio(path)
        assert fs2 == fs and len(y) == len(x)
        error = np.max(np.abs(x - y))
        assert error < 2 / 32767            # 16-bit quantization step
        report("save -> load 16-bit, max error (quantization)", error)

        save_audio(path, np.array([1.5, -2.0, 0.0]), fs)
        z, _ = load_audio(path)
        assert z[0] <= 1.0 and z[1] >= -1.0


def test_float_wav_gives_clear_error():
    import soundfile as sf
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "float.wav")
        sf.write(path, np.zeros(100), 16000, subtype="FLOAT")
        try:
            load_audio(path)
        except ValueError as error:
            assert "16-bit PCM" in str(error)
            return
    raise AssertionError("float WAV should raise a clear ValueError")


def test_sample_files_through_pipeline():
    samples = os.path.join(PROJECT, "samples")
    if not os.path.isdir(samples) or not os.listdir(samples):
        from make_samples import make_samples
        make_samples()
    with tempfile.TemporaryDirectory() as folder:
        for name in sorted(os.listdir(samples)):
            if not name.endswith(".wav"):
                continue
            original, output, fs = enhance_file(os.path.join(samples, name),
                                                os.path.join(folder, name))
            result = check_reconstruction(original, output)
            assert result["max_error"] < 1e-10, (name, result)
            report("sample %s (%d Hz, %d samples), round trip SNR (dB)"
                   % (name, fs, len(original)), round(result["snr_db"], 1))


def test_speed_10_seconds():
    fs = 16000
    x = RNG.uniform(-1, 1, 10 * fs)
    params = default_params(fs)
    start = time.time()
    y = istft(stft(x, **params), **params, length=len(x))
    elapsed = time.time() - start
    assert check_reconstruction(x, y)["max_error"] < 1e-10
    report("time for STFT + iSTFT of 10 s at 16 kHz (s)", round(elapsed, 3))


# ------------------------------------------------------------- runner ----

if __name__ == "__main__":
    tests = [(name, fn) for name, fn in globals().items()
             if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS  %s" % name)
        except Exception as error:          # noqa: BLE001
            failed += 1
            print("FAIL  %s: %r" % (name, error))
    print("\n%d passed, %d failed\n" % (len(tests) - failed, failed))
    print("Measured numbers:")
    for name, value in RESULTS:
        if isinstance(value, float):
            value = "%.3g" % value
        print("  %-62s %s" % (name, value))
    sys.exit(1 if failed else 0)
