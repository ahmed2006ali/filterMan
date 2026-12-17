"""
demo.py - Milestone 1 demo: spectral subtraction on stationary (fan) noise,
with SNR before and after. This is the entry point of the Windows .exe.

Double-click the .exe (or run with no arguments) to process the bundled
sample samples/speech_like_fan_noisy_16k.wav. To process your own file:

    python demo.py noisy.wav                       # rough SNR estimate (no clean reference)
    python demo.py noisy.wav --clean clean.wav     # true SNR against a clean reference
    SpeechEnhancementDemo.exe noisy.wav            # same, with the .exe (or drag a WAV onto it)

Options:
    --clean PATH        clean reference WAV (same length and rate) for the true SNR
    --out PATH          where to save the enhanced WAV (default: <input>_enhanced.wav)
    --noise-frames N    number of first STFT frames used to estimate the noise (default 10)
    --alpha A           over-subtraction factor (default 1.5)
    --floor B           spectral floor, 0..1 (default 0.02)
    --adaptive          track the noise in every frame (for noise that changes
                        over time, or recordings with no noise-only start)
    --no-pause          do not wait for Enter at the end

By default the recording should start with a short part that has only noise
(about 0.15 s or more), because the noise is estimated from the first frames.
With --adaptive the noise is tracked through the whole recording instead
(minimum tracking + simple VAD, see noise_tracking.py).
"""

import argparse
import os
import sys
import time

import numpy as np

from audio_io import load_audio, save_audio
from pipeline import process_signal
from spectral_subtraction import make_spectral_subtractor
from stft import default_params

DEMO_NOISY = "speech_like_fan_noisy_16k.wav"
DEMO_CLEAN = "speech_like_clean_16k.wav"


def _frozen():
    return getattr(sys, "frozen", False)


def _sample_dirs():
    """Folders that may hold samples/: next to the .exe, inside the bundle, next to this file."""
    dirs = []
    if _frozen():
        dirs.append(os.path.join(os.path.dirname(sys.executable), "samples"))
        dirs.append(os.path.join(getattr(sys, "_MEIPASS", ""), "samples"))
    dirs.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples"))
    return dirs


def _find_sample(name):
    for d in _sample_dirs():
        path = os.path.join(d, name)
        if os.path.isfile(path):
            return path
    return None


def snr_db(clean, test):
    """True SNR in dB: clean power / power of (test - clean)."""
    n = min(len(clean), len(test))
    clean, test = clean[:n], test[:n]
    err = test - clean
    return 10.0 * np.log10((np.sum(clean ** 2) + 1e-12) / (np.sum(err ** 2) + 1e-12))


def estimated_snr_db(signal, fs, frame_ms=25.0, quiet_fraction=0.1):
    """
    Rough SNR without a clean reference. The signal is cut into 25 ms frames;
    the quietest 10% of frames are taken as noise only, so their mean power is
    the noise power. Speech power = mean power of the whole signal - noise power.
    """
    frame_len = max(1, int(round(fs * frame_ms / 1000.0)))
    n_frames = len(signal) // frame_len
    if n_frames < 2:
        return float("nan")
    frames = signal[:n_frames * frame_len].reshape(n_frames, frame_len)
    powers = np.sort(np.mean(frames ** 2, axis=1))
    k = max(1, int(n_frames * quiet_fraction))
    noise_power = np.mean(powers[:k])
    speech_power = max(np.mean(powers) - noise_power, 1e-12)
    return 10.0 * np.log10(speech_power / (noise_power + 1e-12))


def parse_args(argv):
    p = argparse.ArgumentParser(description="Spectral subtraction demo with SNR before/after.")
    p.add_argument("input", nargs="?", help="noisy WAV file (default: bundled sample)")
    p.add_argument("--clean", help="clean reference WAV for the true SNR")
    p.add_argument("--out", help="output WAV path")
    p.add_argument("--noise-frames", type=int, default=10)
    p.add_argument("--alpha", type=float, default=1.5)
    p.add_argument("--floor", type=float, default=0.02)
    p.add_argument("--adaptive", action="store_true",
                   help="track changing noise in every frame instead of using the first frames")
    p.add_argument("--no-pause", action="store_true")
    return p.parse_args(argv)


def run(args):
    using_sample = args.input is None
    if using_sample:
        noisy_path = _find_sample(DEMO_NOISY)
        if noisy_path is None:
            print("Bundled sample %s not found. Pass a WAV file as argument." % DEMO_NOISY)
            return 1
        clean_path = args.clean or _find_sample(DEMO_CLEAN)
    else:
        noisy_path = args.input
        clean_path = args.clean

    if args.out:
        out_path = args.out
    else:
        base = os.path.splitext(os.path.basename(noisy_path))[0] + "_enhanced.wav"
        if using_sample:
            out_dir = os.path.dirname(sys.executable) if _frozen() else os.getcwd()
        else:
            out_dir = os.path.dirname(os.path.abspath(noisy_path))
        out_path = os.path.join(out_dir, base)

    noisy, fs = load_audio(noisy_path)
    params = default_params(fs)

    print("=" * 62)
    print(" Speech Enhancement - Spectral Subtraction demo (Milestone 1)")
    print("=" * 62)
    print("Input            : %s" % noisy_path)
    print("Sampling rate    : %d Hz, duration %.2f s" % (fs, len(noisy) / fs))
    print("STFT             : %d-sample frames (%.1f ms), hop %d, n_fft %d, %s window"
          % (params["frame_len"], 1000.0 * params["frame_len"] / fs, params["hop"],
             params["n_fft"], params["window"]))
    if args.adaptive:
        print("Noise estimate   : adaptive, tracked in every frame (minimum tracking + VAD)")
    else:
        print("Noise estimate   : mean magnitude of the first %d frames (%.0f ms)"
              % (args.noise_frames, 1000.0 * ((args.noise_frames - 1) * params["hop"]
                                             + params["frame_len"]) / fs))
    print("Subtraction      : alpha = %.2f, floor = %.2f" % (args.alpha, args.floor))

    subtract = make_spectral_subtractor(noise_frames=args.noise_frames,
                                        oversubtraction_factor=args.alpha,
                                        spectral_floor=args.floor,
                                        noise_mode="adaptive" if args.adaptive else "fixed")
    start = time.time()
    enhanced = process_signal(noisy, fs, modify_magnitude=subtract, params=params)
    elapsed = time.time() - start
    save_audio(out_path, enhanced, fs)
    print("Processing time  : %.2f s" % elapsed)
    print("-" * 62)

    if clean_path:
        clean, fs_clean = load_audio(clean_path)
        if fs_clean != fs:
            print("Clean reference has a different sampling rate; skipping true SNR.")
            clean_path = None
        else:
            before, after = snr_db(clean, noisy), snr_db(clean, enhanced)
            print("SNR (vs clean reference: %s)" % os.path.basename(clean_path))
    if not clean_path:
        before = estimated_snr_db(noisy, fs)
        after = estimated_snr_db(enhanced, fs)
        print("SNR (rough estimate, no clean reference; pass --clean for the exact value)")

    print("  before         : %6.2f dB" % before)
    print("  after          : %6.2f dB" % after)
    print("  improvement    : %+6.2f dB" % (after - before))
    print("-" * 62)
    print("Enhanced WAV saved: %s" % out_path)
    return 0


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        code = run(args)
    except Exception as exc:          # show the error instead of closing the window
        print("Error: %s" % exc)
        code = 1
    if _frozen() and not args.no_pause:
        try:
            input("\nPress Enter to exit...")
        except EOFError:
            pass
    return code


if __name__ == "__main__":
    sys.exit(main())
