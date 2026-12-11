"""
main.py - Command-line demo for Module 1.

Usage:
    python main.py input.wav [output.wav]

Loads the WAV, runs STFT -> iSTFT with NO processing, saves the result
and prints how close it is to the original. This is the "does the pipeline
damage the audio?" check, and a simple entry point for PyInstaller.
"""

import sys
import time

from audio_io import load_audio
from pipeline import enhance_file
from stft import default_params, stft, check_reconstruction


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1

    input_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "reconstructed.wav"

    signal, fs = load_audio(input_path)
    params = default_params(fs)
    S = stft(signal, **params)

    print("Input file      : %s" % input_path)
    print("Sampling rate   : %d Hz" % fs)
    print("Duration        : %.2f s (%d samples)" % (len(signal) / fs, len(signal)))
    print("STFT parameters : frame_len=%d (%.1f ms), hop=%d, n_fft=%d, window=%s"
          % (params["frame_len"], 1000.0 * params["frame_len"] / fs,
             params["hop"], params["n_fft"], params["window"]))
    print("STFT shape      : %d bins x %d frames" % S.shape)

    start = time.time()
    original, output, fs = enhance_file(input_path, output_path)
    elapsed = time.time() - start

    result = check_reconstruction(original, output)
    print("Round trip time : %.2f s" % elapsed)
    print("Max error       : %.2e" % result["max_error"])
    print("Reconstruction SNR (before 16-bit save): %.1f dB" % result["snr_db"])
    print("Saved           : %s" % output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
