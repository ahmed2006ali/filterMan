"""
pipeline.py - The shared processing pipeline (Module 1, Member 1).

Written by our team. This glues audio_io and stft together so teammates
only have to write ONE function that changes the magnitude spectrum.

    def my_algorithm(mag):          # mag: shape (bins, frames), non-negative
        ...                         # e.g. spectral subtraction or Wiener gain
        return new_mag              # same shape, non-negative

    enhance_file("noisy.wav", "enhanced.wav", my_algorithm)

With modify_magnitude=None nothing is changed, which is how we test that
the pipeline itself does not damage the audio.
"""

import numpy as np

from audio_io import load_audio, save_audio
from stft import (stft, istft, default_params, magnitude, phase,
                  combine_magnitude_phase)


def process_signal(signal, fs, modify_magnitude=None, params=None):
    """
    signal -> STFT -> modify magnitude -> keep noisy phase -> iSTFT -> signal

    Parameters
    ----------
    signal           : 1-D float array
    fs               : sampling rate (Hz)
    modify_magnitude : function(mag) -> new_mag, or None for no change
    params           : dict from stft.default_params(); default 25 ms, 50%, Hann

    Returns
    -------
    output : 1-D float array, same length as `signal`
    """
    if params is None:
        params = default_params(fs)

    S = stft(signal, **params)
    mag = magnitude(S)
    ph = phase(S)

    if modify_magnitude is not None:
        new_mag = np.asarray(modify_magnitude(mag), dtype=np.float64)
        if new_mag.shape != mag.shape:
            raise ValueError("modify_magnitude returned shape %s, expected %s"
                             % (new_mag.shape, mag.shape))
        # A magnitude cannot be negative (spectral subtraction can produce
        # negative values if they are not floored). Clamp at 0 just in case.
        mag = np.maximum(new_mag, 0.0)

    S_new = combine_magnitude_phase(mag, ph)
    return istft(S_new, **params, length=len(signal))


def enhance_file(input_path, output_path, modify_magnitude=None, params=None):
    """
    Load a WAV, run process_signal(), save the result as a 16-bit WAV.
    Returns (input_signal, output_signal, fs) so callers can plot or compute SNR.
    """
    signal, fs = load_audio(input_path)
    output = process_signal(signal, fs, modify_magnitude, params)
    save_audio(output_path, output, fs)
    return signal, output, fs
