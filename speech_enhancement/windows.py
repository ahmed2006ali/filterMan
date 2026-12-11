"""
windows.py - Analysis windows written from scratch (Module 1, Member 1).

Written by our team. We do not use scipy.signal.get_window or np.hanning
in the solution; scipy is used only in tests/ to verify these values.

    hann(N)         w[n] = 0.5  - 0.5  * cos(2*pi*n / N)
    hamming(N)      w[n] = 0.54 - 0.46 * cos(2*pi*n / N)
    get_window(name, N)

These are the PERIODIC versions (divide by N, not N - 1). With a periodic
Hann window, frames shifted by N/2 add up to a constant, which is the
COLA condition that lets the inverse STFT rebuild the signal exactly.
"""

import numpy as np


def hann(N, periodic=True):
    """Hann window of length N. periodic=True is the right choice for STFT."""
    if N == 1:
        return np.ones(1)
    n = np.arange(N)
    denominator = N if periodic else N - 1
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / denominator)


def hamming(N, periodic=True):
    """Hamming window of length N. Never reaches 0 at the edges (min 0.08)."""
    if N == 1:
        return np.ones(1)
    n = np.arange(N)
    denominator = N if periodic else N - 1
    return 0.54 - 0.46 * np.cos(2 * np.pi * n / denominator)


def rectangular(N):
    """No window at all (all ones). Only useful to demonstrate spectral leakage."""
    return np.ones(N)


def get_window(name, N):
    """
    Return a window by name: "hann", "hamming" or "rectangular".
    If `name` is already an array of length N, it is returned as is,
    so callers can pass their own window.
    """
    if not isinstance(name, str):
        window = np.asarray(name, dtype=np.float64)
        if len(window) != N:
            raise ValueError("window has length %d, expected %d" % (len(window), N))
        return window

    name = name.lower()
    if name in ("hann", "hanning"):
        return hann(N)
    if name == "hamming":
        return hamming(N)
    if name in ("rectangular", "rect", "boxcar", "none"):
        return rectangular(N)
    raise ValueError("Unknown window '%s'. Use 'hann', 'hamming' or 'rectangular'." % name)
