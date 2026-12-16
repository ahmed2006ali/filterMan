"""
fft.py - Fast Fourier Transform written from scratch (Module 1, Member 1).

Written by our team. numpy is used only for arrays and basic math
(np.exp, np.arange, np.concatenate). numpy.fft is NOT used here; it is used
only in tests/ to verify these results, as the Milestone 1 rule allows.

Main functions:
    next_power_of_two(n)
    dft(x)     slow O(N^2) reference, for teaching and testing only
    fft(x)     radix-2 recursive FFT, O(N log N)
    ifft(X)    inverse FFT, built on fft()

fft() and ifft() work on the LAST axis, so a 2-D array of shape
(num_frames, N) is transformed frame by frame in one call. The STFT uses
this to transform all frames together, which is much faster in Python.
"""

import numpy as np


def next_power_of_two(n):
    """Smallest power of 2 that is >= n. Example: 400 -> 512, 512 -> 512."""
    p = 1
    while p < n:
        p *= 2
    return p


def dft(x):
    """
    Direct DFT from the definition:  X[k] = sum_n x[n] * e^(-j*2*pi*k*n/N)

    Slow (N^2 operations). Kept only so we can show that fft() gives the
    same answer as the textbook formula. Not used by the STFT.
    """
    x = np.asarray(x, dtype=complex)
    N = len(x)
    n = np.arange(N)
    k = n.reshape(-1, 1)                    # column of k values
    W = np.exp(-2j * np.pi * k * n / N)     # N x N matrix of e^(-j2*pi*kn/N)
    return W @ x


def fft(x):
    """
    Radix-2 decimation-in-time FFT.

    x : array whose last axis has length N, a power of 2.
    returns: complex array of the same shape, the DFT along the last axis.

    Idea: split x into even-indexed and odd-indexed samples.
        E = FFT(even samples), O = FFT(odd samples)   (each of size N/2)
        X[k]       = E[k] + W^k * O[k]
        X[k + N/2] = E[k] - W^k * O[k]      for k = 0 .. N/2 - 1
    where W^k = e^(-j*2*pi*k/N) is the "twiddle factor".
    Repeating the split until size 1 gives N*log2(N) work instead of N^2.
    """
    x = np.asarray(x, dtype=complex)
    N = x.shape[-1]

    if N == 0 or (N & (N - 1)) != 0:
        raise ValueError("fft length must be a power of 2, got %d" % N)

    if N == 1:
        return x.copy()                     # DFT of one sample is the sample itself

    even = fft(x[..., 0::2])                # FFT of x[0], x[2], x[4], ...
    odd = fft(x[..., 1::2])                 # FFT of x[1], x[3], x[5], ...

    k = np.arange(N // 2)
    twiddle = np.exp(-2j * np.pi * k / N) * odd

    return np.concatenate([even + twiddle, even - twiddle], axis=-1)


def ifft(X):
    """
    Inverse FFT using the conjugate trick:
        ifft(X) = conj( fft( conj(X) ) ) / N
    So we reuse fft() instead of writing a second algorithm.
    Works on the last axis, like fft().
    """
    X = np.asarray(X, dtype=complex)
    N = X.shape[-1]
    return np.conj(fft(np.conj(X))) / N
