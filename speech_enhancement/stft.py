"""
stft.py - Short-Time Fourier Transform and its inverse (Module 1, Member 1).

Written by our team, on top of our own fft.py and windows.py.
No numpy.fft, scipy.signal.stft or librosa is used here.

This is the shared interface for the rest of the team:

    params = default_params(fs)                      # frame_len, hop, n_fft, window
    S = stft(signal, **params)                       # complex, shape (n_fft//2 + 1, num_frames)
    mag, ph = magnitude(S), phase(S)
    ... Member 2 / Member 3 change `mag` ...
    S_new = combine_magnitude_phase(new_mag, ph)
    y = istft(S_new, **params, length=len(signal))   # back to a 1-D signal

Layout convention: ROWS are frequency bins, COLUMNS are time frames.
"""

import numpy as np

from fft import fft, ifft, next_power_of_two
from windows import get_window


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

def default_params(fs, frame_ms=25.0, overlap=0.5, window="hann"):
    """
    Pick STFT parameters from the sampling rate.

    frame_ms : frame length in milliseconds (speech is roughly stationary
               over 20-30 ms, so 25 ms is the usual choice).
    overlap  : fraction of overlap between frames (0.5 = 50%).

    Returns a dict that can be passed straight into stft() and istft():
        frame_len : samples per frame (e.g. 400 at 16 kHz)
        hop       : samples between frame starts (e.g. 200)
        n_fft     : FFT size, next power of 2 >= frame_len (e.g. 512).
                    Each frame is zero-padded from frame_len to n_fft,
                    because our radix-2 FFT needs a power-of-2 length.
        window    : window name
    """
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1), got %s" % overlap)
    frame_len = int(round(fs * frame_ms / 1000.0))
    hop = max(1, int(round(frame_len * (1 - overlap))))
    return {
        "frame_len": frame_len,
        "hop": hop,
        "n_fft": next_power_of_two(frame_len),
        "window": window,
    }


def _check_params(frame_len, hop, n_fft):
    if frame_len < 1:
        raise ValueError("frame_len must be >= 1")
    if not 1 <= hop <= frame_len:
        raise ValueError("hop must be between 1 and frame_len (got hop=%d, frame_len=%d)"
                         % (hop, frame_len))
    if n_fft < frame_len:
        raise ValueError("n_fft (%d) must be >= frame_len (%d)" % (n_fft, frame_len))
    if n_fft & (n_fft - 1):
        raise ValueError("n_fft must be a power of 2, got %d" % n_fft)


def _num_frames(padded_length, frame_len, hop):
    """How many frames are needed so that every sample is inside some frame."""
    if padded_length <= frame_len:
        return 1
    return 1 + int(np.ceil((padded_length - frame_len) / hop))


# ---------------------------------------------------------------------------
# STFT
# ---------------------------------------------------------------------------

def stft(signal, frame_len, hop, n_fft=None, window="hann"):
    """
    Short-Time Fourier Transform.

    Parameters
    ----------
    signal    : 1-D array (mono audio)
    frame_len : samples per frame
    hop       : samples between the start of consecutive frames
    n_fft     : FFT size (power of 2, >= frame_len). Default: next power of 2.
    window    : "hann", "hamming", "rectangular", or an array of length frame_len

    Returns
    -------
    S : complex array, shape (n_fft // 2 + 1, num_frames)
        S[k, m] = sum_n x[m*hop + n] * w[n] * e^(-j*2*pi*k*n/n_fft)
        Only bins 0 .. n_fft/2 are kept: for a real signal the other half is
        the complex conjugate mirror and carries no new information.
        Bin k is at frequency k * fs / n_fft Hz.

    Steps: pad the edges -> cut overlapping frames -> multiply by the window
           -> zero-pad each frame to n_fft -> FFT -> keep the first half.
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("stft expects a 1-D mono signal; use audio_io.to_mono first")
    if n_fft is None:
        n_fft = next_power_of_two(frame_len)
    _check_params(frame_len, hop, n_fft)

    w = get_window(window, frame_len)

    # 1) Edge padding: frame_len//2 zeros at each end, so the first and last
    #    samples sit in the middle of a frame and are not lost under the
    #    window's near-zero edges.
    pad = frame_len // 2
    padded = np.concatenate([np.zeros(pad), signal, np.zeros(pad)])

    # 2) Extra zeros at the end so the last frame is complete.
    num_frames = _num_frames(len(padded), frame_len, hop)
    total_length = (num_frames - 1) * hop + frame_len
    padded = np.concatenate([padded, np.zeros(total_length - len(padded))])

    # 3) Cut into frames, apply the window, zero-pad each frame to n_fft.
    frames = np.zeros((num_frames, n_fft))
    for m in range(num_frames):
        start = m * hop
        frames[m, :frame_len] = padded[start:start + frame_len] * w

    # 4) FFT of every frame at once (our fft works along the last axis).
    spectrum = fft(frames)                    # shape (num_frames, n_fft)

    # 5) Keep bins 0..n_fft/2 and put frequency on the rows.
    return spectrum[:, : n_fft // 2 + 1].T


# ---------------------------------------------------------------------------
# Inverse STFT
# ---------------------------------------------------------------------------

def istft(S, frame_len, hop, n_fft=None, window="hann", length=None):
    """
    Inverse STFT by weighted overlap-add.

    Parameters
    ----------
    S         : complex array, shape (n_fft // 2 + 1, num_frames), from stft()
                (possibly with a modified magnitude)
    frame_len, hop, window : the SAME values used in stft()
    n_fft     : FFT size; default is inferred from S: n_fft = 2 * (num_bins - 1)
    length    : number of output samples. Pass len(original_signal) to get
                exactly the original length back.

    Returns
    -------
    y : 1-D float array

    Steps: rebuild the full spectrum from the half -> inverse FFT of every frame
           -> keep the first frame_len samples -> multiply by the window again
           -> overlap-add -> divide by the sum of squared windows -> remove padding.

    Why divide by sum(w^2)? Each output sample was multiplied by w once in
    stft() and once here, and it appears in several overlapping frames. Dividing
    by the total sum of w^2 at that sample undoes all of that, so with no
    processing the output equals the input (up to rounding errors ~1e-15).
    """
    S = np.asarray(S, dtype=complex)
    if S.ndim != 2:
        raise ValueError("istft expects a 2-D array (bins x frames)")
    num_bins, num_frames = S.shape
    inferred_n_fft = 2 * (num_bins - 1)
    if n_fft is None:
        n_fft = inferred_n_fft
    if n_fft != inferred_n_fft:
        raise ValueError("S has %d bins, which means n_fft=%d, but n_fft=%d was given"
                         % (num_bins, inferred_n_fft, n_fft))
    _check_params(frame_len, hop, n_fft)

    w = get_window(window, frame_len)

    # 1) Rebuild the full spectrum using conjugate symmetry:
    #    X[n_fft - k] = conj(X[k])  for k = 1 .. n_fft/2 - 1
    half = S.T                                            # (num_frames, num_bins)
    mirror = np.conj(half[:, num_bins - 2:0:-1])          # bins n_fft/2-1 down to 1
    full = np.concatenate([half, mirror], axis=1)         # (num_frames, n_fft)

    # 2) Inverse FFT of every frame. The result is real (imag part ~1e-16),
    #    and the samples after frame_len are just the zero-padding.
    frames = ifft(full).real[:, :frame_len]

    # 3) Overlap-add with the synthesis window, and accumulate sum of w^2.
    total_length = (num_frames - 1) * hop + frame_len
    output = np.zeros(total_length)
    window_sum = np.zeros(total_length)
    for m in range(num_frames):
        start = m * hop
        output[start:start + frame_len] += frames[m] * w
        window_sum[start:start + frame_len] += w ** 2

    # 4) Normalize. Where the window sum is ~0 (only possible at the very
    #    edges of the padding) we leave the sample as is to avoid dividing by 0.
    nonzero = window_sum > 1e-10
    output[nonzero] /= window_sum[nonzero]

    # 5) Remove the frame_len//2 samples of padding added at the start.
    pad = frame_len // 2
    output = output[pad:]

    if length is not None:
        if len(output) >= length:
            output = output[:length]
        else:
            output = np.concatenate([output, np.zeros(length - len(output))])
    return output


# ---------------------------------------------------------------------------
# Helpers for teammates (Spectral Subtraction, Wiener, plots)
# ---------------------------------------------------------------------------

def magnitude(S):
    """|S|: how strong each frequency is in each frame. Same shape as S."""
    return np.abs(S)


def phase(S):
    """angle(S) in radians: the timing of each frequency. Same shape as S."""
    return np.angle(S)


def power_spectrum(S):
    """|S|^2: the power in each bin (used by Wiener filtering / PSD estimates)."""
    return np.abs(S) ** 2


def combine_magnitude_phase(mag, ph):
    """Build a complex STFT from a (modified) magnitude and the original phase."""
    return np.asarray(mag) * np.exp(1j * np.asarray(ph))


def frequency_axis(n_fft, fs):
    """Frequency in Hz of each STFT row: k * fs / n_fft, for k = 0 .. n_fft/2."""
    return np.arange(n_fft // 2 + 1) * fs / n_fft


def time_axis(num_frames, hop, fs):
    """Time in seconds of the CENTRE of each STFT column (because of edge padding)."""
    return np.arange(num_frames) * hop / fs


def check_reconstruction(original, reconstructed):
    """
    Compare a signal with its STFT -> iSTFT round trip.

    Returns a dict:
        max_error : largest absolute sample difference (want ~1e-12 or smaller)
        snr_db    : 10*log10( sum(x^2) / sum((x - y)^2) ), reconstruction SNR
                    (want > 200 dB with no processing). This checks OUR module
                    only; it is not the noise-removal SNR the demo reports.
    """
    x = np.asarray(original, dtype=np.float64)
    y = np.asarray(reconstructed, dtype=np.float64)
    if len(x) != len(y):
        raise ValueError("lengths differ: %d vs %d" % (len(x), len(y)))
    error = x - y
    max_error = float(np.max(np.abs(error))) if len(x) else 0.0
    signal_energy = np.sum(x ** 2)
    error_energy = np.sum(error ** 2)
    if error_energy == 0:
        snr_db = float("inf")
    elif signal_energy == 0:
        snr_db = float("-inf")
    else:
        snr_db = float(10 * np.log10(signal_energy / error_energy))
    return {"max_error": max_error, "snr_db": snr_db}
