"""
audio_io.py - Loading and saving WAV files (Module 1, Member 1).

Written by our team. Uses only Python's built-in `wave` module and numpy,
so there are no extra dependencies to package into the Windows .exe.

Main functions:
    load_audio(path)                 -> (signal, fs)   mono, float64, range [-1, 1]
    save_audio(path, signal, fs)     -> writes a 16-bit PCM WAV
    to_mono(data)                    -> averages the channels of a (samples, channels) array
    normalize_peak(signal, peak)     -> optional loudness normalization
"""

import wave
import numpy as np


def _bytes_to_samples(raw_bytes, sample_width):
    """
    Convert the raw bytes of a PCM WAV file into floats in [-1, 1].

    sample_width is the number of bytes per sample:
        1 byte  = 8-bit  (unsigned, 0..255, silence at 128)
        2 bytes = 16-bit (signed)
        3 bytes = 24-bit (signed, numpy has no int24 type, so we build it by hand)
        4 bytes = 32-bit (signed)
    """
    if sample_width == 1:
        samples = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float64)
        return (samples - 128.0) / 128.0

    if sample_width == 2:
        samples = np.frombuffer(raw_bytes, dtype="<i2").astype(np.float64)
        return samples / 32768.0

    if sample_width == 3:
        # Each sample is 3 little-endian bytes. Combine them into one integer.
        b = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        samples = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        # Sign extension: values >= 2^23 are negative numbers in two's complement.
        samples = np.where(samples >= 2**23, samples - 2**24, samples)
        return samples.astype(np.float64) / 8388608.0  # 2^23

    if sample_width == 4:
        samples = np.frombuffer(raw_bytes, dtype="<i4").astype(np.float64)
        return samples / 2147483648.0  # 2^31

    raise ValueError("Unsupported sample width: %d bytes" % sample_width)


def to_mono(data):
    """
    Convert multi-channel audio to mono by averaging the channels.

    data: array of shape (num_samples,) or (num_samples, num_channels)
    returns: 1-D array of shape (num_samples,)

    Averaging (not summing) keeps the result inside [-1, 1].
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim == 1:
        return data
    return data.mean(axis=1)


def load_audio(path, normalize=False):
    """
    Load a PCM WAV file and prepare it for the STFT.

    Parameters
    ----------
    path : str
        Path to a .wav file (8, 16, 24 or 32-bit integer PCM, mono or stereo).
    normalize : bool
        If True, scale so the loudest sample is 0.99. Default False, because
        scaling changes absolute levels (SNR in dB is not affected, but keeping
        the original level is safer for comparisons between files).

    Returns
    -------
    signal : np.ndarray, shape (num_samples,), float64, values in [-1, 1]
    fs : int, sampling rate in Hz
    """
    try:
        with wave.open(str(path), "rb") as wav_file:
            num_channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            fs = wav_file.getframerate()
            num_frames = wav_file.getnframes()
            raw_bytes = wav_file.readframes(num_frames)
    except wave.Error as error:
        # Python's wave module only reads integer PCM. 32-bit float WAVs
        # (common from Audacity) fail here with "unknown format: 3".
        raise ValueError(
            "Cannot read '%s': %s. Only integer PCM WAV is supported. "
            "Re-export the file as 16-bit PCM WAV (e.g. in Audacity: "
            "File > Export > WAV, Signed 16-bit PCM)." % (path, error)
        )

    samples = _bytes_to_samples(raw_bytes, sample_width)

    # WAV stores channels interleaved: L R L R ... -> reshape to (samples, channels)
    samples = samples[: (len(samples) // num_channels) * num_channels]
    samples = samples.reshape(-1, num_channels)

    signal = to_mono(samples)

    if normalize:
        signal = normalize_peak(signal)

    return signal, fs


def normalize_peak(signal, peak=0.99):
    """
    Scale the signal so that max(|signal|) == peak.
    A silent signal (all zeros) is returned unchanged to avoid dividing by 0.
    """
    signal = np.asarray(signal, dtype=np.float64)
    largest = np.max(np.abs(signal)) if len(signal) > 0 else 0.0
    if largest == 0:
        return signal.copy()
    return signal * (peak / largest)


def save_audio(path, signal, fs):
    """
    Save a signal as a 16-bit PCM WAV file.

    Parameters
    ----------
    path : str
    signal : array, shape (num_samples,) for mono or (num_samples, channels)
             float values expected in [-1, 1]. Values outside are clipped.
    fs : int, sampling rate in Hz
    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal.reshape(-1, 1)
    num_channels = signal.shape[1]

    # Processing (e.g. spectral subtraction) can push samples slightly past 1.0.
    # Clip instead of letting the integer conversion wrap around (very loud clicks).
    num_clipped = int(np.sum(np.abs(signal) > 1.0))
    if num_clipped > 0:
        print("save_audio warning: %d samples were outside [-1, 1] and were clipped."
              % num_clipped)
    signal = np.clip(signal, -1.0, 1.0)

    # float [-1, 1] -> int16 [-32767, 32767]
    int_samples = np.round(signal * 32767.0).astype("<i2")

    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(num_channels)
        wav_file.setsampwidth(2)          # 2 bytes = 16 bits
        wav_file.setframerate(int(fs))
        wav_file.writeframes(int_samples.tobytes())  # row-major = interleaved
