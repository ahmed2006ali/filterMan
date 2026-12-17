# Speech Enhancement – Module 1: Audio I/O, FFT, STFT and inverse STFT

Member 1's part of the DSP Milestone 1 project. It loads WAV files, turns
audio into a time–frequency matrix (STFT), and turns that matrix back into
audio (inverse STFT). The Spectral Subtraction and Wiener modules plug into it.

## How to run (one command each)

```
pip install numpy                  # the only dependency of the module
python demo.py                     # Milestone 1 demo: spectral subtraction + SNR before/after
python make_samples.py             # creates test WAVs in samples/
python main.py samples/tones_noisy_16k.wav out.wav
pip install scipy soundfile        # only for the tests
python tests/test_module1.py       # 23 tests, prints the measured errors
```

## Run the application

Install the application dependencies and start Streamlit from this directory:

```
pip install -r requirements.txt
streamlit run app.py
```

The app accepts one integer-PCM WAV recording, lets the user select either
implemented algorithm and its basic parameters, then plays and plots the
original and enhanced audio and offers the enhanced WAV for download. Both
current algorithms estimate noise from the opening frames, so the estimate
works best when the recording begins with a short pause or mostly background
noise. Changing noise is not tracked automatically yet.

`main.py` runs STFT → inverse STFT with no processing and prints the
reconstruction error (about 1e-15, SNR about 309 dB).

## Files

| File | What it does | Written by |
|---|---|---|
| `audio_io.py` | Load WAV (8/16/24/32-bit PCM, mono/stereo → mono, float in [-1, 1]), save 16-bit WAV | **Team (from scratch, uses Python's built-in `wave`)** |
| `fft.py` | Radix-2 FFT, inverse FFT, slow DFT reference | **Team (from scratch)** |
| `windows.py` | Hann, Hamming, rectangular windows | **Team (from scratch)** |
| `stft.py` | STFT, inverse STFT (weighted overlap-add), magnitude/phase helpers | **Team (from scratch)** |
| `pipeline.py` | load → STFT → your function on the magnitude → iSTFT → save | **Team** |
| `main.py` | STFT → iSTFT round-trip check (no processing) | **Team** |
| `demo.py` | Milestone 1 demo and Windows exe entry point: spectral subtraction + SNR before/after | **Team** |
| `make_samples.py` | Synthetic test WAVs (tones, noise, stereo, odd length, very short) | **Team** |
| `tests/test_module1.py` | Compares our code with `numpy.fft`, `scipy.signal.stft`, `soundfile` | **Team**; libraries used **only to verify**, as the PDF allows |

Library use inside the solution: **numpy arrays and basic math only**
(`np.exp`, `np.cos`, `np.abs`, `np.angle`, ...). No `numpy.fft`, no
`scipy.signal.stft`, no `librosa`.

## Interface for teammates

```python
from audio_io import load_audio, save_audio
from stft import stft, istft, default_params, magnitude, phase, combine_magnitude_phase

signal, fs = load_audio("noisy.wav")        # 1-D float array in [-1, 1], fs in Hz
params = default_params(fs)                 # {'frame_len': 400, 'hop': 200, 'n_fft': 512, 'window': 'hann'} at 16 kHz
S = stft(signal, **params)                  # complex, shape (n_fft//2 + 1, num_frames) = (bins, frames)
mag, ph = magnitude(S), phase(S)

new_mag = ...                               # Spectral Subtraction or Wiener goes here

y = istft(combine_magnitude_phase(new_mag, ph), **params, length=len(signal))
save_audio("enhanced.wav", y, fs)
```

Or in one line, with a function that takes and returns a magnitude matrix:

```python
from pipeline import enhance_file
enhance_file("noisy.wav", "enhanced.wav", my_magnitude_function)
```

Rules for teammates: rows are frequency bins (bin k = k·fs/n_fft Hz), columns are
frames (frame m is centred at m·hop/fs seconds); keep the magnitude ≥ 0; use the
same `params` for `stft` and `istft`; reuse the noisy phase.

## Limitations

- Float (32-bit IEEE) WAV files are not read; `load_audio` explains how to
  re-export them as 16-bit PCM.
- No resampling: the signal keeps its own sampling rate and `default_params(fs)`
  adapts the frame size to it.
- The sample files are synthetic test signals, not speech.

See `EXPLANATION.md` for the theory and a walk-through of every function.
