# Module 1 – Full explanation (study guide)

This guide walks through every part of Module 1 so you can explain it to your
professor. For each function: **what** it does, **why** we need it, **how** it
works, the **math**, what can **go wrong**, and how it **feeds the system**.

---

## 0. The big picture

```
noisy.wav ──load_audio──► x[n] ──stft──► S[k,m] ──► |S| , ∠S
                                                     │
                                  Member 2/3 change │|S| (noise removal)
                                                     ▼
enhanced.wav ◄─save_audio── y[n] ◄──istft── |S_new|·e^(j∠S)
```

* Noise like a fan is spread over certain **frequencies** and is roughly
  **constant in time**. Speech changes every few tens of milliseconds.
* So we look at the audio as a **time × frequency** picture (the STFT), reduce
  the noisy parts of the picture, and turn it back into sound (the inverse STFT).
* My module is the first and last block. If it is wrong, every algorithm after it
  is wrong too, so the most important property is: **with no processing,
  output = input**. Our tests measure a max error of about 1e-15 (≈ 309 dB SNR).

---

## 1. `audio_io.py`

### `load_audio(path, normalize=False) -> (signal, fs)`

* **What:** reads a WAV file and returns a 1-D array of floats in [-1, 1] plus
  the sampling rate `fs`.
* **Why:** every later block needs the same format: one channel, floating point,
  a known `fs`. WAV files come as 8/16/24/32-bit integers and as mono or stereo.
* **How:**
  1. Python's built-in `wave` module gives the header (channels, bytes per sample,
     fs) and the raw bytes.
  2. `_bytes_to_samples` turns the bytes into numbers and divides by full scale:
     16-bit → ÷32768, 24-bit → ÷2²³, 32-bit → ÷2³¹, 8-bit → (value − 128)/128
     because 8-bit WAV is unsigned.
  3. 24-bit has no numpy type, so we combine 3 bytes by hand:
     `b0 | b1<<8 | b2<<16`, then values ≥ 2²³ become negative (two's complement).
  4. The samples are interleaved (L R L R …), so we reshape to
     `(samples, channels)` and average the channels (`to_mono`).
* **Math:** `x_float = x_int / 2^(bits−1)`. Mono: `x[n] = (L[n] + R[n]) / 2`.
* **What could go wrong:**
  * 32-bit **float** WAV (e.g. some Audacity exports) → `wave` can't read it. We
    raise a clear error telling the user to export 16-bit PCM.
  * Dividing by the **peak** instead of full scale would change loudness between
    files. That is why peak normalization is optional and off by default.
  * Summing stereo channels instead of averaging could exceed 1.0.
* **Feeds the system:** gives Members 2–5 a clean signal and `fs`. `fs` is needed
  to convert 25 ms into samples and bins into Hz.

### `to_mono(data)`
Averages the columns of a `(samples, channels)` array; a 1-D array is returned
unchanged. Averaging keeps the result in [-1, 1].

### `normalize_peak(signal, peak=0.99)`
Optional: multiplies the signal so the loudest sample is 0.99. A silent signal is
returned unchanged (otherwise we would divide by zero). SNR in dB does not change
with scaling, but we keep it off by default so levels stay comparable.

### `save_audio(path, signal, fs)`

* **What:** writes a 16-bit PCM WAV (mono or stereo).
* **Why:** the enhanced audio must be listened to and downloaded.
* **How:** clip to [-1, 1] → multiply by 32767 → round → int16 → `wave` writes it.
* **What could go wrong:** after processing, a few samples can go above 1.0.
  Without clipping, the integer conversion **wraps around** (+1.01 becomes a large
  negative number), which sounds like a loud click. We clip and print a warning.
  Saving to 16 bits adds tiny quantization noise: measured max error 4.5e-5
  (half a 16-bit step, plus the small 32767 vs 32768 scale difference between
  saving and loading). That is about −87 dB, which is inaudible.

---

## 2. `fft.py`

### The DFT (what we want to compute)

```
X[k] = Σ_{n=0}^{N−1} x[n] · e^(−j2πkn/N),     k = 0 … N−1
```

* `X[k]` says how much of frequency `k·fs/N` Hz is in the N samples.
* `|X[k]|` = magnitude (how strong), `∠X[k]` = phase (where in time the wave starts).
* `e^(−jθ) = cos θ − j sin θ`, so the DFT is just "correlate the signal with a
  cosine and a sine of each frequency".

### `dft(x)` (reference only)
Builds the N×N matrix `W[k,n] = e^(−j2πkn/N)` and multiplies it by x. This is the
formula above literally, costs N² operations, and is used only in a test to show
our FFT gives the same numbers as the textbook formula (error 3.5e-13).

### `fft(x)` – radix-2 decimation in time

* **Why:** N² is too slow. For N = 512 that is 262,144 multiplications per frame;
  a 10 s file at 16 kHz has 801 frames. The FFT needs N·log₂N = 4,608 per frame.
* **How:** split the samples into even and odd positions:

```
X[k] = Σ x[2r]·e^(−j2πk(2r)/N) + Σ x[2r+1]·e^(−j2πk(2r+1)/N)
     = E[k] + e^(−j2πk/N) · O[k]
```

  where `E` and `O` are DFTs of size N/2. Because `E` and `O` repeat every N/2:

```
X[k]       = E[k] + W^k·O[k]
X[k + N/2] = E[k] − W^k·O[k]        (W^k = e^(−j2πk/N), the "twiddle factor")
```

  The function calls itself on the even and odd halves until the size is 1 (the
  DFT of one sample is the sample itself), then combines with the two lines above.
  There are log₂N levels, each doing N work → N·log₂N.
* **Why a power of 2:** each level halves the length. If N is not a power of 2 we
  would reach an odd length that cannot be split. That is why the STFT zero-pads
  each 400-sample frame to 512.
* **Many frames at once:** the code indexes with `x[..., 0::2]` and concatenates
  on `axis=-1`, so a `(frames, N)` matrix is transformed row by row in a single
  call. Same algorithm, but Python's overhead is paid once instead of once per
  frame (10 s of audio: 0.07 s for STFT + iSTFT).
* **What could go wrong:** length not a power of 2 → we raise `ValueError`.
  Floating-point rounding gives errors around 1e-13, which is normal.

### `ifft(X)`

```
x[n] = (1/N) Σ X[k] · e^(+j2πkn/N)  =  conj( FFT( conj(X) ) ) / N
```
Conjugating flips the sign of the exponent, so we reuse `fft` instead of writing a
second algorithm. Verified: `ifft(fft(x))` returns x with error 1.3e-15.

### `next_power_of_two(n)`
Doubles 1 until it reaches n: 400 → 512, 1102 → 2048.

---

## 3. `windows.py`

### Why a window?
Cutting a frame out of the signal is the same as multiplying by a rectangle. The
sharp edges create fake frequencies spread over the spectrum (**spectral
leakage**), which would look like noise. A window fades the frame in and out.

```
Hann:     w[n] = 0.5  − 0.5 ·cos(2πn/N)        (goes to 0 at the edges)
Hamming:  w[n] = 0.54 − 0.46·cos(2πn/N)        (edges at 0.08, lower first side-lobe)
```

### Periodic vs symmetric
We divide by **N** (periodic), not N − 1 (symmetric). The periodic Hann window
satisfies **COLA** (Constant OverLap-Add) at 50% overlap:
`w[n] + w[n + N/2] = 1` for every n. Our test checks this. COLA is the classic
condition for frames to add back to the original signal. (Our iSTFT also divides
by the window sum, so it reconstructs exactly even when COLA does not hold, e.g.
with Hamming or an odd frame length.)

### `get_window(name, N)`
Returns `hann`, `hamming`, or `rectangular` by name, or passes your own array
through after checking its length. Verified against `scipy.signal.get_window`
(error 8e-16).

---

## 4. `stft.py`

### `default_params(fs, frame_ms=25, overlap=0.5, window="hann")`

* **What:** turns "25 ms, 50% overlap" into samples for any sampling rate.

| fs | frame_len | hop | n_fft | bin width |
|---|---|---|---|---|
| 8 kHz | 200 | 100 | 256 | 31.25 Hz |
| 16 kHz | 400 | 200 | 512 | 31.25 Hz |
| 44.1 kHz | 1102 | 551 | 2048 | 21.5 Hz |

* **Why 25 ms:** speech is roughly stationary over 20–30 ms. Longer frames give
  finer frequency detail but blur fast speech changes; shorter frames do the
  opposite (the **time–frequency trade-off**).
* **Why 50% overlap:** every sample is covered by two frames, so nothing is lost
  at the window edges, and Hann satisfies COLA.
* **Why n_fft ≠ frame_len:** our FFT needs a power of 2. We keep the true 25 ms
  frame (400 samples) and **zero-pad** it to 512. Zero-padding does not add
  information; it samples the same spectrum on a finer grid. Both values can be
  changed: `default_params(fs, frame_ms=32)` gives frame_len = n_fft = 512.

### `stft(signal, frame_len, hop, n_fft=None, window="hann")`

```
S[k, m] = Σ_{n=0}^{frame_len−1} x[m·hop + n] · w[n] · e^(−j2πkn/n_fft)
```

* **How (5 steps):**
  1. **Edge padding:** add `frame_len//2` zeros at both ends, so the first and last
     samples land in the middle of a frame instead of under the near-zero edge of
     the window.
  2. **End padding:** add zeros so the last frame is complete.
     Number of frames = `1 + ceil((padded_length − frame_len) / hop)`.
  3. **Framing + window:** frame m = `padded[m·hop : m·hop + frame_len] · w`,
     written into a row of a zero matrix of width n_fft (that is the zero-padding).
  4. **FFT** of all rows at once.
  5. Keep bins 0 … n_fft/2 and transpose to **(bins × frames)**.
* **Why only half the bins:** for a real signal `X[N−k] = conj(X[k])`. The second
  half is a mirror and carries no new information. 512 → 257 bins.
* **Output meaning:** row k is frequency `k·fs/n_fft` (`frequency_axis`), column m
  is time `m·hop/fs` seconds (`time_axis`). A 1000 Hz test tone peaks at bin 32 =
  1000 Hz in our test.
* **Verified:** against numpy's `rfft` of each frame (error 2e-14) and against
  `scipy.signal.stft` after undoing its 1/sum(w) scaling (error 2.6e-14).
* **What could go wrong:** passing a stereo 2-D array (we raise an error and point
  to `to_mono`); hop larger than frame_len (gaps, samples lost → rejected); using
  different parameters in `stft` and `istft` (garbled output).

### `istft(S, frame_len, hop, n_fft=None, window="hann", length=None)`

* **What:** turns a (possibly modified) STFT matrix back into a signal.
* **How (5 steps):**
  1. **Rebuild the full spectrum** from the 257 bins with the mirror rule
     `X[n_fft−k] = conj(X[k])`. This guarantees a real output.
  2. **Inverse FFT** of each frame, keep the real part, keep the first frame_len
     samples (the rest is the zero-padding).
  3. **Overlap-add:** multiply each frame by the window again and add it at
     position `m·hop`. At the same time add `w²` into `window_sum`.
  4. **Normalize:** divide by `window_sum` wherever it is not ~0.
  5. Remove the `frame_len//2` padding and cut to `length` samples.
* **Math – why this gives perfect reconstruction:** every sample x[n] went through
  the window once in `stft` and once in `istft`, in every frame that covers it:

```
y[n] = Σ_m w[n − m·hop] · ( x[n] · w[n − m·hop] )  /  Σ_m w²[n − m·hop]  =  x[n]
```

  The numerator and denominator have the same sum, so they cancel exactly. This is
  called **weighted overlap-add (WOLA)**. It works for Hann, Hamming, 50% or 75%
  overlap, and odd frame lengths. Measured worst error over 9 settings: 1e-15,
  SNR ≥ 308 dB.
* **Why window twice:** after noise removal the frames no longer match at their
  edges. The second window fades each modified frame in and out, which avoids
  clicks at frame boundaries.
* **What could go wrong:** wrong `n_fft` (we check it from the number of bins);
  forgetting `length` (output is a little longer because of padding); a
  teammate breaking conjugate symmetry (we only accept the half spectrum, so this
  cannot happen).

### Helpers for teammates

| Function | Returns | Used by |
|---|---|---|
| `magnitude(S)` | `|S|` | Spectral subtraction subtracts noise from this |
| `phase(S)` | `∠S` in radians | Kept unchanged and reused at the end |
| `power_spectrum(S)` | `|S|²` | Wiener filter / PSD estimates |
| `combine_magnitude_phase(mag, ph)` | `mag · e^(j·ph)` | Before `istft` |
| `frequency_axis(n_fft, fs)` | Hz for each row | Spectrogram plots |
| `time_axis(num_frames, hop, fs)` | seconds for each column | Spectrogram plots |
| `check_reconstruction(x, y)` | max error, SNR in dB | Our tests; checks this module only |

**Why keep the noisy phase?** The ear is much more sensitive to the magnitude than
to the phase at normal SNRs, and estimating a clean phase is hard. Both spectral
subtraction and Wiener filtering only change the magnitude:

* Spectral subtraction: `|Ŝ| = max(|S| − |N̂|, floor)`
* Wiener: `|Ŝ| = H·|S|` with `H = SNR / (1 + SNR)` per bin, built from `|S|²` and
  the noise power.

Then `Ŝ = |Ŝ| · e^(j∠S)` → `istft`. The noise estimate (e.g. the average
magnitude of the first few frames, which are usually silence) is computed from
`magnitude(S)`. Those formulas are Member 2's and Member 3's work; they are listed
only to show where the interface is used.

---

## 5. `pipeline.py`

### `process_signal(signal, fs, modify_magnitude=None, params=None)`
`stft` → `magnitude`, `phase` → `modify_magnitude(mag)` → clamp at ≥ 0 →
`combine_magnitude_phase` → `istft(length=len(signal))`. With `None` it changes
nothing (that is our "pipeline does no harm" test). It checks that the returned
matrix has the same shape. Test: halving the magnitude gives exactly half the
signal (error < 1e-10).

### `enhance_file(input_path, output_path, modify_magnitude=None, params=None)`
Same, from a WAV file to a WAV file. Returns `(original, output, fs)` so Member 4
can compute SNR and Member 5 can plot waveforms.

---

## 6. `main.py` and `make_samples.py`

* `python main.py input.wav out.wav` prints fs, duration, STFT parameters and
  shape, then the round-trip error. It is also a simple entry point for
  PyInstaller (`pyinstaller --onefile main.py`).
* `make_samples.py` creates five synthetic files: switching tones, the same tones
  plus white noise (stationary, fan-like), a stereo 44.1 kHz file, an odd-length
  8 kHz chirp, and a 150-sample file shorter than one frame.

---

## 7. Tests (`tests/test_module1.py`) – 23 tests, all passing

| What is checked | Compared with | Measured worst error |
|---|---|---|
| FFT, N = 1 … 4096 | `numpy.fft.fft` | 1.8e-13 |
| FFT vs formula | our `dft` | 3.5e-13 |
| iFFT | `numpy.fft.ifft`, round trip | 7e-17, 1.3e-15 |
| Windows | `scipy.signal.get_window` | 8e-16 |
| STFT | numpy `rfft` per frame, `scipy.signal.stft` | 2.2e-14, 2.6e-14 |
| Round trip, 9 settings (8/16/22.05/44.1 kHz, 50/75%, Hann/Hamming, odd and 1-sample lengths) | original | 1e-15 (≥ 308 dB) |
| Load 8/16/24/32-bit WAV | `soundfile` | 0 (identical) |
| Stereo → mono, clipping, float-WAV error message | expected values | pass |
| All sample files through `enhance_file` | original | ≈ 309 dB |
| Speed: 10 s at 16 kHz | — | 0.07 s |

An error of 1e-13 to 1e-16 is floating-point rounding (doubles have ~16 digits),
so "equal" in practice.

---

## 8. Official requirements vs optional extras

* **Required by the PDF (Speech Enhancement):** STFT / inverse STFT from scratch ✔
  (this module), simple noise estimation, spectral subtraction demo with SNR
  before/after (teammates), README + samples ✔ (module part), Windows .exe, demo
  video, note on what the team wrote ✔ (README table).
* **Our choice, not required:** writing the FFT ourselves (we did, because
  `numpy.fft` cannot be inside the solution), Hamming window option, 24/32-bit
  WAV support, `pipeline.py`, `main.py`.
* **Not in this module:** noise estimation, spectral subtraction, Wiener, SNR
  before/after, GUI, packaging.

## 9. Questions your professor may ask

1. *Why STFT and not one FFT of the whole file?* Speech changes over time; one FFT
   would mix all moments together and we could not remove noise only where it is.
2. *Why does the FFT need a power of 2?* Each stage halves the length.
3. *What is zero-padding doing?* Interpolates the spectrum on a finer grid so we
   can use a 512-point FFT; it adds no new information.
4. *Why 257 bins?* n_fft/2 + 1 for a real signal; the rest is a mirror.
5. *How do you know the iSTFT is correct?* Round-trip error ~1e-15 on many
   settings, and our STFT matches scipy's to 1e-14.
6. *Why keep the noisy phase?* The ear mostly hears magnitude; clean phase is hard
   to estimate; it is the standard approach for spectral subtraction/Wiener.
7. *What is COLA?* Overlapping windows add to a constant, so overlap-add gives back
   the original; periodic Hann at 50% overlap satisfies it.
