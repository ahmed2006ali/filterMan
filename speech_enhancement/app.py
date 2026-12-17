"""Streamlit interface for the speech-enhancement DSP project.

Run from this directory with:
    streamlit run app.py
"""

from pathlib import Path
import hashlib
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from audio_io import load_audio, save_audio
from pipeline import process_signal
from spectral_subtraction import make_spectral_subtractor
from stft import default_params, magnitude, stft
from wiener import wiener_modify_magnitude


st.set_page_config(page_title="Speech Enhancement", page_icon="🎙️", layout="wide")


def _load_uploaded_wav(uploaded_file):
    """Pass the uploaded bytes through the project's WAV loader."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "uploaded.wav"
        path.write_bytes(uploaded_file.getvalue())
        return load_audio(path)


def _wav_bytes(signal, sample_rate):
    """Encode audio with the project's 16-bit PCM WAV writer."""
    with tempfile.TemporaryDirectory() as temp_dir:
        path = Path(temp_dir) / "enhanced.wav"
        save_audio(path, signal, sample_rate)
        return path.read_bytes()


def _plot_waveform(signal, sample_rate, label):
    # Keep long recordings responsive while preserving the overall waveform.
    stride = max(1, int(np.ceil(len(signal) / 100_000)))
    sample_indices = np.arange(0, len(signal), stride)
    times = sample_indices / sample_rate
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.plot(times, signal[::stride], linewidth=0.65, color="#2878b5")
    ax.set(title=label, xlabel="Time (seconds)", ylabel="Amplitude")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def _plot_spectrogram(signal, sample_rate, label):
    params = default_params(sample_rate)
    spectrum = stft(signal, **params)
    values = magnitude(spectrum)
    values_db = 20.0 * np.log10(np.maximum(values, 1e-10))
    times = np.arange(values.shape[1]) * params["hop"] / sample_rate
    freqs = np.arange(values.shape[0]) * sample_rate / params["n_fft"]

    fig, ax = plt.subplots(figsize=(10, 3.2))
    mesh = ax.pcolormesh(times, freqs, values_db, shading="auto", cmap="magma")
    ax.set(title=label, xlabel="Time (seconds)", ylabel="Frequency (Hz)")
    fig.colorbar(mesh, ax=ax, label="Magnitude (dB)")
    fig.tight_layout()
    return fig


st.title("Speech Enhancement")
st.write(
    "Upload one noisy WAV recording, choose a classical DSP method, and compare "
    "the original and enhanced audio. Processing uses the project's own STFT, "
    "noise-reduction algorithms, and inverse STFT."
)

uploaded = st.file_uploader("Noisy speech recording (WAV)", type=["wav"])

if uploaded is None:
    st.info("Upload a PCM WAV file to begin. The current audio loader supports integer PCM WAV.")
    st.stop()

try:
    uploaded_bytes = uploaded.getvalue()
    upload_key = hashlib.sha256(uploaded_bytes).hexdigest()
    original, sample_rate = _load_uploaded_wav(uploaded)
except (ValueError, OSError) as error:
    st.error("Could not load this WAV file: %s" % error)
    st.stop()

if original.size == 0:
    st.error("The uploaded WAV contains no audio samples.")
    st.stop()

duration = len(original) / sample_rate
st.caption(
    "%.2f seconds · %s Hz · mono after channel averaging"
    % (duration, format(sample_rate, ","))
)

with st.sidebar:
    st.header("Enhancement settings")
    algorithm = st.selectbox(
        "Algorithm", ["Spectral Subtraction", "Wiener Filtering"]
    )
    noise_mode = "fixed"
    if algorithm == "Spectral Subtraction":
        noise_mode = st.radio(
            "Noise estimate",
            ["fixed", "adaptive"],
            format_func=lambda m: {
                "fixed": "Fixed (opening frames)",
                "adaptive": "Adaptive (tracks changing noise)",
            }[m],
            help="Adaptive follows noise that changes over time and does not need "
                 "a noise-only start.",
        )
    if noise_mode == "fixed":
        st.caption("Noise is estimated from the opening frames of this recording.")
        noise_frames = st.slider(
            "Opening frames used for noise estimate",
            min_value=1,
            max_value=50,
            value=10 if algorithm == "Spectral Subtraction" else 8,
            help="At the default 25 ms frame length, 8–10 frames are about 0.2–0.25 seconds.",
        )
    else:
        st.caption("Noise is tracked in every frame (minimum tracking + simple VAD).")
        noise_frames = 10

    if algorithm == "Spectral Subtraction":
        oversubtraction = st.slider(
            "Oversubtraction strength (α)", 0.5, 3.0, 1.5, step=0.1,
            help="Higher values remove more estimated noise but can weaken speech.",
        )
        spectral_floor = st.slider(
            "Spectral floor (β)", 0.0, 0.2, 0.02, step=0.01,
            help="Keeps a fraction of each magnitude bin to limit musical artifacts.",
        )
    else:
        min_gain = st.slider(
            "Minimum Wiener gain", 0.0, 0.5, 0.05, step=0.01,
            help="A higher floor preserves more quiet speech and background noise.",
        )

run = st.button("Enhance audio", type="primary")

if run:
    if algorithm == "Spectral Subtraction":
        modifier = make_spectral_subtractor(
            noise_frames=noise_frames,
            oversubtraction_factor=oversubtraction,
            spectral_floor=spectral_floor,
            noise_mode=noise_mode,
        )
    else:
        modifier = lambda mag: wiener_modify_magnitude(
            mag, noise_frames=noise_frames, min_gain=min_gain
        )

    try:
        with st.spinner("Enhancing the recording with the shared STFT pipeline…"):
            enhanced = process_signal(original, sample_rate, modify_magnitude=modifier)
            enhanced_wav = _wav_bytes(enhanced, sample_rate)
        st.session_state["enhancement_result"] = {
            "upload_key": upload_key,
            "algorithm": algorithm + (" (adaptive noise)" if noise_mode == "adaptive" else ""),
            "original": original,
            "enhanced": enhanced,
            "sample_rate": sample_rate,
            "enhanced_wav": enhanced_wav,
        }
    except (ValueError, TypeError, FloatingPointError) as error:
        st.error("Enhancement failed: %s" % error)

result = st.session_state.get("enhancement_result")
if result and result["upload_key"] == upload_key:
    st.subheader("Audio comparison")
    st.caption("Processed with %s" % result["algorithm"])
    audio_columns = st.columns(2)
    with audio_columns[0]:
        st.markdown("**Original**")
        st.audio(uploaded.getvalue(), format="audio/wav")
    with audio_columns[1]:
        st.markdown("**Enhanced**")
        st.audio(result["enhanced_wav"], format="audio/wav")

    st.download_button(
        "Download enhanced WAV",
        data=result["enhanced_wav"],
        file_name="enhanced_%s" % Path(uploaded.name).name,
        mime="audio/wav",
    )

    st.subheader("Waveforms")
    waveform_columns = st.columns(2)
    with waveform_columns[0]:
        fig = _plot_waveform(result["original"], sample_rate, "Original waveform")
        st.pyplot(fig)
        plt.close(fig)
    with waveform_columns[1]:
        fig = _plot_waveform(result["enhanced"], sample_rate, "Enhanced waveform")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Spectrograms")
    st.caption("Magnitude shown in dB; the project reuses the noisy recording's phase for reconstruction.")
    spectrogram_columns = st.columns(2)
    with spectrogram_columns[0]:
        fig = _plot_spectrogram(result["original"], sample_rate, "Original spectrogram")
        st.pyplot(fig)
        plt.close(fig)
    with spectrogram_columns[1]:
        fig = _plot_spectrogram(result["enhanced"], sample_rate, "Enhanced spectrogram")
        st.pyplot(fig)
        plt.close(fig)

    st.info(
        "Fixed noise estimation uses the first selected frames and works best when "
        "the recording starts with a short pause. For noise that changes over time, "
        "choose the adaptive noise estimate (Spectral Subtraction)."
    )
    st.caption(
        "Objective SNR/MSE scoring requires a clean reference and is not calculated "
        "for this upload. The enhancement itself processes only the noisy recording."
    )
