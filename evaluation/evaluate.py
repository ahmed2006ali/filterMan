import os
import sys
import csv
import numpy as np
import matplotlib.pyplot as plt

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEECH_DIR = os.path.join(ROOT_DIR, "speech_enhancement")
for path in (ROOT_DIR, SPEECH_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from audio_io import load_audio, save_audio
from pipeline import process_signal
from spectral_subtraction import make_spectral_subtractor
from wiener import wiener_modify_magnitude
from evaluation.metrics import (
    compute_snr_improvement,
    compute_mse,
    compute_segmental_snr,
)
from evaluation.noise_mixer import (
    generate_speech_like_signal,
    generate_noise,
    mix_at_snr,
)

NOISE_TYPES = ["fan", "white", "changing", "jump"]

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")


def load_or_create_clean_signal(clean_wav_path=None):
    if clean_wav_path and os.path.exists(clean_wav_path):
        signal, fs = load_audio(clean_wav_path)
        return signal, fs
    fs = 16000
    return generate_speech_like_signal(fs=fs, duration=3.0, silence_sec=0.35), fs


def run_evaluation(clean_wav_path=None):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    clean_base, fs = load_or_create_clean_signal(clean_wav_path)
    save_audio(os.path.join(OUTPUT_DIR, "clean_reference.wav"), clean_base, fs)

    noise_types = NOISE_TYPES
    snr_levels = [0, 5, 10]

    methods = {
        "Spectral Subtraction": make_spectral_subtractor(
            noise_frames=10, oversubtraction_factor=1.5, spectral_floor=0.02
        ),
        "Spectral Subtraction (adaptive)": make_spectral_subtractor(
            oversubtraction_factor=1.5, spectral_floor=0.02, noise_mode="adaptive"
        ),
        "Wiener Filter": lambda mag: wiener_modify_magnitude(
            mag, noise_frames=8, min_gain=0.05
        ),
    }

    results = []
    sample_plot_data = None

    header = (
        f"{'Noise':<10} | {'Target SNR':>10} | {'Method':<32} | "
        f"{'SNR In':>8} | {'SNR Out':>8} | {'Gain (dB)':>9} | "
        f"{'SegSNR':>8} | {'MSE':>10}"
    )
    print(header)
    print("-" * len(header))

    for noise_type in noise_types:
        raw_noise = generate_noise(noise_type, len(clean_base), fs=fs, seed=42)
        for target_snr in snr_levels:
            clean, noisy = mix_at_snr(clean_base, raw_noise, target_snr)
            noisy_path = os.path.join(
                OUTPUT_DIR, f"noisy_{noise_type}_{target_snr}dB.wav"
            )
            save_audio(noisy_path, noisy, fs)

            enhanced_outputs = {}
            for method_name, modifier in methods.items():
                enhanced = process_signal(noisy, fs, modify_magnitude=modifier)
                enhanced_outputs[method_name] = enhanced

                safe_name = (method_name.lower().replace(" (", "_")
                             .replace(")", "").replace(" ", "_"))
                out_path = os.path.join(
                    OUTPUT_DIR, f"{safe_name}_{noise_type}_{target_snr}dB.wav"
                )
                save_audio(out_path, enhanced, fs)

                snr_in, snr_out, snr_gain = compute_snr_improvement(
                    clean, noisy, enhanced
                )
                seg_snr = compute_segmental_snr(clean, enhanced, fs)
                mse = compute_mse(clean, enhanced)

                row = {
                    "noise_type": noise_type,
                    "target_snr_db": target_snr,
                    "method": method_name,
                    "snr_in_db": round(snr_in, 2),
                    "snr_out_db": round(snr_out, 2),
                    "snr_gain_db": round(snr_gain, 2),
                    "seg_snr_db": round(seg_snr, 2),
                    "mse": round(mse, 6),
                }
                results.append(row)

                print(
                    f"{noise_type:<10} | {target_snr:>7} dB | {method_name:<32} | "
                    f"{snr_in:>8.2f} | {snr_out:>8.2f} | {snr_gain:>+9.2f} | "
                    f"{seg_snr:>8.2f} | {mse:>10.6f}"
                )

            if noise_type == "fan" and target_snr == 5:
                sample_plot_data = (clean, noisy, enhanced_outputs, fs)

    csv_path = os.path.join(OUTPUT_DIR, "evaluation_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    plot_snr_comparison(results)
    if sample_plot_data is not None:
        plot_waveforms(*sample_plot_data)

    print(f"\nSaved WAVs, CSV, and plots to: {OUTPUT_DIR}")


def plot_snr_comparison(results):
    noise_types = NOISE_TYPES
    methods = []
    for r in results:
        if r["method"] not in methods:
            methods.append(r["method"])
    fig, axes = plt.subplots(1, len(noise_types), figsize=(5 * len(noise_types), 4.5),
                             sharey=True)

    for ax, n_type in zip(axes, noise_types):
        sub = [r for r in results if r["noise_type"] == n_type]
        snrs = sorted(list({r["target_snr_db"] for r in sub}))
        x = np.arange(len(snrs))
        width = 0.8 / len(methods)
        for i, method in enumerate(methods):
            out = [r["snr_out_db"] for r in sub if r["method"] == method]
            ax.bar(x + (i - (len(methods) - 1) / 2) * width, out, width, label=method)
        ax.set_title(f"{n_type.capitalize()} Noise")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s} dB" for s in snrs])
        ax.set_xlabel("Input SNR")
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    axes[0].set_ylabel("Output SNR (dB)")
    axes[0].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "snr_comparison.png"), dpi=150)
    plt.close()


def plot_waveforms(clean, noisy, enhanced_outputs, fs):
    t = np.arange(len(clean)) / fs
    fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True, sharey=True)

    axes[0].plot(t, clean, color="tab:green", linewidth=0.8)
    axes[0].set_title("Clean Reference")

    axes[1].plot(t, noisy, color="tab:red", linewidth=0.8)
    axes[1].set_title("Noisy Input (Fan Noise, 5 dB)")

    axes[2].plot(t, enhanced_outputs["Spectral Subtraction"], color="tab:blue", linewidth=0.8)
    axes[2].set_title("Enhanced - Spectral Subtraction")

    axes[3].plot(t, enhanced_outputs["Wiener Filter"], color="tab:purple", linewidth=0.8)
    axes[3].set_title("Enhanced - Wiener Filter")
    axes[3].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "waveform_comparison.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    wav_arg = sys.argv[1] if len(sys.argv) > 1 else None
    run_evaluation(wav_arg)
