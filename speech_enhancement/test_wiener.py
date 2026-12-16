from pathlib import Path
from wiener import run_wiener_on_file

base_dir = Path(__file__).resolve().parent
samples_dir = base_dir / "samples"
wav_files = list(samples_dir.glob("*.wav"))

sample_in = wav_files[0]
sample_out = base_dir / "wiener_test_output.wav"

_, _, fs = run_wiener_on_file(
    str(sample_in),
    str(sample_out),
    noise_frames=8,
    min_gain=0.05,
)

print("Done! Input:", sample_in, "| Output:", sample_out, "| fs:", fs)
