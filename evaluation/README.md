# Evaluation Module (Member 4)

Written from scratch by Member 4 using NumPy and Matplotlib.
Evaluates Spectral Subtraction vs. Wiener Filtering across fan, white, and time-varying noise at 0 dB, 5 dB, and 10 dB SNR.

## Files
- `metrics.py`: From-scratch SNR, SNR improvement, Segmental SNR, and MSE.
- `noise_mixer.py`: Generates fan, white, and changing noise and mixes audio at exact target SNRs.
- `evaluate.py`: Runs both enhancement algorithms, saves enhanced WAVs, exports `evaluation_results.csv`, and generates comparison plots.

## How to Run
```bash
python evaluation/evaluate.py
