import numpy as np

from pipeline import enhance_file, process_signal

# bageeb average el-noise
def estimate_noise_power(noisy_power, noise_frames=8):
    # initial noise frames
    k = min(max(1, noise_frames), noisy_power.shape[1])
    return np.mean(noisy_power[:, :k], axis=1, keepdims=True)

#ba7seb el-gain bta3 wiener (0 , 1)
def compute_wiener_gain(noisy_power, noise_power, min_gain=0.05):
    # wiener gain per bin and frame
    speech_power = np.maximum(noisy_power - noise_power, 0.0)
    gain = speech_power / (speech_power + noise_power + 1e-10)
    return np.maximum(gain, min_gain)

#b7awel el-magnitude le power, a7seb el-gain
def wiener_modify_magnitude(mag, noise_frames=8, min_gain=0.05):
    # pipeline hook: mag -> new_mag
    noisy_power = np.asarray(mag, dtype=np.float64) ** 2
    noise_power = estimate_noise_power(noisy_power, noise_frames=noise_frames)
    gain = compute_wiener_gain(noisy_power, noise_power, min_gain=min_gain)
    return mag * gain

#lw m3aya array signal gahza w 3ayez anaddafha 3ala tool
def denoise_audio_wiener(signal, fs, noise_frames=8, min_gain=0.05, params=None):
    # direct signal call
    def _mod(mag):
        return wiener_modify_magnitude(mag, noise_frames=noise_frames, min_gain=min_gain)

    return process_signal(signal, fs, modify_magnitude=_mod, params=params)

#nafso bs le file audio w byb3at params le el-pipeline
def enhance_file_wiener(input_path, output_path, noise_frames=8, min_gain=0.05, params=None):
    # file-to-file helper
    def _mod(mag):
        return wiener_modify_magnitude(mag, noise_frames=noise_frames, min_gain=min_gain)

    return enhance_file(input_path, output_path, modify_magnitude=_mod, params=params)

def run_wiener_on_file(input_path, output_path, noise_frames=8, min_gain=0.05):
    def _mod(mag):
        return wiener_modify_magnitude(mag, noise_frames=noise_frames, min_gain=min_gain)

    return enhance_file(input_path, output_path, modify_magnitude=_mod)
