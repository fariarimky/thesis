import os
import random
import torch
import torchaudio
from multiprocessing import Pool, cpu_count
from glob import glob

# Path to ESC-50 noise WAV files
ESC_NOISE_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
SAMPLE_RATE = 16000


def load_noise_files(noise_dir):
    """Load all noise file paths from ESC-50."""
    return glob(os.path.join(noise_dir, "*.wav"))


def match_length(waveform, target_length):
    """Loop or trim the waveform to match the target length."""
    if waveform.size(1) >= target_length:
        return waveform[:, :target_length]
    repeat_factor = (target_length + waveform.size(1) - 1) // waveform.size(1)
    waveform = waveform.repeat(1, repeat_factor)[:, :target_length]
    return waveform


def add_esc_noise(clean_waveform, noise_waveform, snr_db=5.0):
    """Add ESC-50 noise to a clean waveform at a specific SNR."""
    clean_power = clean_waveform.pow(2).mean()
    noise_power = noise_waveform.pow(2).mean()
    snr = 10 ** (snr_db / 10)
    scale = torch.sqrt(clean_power / (snr * noise_power))
    noisy_waveform = clean_waveform + scale * noise_waveform
    return torch.clamp(noisy_waveform, -1.0, 1.0)


def process_file(file_path, output_dir, noise_paths, snr_db=5.0):
    """Process a single clean WAV file and add noise."""
    file_name = os.path.basename(file_path)
    output_path = os.path.join(output_dir, file_name)

    if os.path.exists(output_path):
        return

    try:
        clean_waveform, sr = torchaudio.load(file_path)
        if sr != SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
            clean_waveform = resampler(clean_waveform)

        if clean_waveform.size(0) > 1:
            clean_waveform = torch.mean(clean_waveform, dim=0, keepdim=True)

        noise_path = random.choice(noise_paths)
        noise_waveform, noise_sr = torchaudio.load(noise_path)

        if noise_sr != SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(noise_sr, SAMPLE_RATE)
            noise_waveform = resampler(noise_waveform)

        if noise_waveform.size(0) > 1:
            noise_waveform = torch.mean(noise_waveform, dim=0, keepdim=True)

        noise_waveform = match_length(noise_waveform, clean_waveform.size(1))
        noisy_waveform = add_esc_noise(clean_waveform, noise_waveform, snr_db=snr_db)

        torchaudio.save(output_path, noisy_waveform, SAMPLE_RATE)
        print(f"Processed {file_name}")
    except Exception as e:
        print(f"❌ Error processing {file_name}: {e}")


def process_all_files(clean_dir, noisy_dir):
    os.makedirs(noisy_dir, exist_ok=True)
    clean_paths = sorted(glob(os.path.join(clean_dir, "*.wav")))
    noise_paths = load_noise_files(ESC_NOISE_DIR)

    args = [(path, noisy_dir, noise_paths) for path in clean_paths]

    print(f"🚀 Starting with {cpu_count()} workers on {len(args)} files...")
    with Pool(cpu_count()) as pool:
        pool.starmap(process_file, args)


if __name__ == "__main__":
    clean_dir = "/home/users0/haquefa/data/cv/wav/clean"
    noisy_dir = "/home/users0/haquefa/data/cv/wav/noisy_esc"

    process_all_files(clean_dir, noisy_dir)
