import os
import glob
import random
import torch
import torchaudio
import multiprocessing
from multiprocessing import Pool, cpu_count

ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
CLEAN_DIR = "/home/users0/haquefa/data/cv/wav/clean"
NOISY_DIR = "/home/users0/haquefa/data/cv/wav/noisy_esc50"
SAMPLE_RATE = 16000

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load all ESC-50 noise files once
ESC_NOISE_FILES = glob.glob(os.path.join(ESC50_DIR, "*.wav"))


def load_and_resample(filepath, target_sr=16000):
    waveform, sr = torchaudio.load(filepath)
    waveform = waveform.to(device)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr).to(device)
        waveform = resampler(waveform)
    return waveform


def mix_noise(clean_waveform, noise_waveform, snr_db):
    # Match lengths
    if noise_waveform.size(1) < clean_waveform.size(1):
        repeats = (clean_waveform.size(1) // noise_waveform.size(1)) + 1
        noise_waveform = noise_waveform.repeat(1, repeats)
    noise_waveform = noise_waveform[:, :clean_waveform.size(1)]

    # Normalize
    clean_power = clean_waveform.norm(p=2)
    noise_power = noise_waveform.norm(p=2)
    snr = 10 ** (snr_db / 20)
    scale = clean_power / (snr * noise_power)
    noisy_waveform = clean_waveform + scale * noise_waveform
    return torch.clamp(noisy_waveform, -1.0, 1.0)


def add_esc50_noise_to_file(clean_path):
    filename = os.path.basename(clean_path)
    noisy_path = os.path.join(NOISY_DIR, filename)

    if os.path.exists(noisy_path):
        return  # Skip if already done

    try:
        clean_waveform = load_and_resample(clean_path)
        noise_file = random.choice(ESC_NOISE_FILES)
        noise_waveform = load_and_resample(noise_file)

        snr_db = random.uniform(5, 15)
        noisy_waveform = mix_noise(clean_waveform, noise_waveform, snr_db)

        torchaudio.save(noisy_path, noisy_waveform.cpu(), SAMPLE_RATE)
        print(f"✔️ Processed: {filename} with {os.path.basename(noise_file)} @ {snr_db:.1f} dB SNR")
    except Exception as e:
        print(f"❌ Error processing {filename}: {e}")


def run_parallel_noise_addition():
    os.makedirs(NOISY_DIR, exist_ok=True)
    clean_files = glob.glob(os.path.join(CLEAN_DIR, "*.wav"))
    print(f"Found {len(clean_files)} clean files. Starting noise addition...")

    with Pool(cpu_count()) as pool:
        pool.map(add_esc50_noise_to_file, clean_files)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    run_parallel_noise_addition()
