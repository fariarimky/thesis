import os
import glob
import random
import torch
import torchaudio
import multiprocessing
from multiprocessing import Pool, cpu_count

# Config
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
CLEAN_DIR = "/home/users0/haquefa/data/cv/wav/clean"
NOISY_DIR = "/home/users0/haquefa/data/cv/wav/noisy_esc50_controlled"
SAMPLE_RATE = 16000
SNR_RANGE = (5, 15)  # More reasonable SNR range


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load all ESC-50 noise file paths (lazy loading)
ESC_NOISE_PATHS = glob.glob(os.path.join(ESC50_DIR, "*.wav"))


def load_and_resample(filepath, target_sr=16000):
    """Load and resample audio (GPU-accelerated)"""
    waveform, sr = torchaudio.load(filepath)
    waveform = waveform.to(device)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    return waveform


def normalize(waveform):
    """Peak normalization to [-1, 1] (GPU-compatible)"""
    return waveform / (waveform.abs().max() + 1e-7)


def mix_at_snr(clean, noise, snr_db):
    """GPU-accelerated mixing with SNR control and normalization"""
    # Ensure noise matches clean length
    if noise.size(1) < clean.size(1):
        noise = noise.repeat(1, (clean.size(1) // noise.size(1)) + 1)
    noise = noise[:, :clean.size(1)]

    # Normalize clean and noise individually (optional but recommended)
    clean = normalize(clean)
    noise = normalize(noise)

    # Calculate scaling factor for desired SNR
    clean_rms = torch.sqrt(torch.mean(clean ** 2))
    noise_rms = torch.sqrt(torch.mean(noise ** 2))
    snr_linear = 10 ** (snr_db / 20)
    scale = (clean_rms / (noise_rms * snr_linear + 1e-7))

    # Mix and renormalize
    noisy = clean + scale * noise
    return normalize(noisy)


def process_file(clean_path):
    filename = os.path.basename(clean_path)
    noisy_path = os.path.join(NOISY_DIR, filename)

    if os.path.exists(noisy_path):
        return  # Skip existing files

    try:
        # Load and preprocess clean audio (full length)
        clean = load_and_resample(clean_path)
        clean = clean.mean(dim=0, keepdim=True)  # Force mono

        # Load random noise (full length)
        noise_path = random.choice(ESC_NOISE_PATHS)
        noise = load_and_resample(noise_path)
        noise = noise.mean(dim=0, keepdim=True)  # Force mono

        # Mix at random SNR
        snr_db = random.uniform(*SNR_RANGE)
        noisy = mix_at_snr(clean, noise, snr_db)

        # Save (move to CPU first)
        torchaudio.save(noisy_path, noisy.cpu(), SAMPLE_RATE)
        print(f"Processed {filename} (SNR: {snr_db:.1f} dB)")
    except Exception as e:
        print(f"Error processing {filename}: {str(e)}")


def main():
    os.makedirs(NOISY_DIR, exist_ok=True)
    clean_files = glob.glob(os.path.join(CLEAN_DIR, "*.wav"))

    # Use fewer workers to avoid GPU memory issues
    num_workers = min(32, cpu_count())
    with Pool(num_workers) as pool:
        pool.map(process_file, clean_files)


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")  # Required for CUDA + multiprocessing
    main()