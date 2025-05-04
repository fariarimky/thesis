import os
import glob
import random
import torch
import torchaudio
import numpy as np
from multiprocessing import Pool, cpu_count
from pathlib import Path

# Config
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
CLEAN_DIR = "/home/users0/haquefa/data/cv/wav/clean"
NOISY_DIR = "/home/users0/haquefa/data/cv/wav/noisy_esc50_controlled"
SAMPLE_RATE = 16000
SNR_RANGE = (5, 15)  # More reasonable SNR range
MAX_LENGTH = 48000  # 3 seconds at 16kHz

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load and preprocess ESC-50 noises
ESC_NOISE_FILES = []
for file in glob.glob(os.path.join(ESC50_DIR, "*.wav")):
    try:
        wav, sr = torchaudio.load(file)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        ESC_NOISE_FILES.append(wav)
    except:
        continue

print(f"Loaded {len(ESC_NOISE_FILES)} noise samples")


def normalize_waveform(waveform):
    return waveform / (waveform.abs().max() + 1e-7)


def calculate_rms(waveform):
    return torch.sqrt(torch.mean(waveform ** 2))


def mix_at_snr(clean, noise, snr_db):
    clean_rms = calculate_rms(clean)
    noise_rms = calculate_rms(noise)

    snr_linear = 10 ** (snr_db / 20)
    desired_noise_rms = clean_rms / snr_linear

    # Adjust noise to match desired RMS
    noise = noise * (desired_noise_rms / (noise_rms + 1e-7))

    # Mix signals
    mixed = clean + noise

    # Normalize to prevent clipping
    mixed = normalize_waveform(mixed)
    return mixed


def process_file(clean_path):
    filename = Path(clean_path).name
    noisy_path = os.path.join(NOISY_DIR, filename)

    if os.path.exists(noisy_path):
        return

    try:
        # Load clean audio
        clean, sr = torchaudio.load(clean_path)
        if sr != SAMPLE_RATE:
            clean = torchaudio.functional.resample(clean, sr, SAMPLE_RATE)
        clean = clean.mean(dim=0, keepdim=True)  # to mono

        # Trim/pad to consistent length
        if clean.shape[1] > MAX_LENGTH:
            clean = clean[:, :MAX_LENGTH]
        else:
            pad_len = MAX_LENGTH - clean.shape[1]
            clean = torch.nn.functional.pad(clean, (0, pad_len))

        # Select and prepare noise
        noise = random.choice(ESC_NOISE_FILES)
        if noise.shape[1] < MAX_LENGTH:
            noise = noise.repeat(1, (MAX_LENGTH // noise.shape[1]) + 1)
        noise = noise[:, :MAX_LENGTH]

        # Mix at random SNR
        snr_db = random.uniform(*SNR_RANGE)
        noisy = mix_at_snr(clean, noise, snr_db)

        # Save
        torchaudio.save(noisy_path, noisy.cpu(), SAMPLE_RATE)
        print(f"Processed {filename} at SNR: {snr_db:.1f}dB")
    except Exception as e:
        print(f"Error processing {filename}: {str(e)}")


def main():
    os.makedirs(NOISY_DIR, exist_ok=True)
    clean_files = [os.path.join(CLEAN_DIR, f) for f in os.listdir(CLEAN_DIR) if f.endswith('.wav')]

    print(f"Processing {len(clean_files)} files with {cpu_count()} workers...")
    with Pool(cpu_count()) as pool:
        pool.map(process_file, clean_files)


if __name__ == "__main__":
    torchaudio.set_audio_backend("sox_io")
    main()