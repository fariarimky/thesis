#!/usr/bin/env python3
import os
import glob
import random
import torchaudio
import torch
import csv

SAMPLE_RATE = 16000
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"

# Input dirs (MP3s)
LS_MP3_DIR = "/home/users0/haquefa/data/LibriSpeech/mp3"
CV_MP3_DIR = "/home/users0/haquefa/data/cv/en/clips"
CV_TSV = "/home/users0/haquefa/data/cv/en/validated.tsv"
MAX_FILES = 10  # limit for testing
# Output root
OUTPUT_ROOT = "/home/users0/haquefa/data/mytest"

# Config
MIN_LENGTH = 30 * SAMPLE_RATE  # min 30 sec
SNR_VALUES = [-10, -5]         # SNR levels

def load_audio(path):
    wav, sr = torchaudio.load(path)
    wav = wav.mean(dim=0)  # mono
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    return wav

def load_noises():
    noises = []
    for p in glob.glob(f"{ESC50_DIR}/*.wav"):
        try:
            wav = load_audio(p)
            noises.append((wav, p))
        except Exception as e:
            print(f"⚠️ Failed loading {p}: {e}")
    return noises

def mix_with_noise(clean, noises, snr_db):
    """Mix clean audio with random noises at target SNR."""
    length = clean.size(0)

    noise_full = torch.zeros(length)
    used_files = []
    cur = 0
    while cur < length:
        noise, path = random.choice(noises)
        if noise.size(0) < 5 * SAMPLE_RATE:
            continue
        seg_len = min(noise.size(0), length - cur)
        noise_full[cur:cur+seg_len] = noise[:seg_len]
        used_files.append(path)
        cur += seg_len

    clean_power = torch.norm(clean)
    noise_power = torch.norm(noise_full) + 1e-7
    snr_scale = clean_power / (noise_power * (10 ** (snr_db / 20)))
    noisy = clean + snr_scale * noise_full

    return torch.clamp(noisy, -1.0, 1.0), used_files

def get_cv_mp3_files(tsv_path, mp3_dir):
    """Return only validated CV mp3 files."""
    files = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()[1:]  # skip header
    for line in lines:
        parts = line.strip().split("\t")
        if len(parts) > 1:
            fname = parts[1]
            path = os.path.join(mp3_dir, fname)
            if os.path.exists(path):
                files.append(path)
    return files

def get_ls_mp3_files(mp3_dir):
    return glob.glob(os.path.join(mp3_dir, "**/*.mp3"), recursive=True)

def process_dataset(name, mp3_files, noises):
    out_clean = os.path.join(OUTPUT_ROOT, name, "clean")
    out_noisy10 = os.path.join(OUTPUT_ROOT, name, "noisy-10")
    out_noisy5 = os.path.join(OUTPUT_ROOT, name, "noisy-5")
    meta_path = os.path.join(OUTPUT_ROOT, name, "metadata.csv")

    os.makedirs(out_clean, exist_ok=True)
    os.makedirs(out_noisy10, exist_ok=True)
    os.makedirs(out_noisy5, exist_ok=True)

    print(f"Found {len(mp3_files)} mp3 files in {name}")

    metadata = []

    count = 0


    for f in mp3_files:
        try:
            clean = load_audio(f)
            if clean.size(0) < MIN_LENGTH:
                continue
            count += 1
            if count > MAX_FILES:
                break
            base = os.path.splitext(os.path.basename(f))[0]

            # Save clean WAV
            clean_path = os.path.join(out_clean, base + ".wav")
            torchaudio.save(clean_path, clean.unsqueeze(0), SAMPLE_RATE)

            # Noisy versions
            for snr in SNR_VALUES:
                noisy, noise_files = mix_with_noise(clean, noises, snr)
                if snr == -10:
                    noisy_path = os.path.join(out_noisy10, base + ".wav")
                else:
                    noisy_path = os.path.join(out_noisy5, base + ".wav")

                torchaudio.save(noisy_path, noisy.unsqueeze(0), SAMPLE_RATE)

                metadata.append({
                    "clean_path": clean_path,
                    "noisy_path": noisy_path,
                    "snr": snr,
                    "noise_files": ";".join(noise_files)
                })

        except Exception as e:
            print(f"❌ Error {f}: {e}")

    # Save metadata
    with open(meta_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["clean_path", "noisy_path", "snr", "noise_files"])
        writer.writeheader()
        writer.writerows(metadata)

    print(f"✅ Saved metadata for {name} at {meta_path}")

if __name__ == "__main__":
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    noises = load_noises()

    # CV: validated MP3s
    cv_files = get_cv_mp3_files(CV_TSV, CV_MP3_DIR)
    process_dataset("cv", cv_files, noises)

    # LS: all MP3s
    ls_files = get_ls_mp3_files(LS_MP3_DIR)
    process_dataset("ls", ls_files, noises)
