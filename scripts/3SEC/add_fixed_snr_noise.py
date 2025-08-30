import os
import random
import argparse
import torchaudio
import torch
import numpy as np
from tqdm import tqdm
import csv

SAMPLE_RATE = 16000
EPS = 1e-7

def load_audio(path, target_sr=16000):
    waveform, sr = torchaudio.load(path)
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(waveform)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)  # Convert to mono
    return waveform

def snr_scale(clean, noise, snr_db):
    clean_power = torch.norm(clean)
    noise_power = torch.norm(noise)
    scale = (clean_power / (10 ** (snr_db / 20))) / (noise_power + EPS)
    return scale

def add_noise_fixed_snr(clean, noises, snr_db, device):
    clean_len = clean.shape[1]
    noisy = torch.zeros_like(clean)
    total_noise = torch.zeros_like(clean)
    noise_used = []

    current_len = 0
    while current_len < clean_len:
        noise_wav = random.choice(noises)
        noise = noise_wav.clone().to(device)
        noise_used.append("..." + noise_wav.meta['path'][-40:])

        # Repeat or truncate as needed
        needed = clean_len - current_len
        if noise.shape[1] >= needed:
            chunk = noise[:, :needed]
        else:
            reps = int(np.ceil(needed / noise.shape[1]))
            chunk = noise.repeat(1, reps)[:, :needed]

        total_noise[:, current_len:current_len + chunk.shape[1]] = chunk
        current_len += chunk.shape[1]

    # SNR scaling
    scale = snr_scale(clean, total_noise, snr_db)
    noisy = clean + scale * total_noise
    noisy = torch.clamp(noisy, -1.0, 1.0)
    return noisy, noise_used

def process_files(clean_dir, noise_dir, out_dir, snr_db, csv_path=None):
    os.makedirs(out_dir, exist_ok=True)
    clean_files = [f for f in os.listdir(clean_dir) if f.lower().endswith(('.wav', '.mp3'))]
    noise_paths = [os.path.join(noise_dir, f) for f in os.listdir(noise_dir) if f.lower().endswith(('.wav', '.mp3'))]

    # Load noise in memory
    noises = []
    for path in noise_paths:
        wav = load_audio(path).to('cpu')
        wav.meta = {'path': path}
        noises.append(wav)

    rows = []
    for fname in tqdm(clean_files):
        clean_path = os.path.join(clean_dir, fname)
        clean = load_audio(clean_path).to('cpu')
        noisy, noise_files = add_noise_fixed_snr(clean, noises, snr_db, 'cpu')
        out_path = os.path.join(out_dir, os.path.splitext(fname)[0] + ".wav")
        torchaudio.save(out_path, noisy, SAMPLE_RATE)

        rows.append({
            'clean_path': clean_path,
            'noisy_path': out_path,
            'snr_db': snr_db,
            'noise_files': noise_files,
        })

    if csv_path:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['clean_path', 'noisy_path', 'snr_db', 'noise_files'])
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    'clean_path': row['clean_path'],
                    'noisy_path': row['noisy_path'],
                    'snr_db': row['snr_db'],
                    'noise_files': ';'.join(row['noise_files']),
                })

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--clean_dir', type=str, required=True, help="Directory of clean MP3/WAVs")
    parser.add_argument('--noise_dir', type=str, required=True, help="Directory of noise WAVs/MP3s")
    parser.add_argument('--out_dir', type=str, required=True, help="Output directory for noisy WAVs")
    parser.add_argument('--csv_path', type=str, help="Optional path to save metadata CSV")
    parser.add_argument('--snr_db', type=float, required=True, help="Fixed SNR in dB (e.g., 10)")

    args = parser.parse_args()
    process_files(
        args.clean_dir,
        args.noise_dir,
        args.out_dir,
        snr_db=args.snr_db,
        csv_path=args.csv_path
    )