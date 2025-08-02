import os
import torchaudio
import soundfile as sf
import numpy as np
import random
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import csv

# === CONFIG ===
CLEAN_DIRS = [
    "/home/users0/haquefa/data/mix/3sec",
    "/home/users0/haquefa/data/mix/5sec"
]
NOISY_DIRS = [
    "/home/users0/haquefa/data/mix/3sec_noisy",
    "/home/users0/haquefa/data/mix/5sec_noisy"
]
os.makedirs(NOISY_DIRS[0], exist_ok=True)
os.makedirs(NOISY_DIRS[1], exist_ok=True)
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
CSV_PATH = "/home/users0/haquefa/data/mix/noisy_mixing_metadata.csv"
SNR_DB = -5
TARGET_SR = 16000
FILES_PER_DIR = 10  # 10 files × 2 = 20 clean → 40,000 noisy

# === Ensure output dirs exist ===
for out_dir in NOISY_DIRS:
    os.makedirs(out_dir, exist_ok=True)

# === Load ESC-50 noise files ===
esc50_files = [os.path.join(ESC50_DIR, f) for f in sorted(os.listdir(ESC50_DIR)) if f.endswith(".wav")]

# === Prepare clean chunk list ===
clean_chunks = []
for clean_dir, noisy_dir in zip(CLEAN_DIRS, NOISY_DIRS):
    all_wavs = sorted([f for f in os.listdir(clean_dir) if f.endswith(".wav")])
    selected = random.sample(all_wavs, FILES_PER_DIR)
    for fname in selected:
        clean_chunks.append((os.path.join(clean_dir, fname), noisy_dir))

# === Noise mixing helper ===
def add_noise(clean, noise, snr_db):
    clean_len = clean.shape[-1]
    if noise.shape[-1] < clean_len:
        repeat_factor = int(np.ceil(clean_len / noise.shape[-1]))
        noise = noise.repeat(1, repeat_factor)[:, :clean_len]
    else:
        start = random.randint(0, noise.shape[-1] - clean_len)
        noise = noise[:, start:start+clean_len]
    clean_power = clean.norm(p=2)
    noise_power = noise.norm(p=2)
    snr_ratio = 10 ** (snr_db / 20)
    scale = clean_power / (snr_ratio * noise_power + 1e-7)
    noisy = clean + scale * noise
    return noisy.clamp(-1.0, 1.0)

# === Worker function ===
def process_clean_file(args):
    clean_path, out_dir = args
    entries = []
    try:
        clean_wav, sr = torchaudio.load(clean_path)
        if sr != TARGET_SR:
            clean_wav = torchaudio.transforms.Resample(sr, TARGET_SR)(clean_wav)

        basename = os.path.splitext(os.path.basename(clean_path))[0]
        subfolder = os.path.join(out_dir, basename)
        os.makedirs(subfolder, exist_ok=True)
        chunk_type = "3sec" if "3sec" in clean_path else "5sec"

        for noise_path in esc50_files:
            noise_wav, nsr = torchaudio.load(noise_path)
            if nsr != TARGET_SR:
                noise_wav = torchaudio.transforms.Resample(nsr, TARGET_SR)(noise_wav)
            noisy = add_noise(clean_wav, noise_wav, SNR_DB)
            noise_name = os.path.splitext(os.path.basename(noise_path))[0]
            output_path = os.path.join(subfolder, f"{basename}__{noise_name}.wav")
            sf.write(output_path, noisy.squeeze().numpy(), TARGET_SR)
            entries.append((basename, chunk_type, noise_name))
    except Exception as e:
        entries.append((clean_path, "ERROR", str(e)))
    return entries

# === Run parallel processing ===
with Pool(processes=min(cpu_count(), 8)) as pool:  # Limit to 8 workers for stability
    results = list(tqdm(pool.imap(process_clean_file, clean_chunks), total=len(clean_chunks)))

# === Save CSV ===
flattened = [item for sublist in results for item in sublist]
with open(CSV_PATH, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["clean_file", "chunk_type", "noise_file"])
    writer.writerows(flattened)

print(f"✅ Done! Metadata saved to {CSV_PATH}")
