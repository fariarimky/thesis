import os
import torchaudio
import torch
import pandas as pd
from tqdm import tqdm
from scipy.spatial.distance import cosine

# === Paths ===
BASE_DIR = "/home/users0/haquefa"
CLEAN_DIR = os.path.join(BASE_DIR, "data/LibriSpeech/split/test/clean")
NOISY_DIR = os.path.join(BASE_DIR, "data/LibriSpeech/split/test/noisy")
ESC50_DIR = os.path.join(BASE_DIR, "data/ESC-50-master/audio")
ESC50_META = os.path.join(BASE_DIR, "data/ESC-50-master/meta/esc50.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "data/LibriSpeech/split/test/noisy_metadata_estimated.csv")

SAMPLE_RATE = 16000
CHUNK_SAMPLES = SAMPLE_RATE * 3

# === Load ESC-50 metadata
esc_df = pd.read_csv(ESC50_META)
esc_meta = dict(zip(esc_df["filename"], esc_df["category"]))

# === Load all ESC-50 waveforms (resampled)
esc_sounds = {}
for path in tqdm(os.listdir(ESC50_DIR), desc="Loading ESC-50"):
    if not path.endswith(".wav"):
        continue
    full_path = os.path.join(ESC50_DIR, path)
    try:
        wav, sr = torchaudio.load(full_path)
        wav = wav.mean(dim=0)
        if sr != SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
        if wav.shape[0] >= CHUNK_SAMPLES:
            esc_sounds[path] = wav[:CHUNK_SAMPLES]
    except Exception as e:
        print(f"Failed loading {path}: {e}")

# === Compare clean and noisy to estimate SNR and noise identity
results = []

for fname in tqdm(os.listdir(NOISY_DIR), desc="Analyzing"):
    if not fname.endswith(".wav"):
        continue

    noisy_path = os.path.join(NOISY_DIR, fname)
    clean_path = os.path.join(CLEAN_DIR, fname)
    if not os.path.exists(clean_path):
        continue

    try:
        noisy, _ = torchaudio.load(noisy_path)
        clean, _ = torchaudio.load(clean_path)
        noisy = noisy.mean(dim=0)
        clean = clean.mean(dim=0)
        noisy = noisy[:CHUNK_SAMPLES]
        clean = clean[:CHUNK_SAMPLES]
        noise = noisy - clean

        signal_power = torch.mean(clean ** 2).item()
        noise_power = torch.mean((noise) ** 2).item()
        snr = 10 * torch.log10(torch.tensor(signal_power / (noise_power + 1e-7))).item()

        # Compare to ESC-50
        best_match = None
        best_score = float("inf")

        for esc_name, esc_wave in esc_sounds.items():
            score = cosine(noise.numpy(), esc_wave.numpy())
            if score < best_score:
                best_score = score
                best_match = esc_name

        category = esc_meta.get(best_match, "unknown")
        results.append({
            "dataset": "LS",
            "noisy_file": fname,
            "esc50_file": best_match,
            "esc50_category": category,
            "estimated_snr_db": round(snr, 2),
            "similarity_score": round(best_score, 4)
        })

    except Exception as e:
        print(f"Error processing {fname}: {e}")

# === Save to CSV
df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False)
print(f"Saved to: {OUTPUT_CSV}")
