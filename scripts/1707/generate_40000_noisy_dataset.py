import os
import random
import argparse
import torchaudio
import torch
import csv
from tqdm import tqdm

SAMPLE_RATE = 16000
EPS = 1e-7

def load_audio(path, target_sr=16000):
    wav, sr = torchaudio.load(path)
    if sr != target_sr:
        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(wav)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)  # Convert to mono
    return wav

def snr_scale(clean, noise, snr_db):
    clean_power = torch.norm(clean)
    noise_power = torch.norm(noise)
    scale = (clean_power / (10 ** (snr_db / 20))) / (noise_power + EPS)
    return scale

def repeat_noise_to_length(noise, target_len):
    if noise.shape[1] >= target_len:
        return noise[:, :target_len]
    reps = int(torch.ceil(torch.tensor(target_len / noise.shape[1])).item())
    return noise.repeat(1, reps)[:, :target_len]

def generate_noisy(clean, noise, snr_db):
    noise = repeat_noise_to_length(noise, clean.shape[1])
    scale = snr_scale(clean, noise, snr_db)
    noisy = clean + scale * noise
    return torch.clamp(noisy, -1.0, 1.0)

def main(clean_dir, noise_dir, out_dir, snr_values, total_base_count, metadata_csv):
    os.makedirs(out_dir, exist_ok=True)
    clean_files = sorted([f for f in os.listdir(clean_dir) if f.lower().endswith(('.wav', '.mp3'))])
    noise_files = sorted([f for f in os.listdir(noise_dir) if f.lower().endswith(('.wav', '.mp3'))])

    clean_files = clean_files[:10]
    assert len(clean_files) == 10, "Expected exactly 10 clean speech files"
    assert len(noise_files) >= 2000, "Expected at least 2000 noise files"

    clean_paths = [os.path.join(clean_dir, f) for f in clean_files]
    noise_paths = [os.path.join(noise_dir, f) for f in noise_files]

    metadata = []
    per_clean = total_base_count // len(clean_paths)  # e.g., 2000 per clean

    idx = 0
    for clean_idx, clean_path in enumerate(clean_paths):
        clean_wav = load_audio(clean_path).to("cpu")

        for i in range(per_clean):
            noise_path = random.choice(noise_paths)
            noise_wav = load_audio(noise_path).to("cpu")

            for snr_db in snr_values:
                noisy = generate_noisy(clean_wav, noise_wav, snr_db)
                output_filename = f"noisy_{idx:06d}_snr{snr_db}dB.wav"
                output_path = os.path.join(out_dir, output_filename)
                torchaudio.save(output_path, noisy, SAMPLE_RATE)

                metadata.append({
                    "noisy_file": output_path,
                    "clean_file": clean_path,
                    "noise_file": noise_path,
                    "snr_db": snr_db
                })

            idx += 1  # Each index represents a base (clean+noise) pair

    with open(metadata_csv, "w", newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["noisy_file", "clean_file", "noise_file", "snr_db"])
        writer.writeheader()
        writer.writerows(metadata)

    print(f"✅ Generated {idx * len(snr_values)} noisy files (each pair × {len(snr_values)} SNRs)")
    print(f"📄 Metadata saved to: {metadata_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean_dir", type=str, required=True, help="Directory with exactly 10 clean WAV/MP3s")
    parser.add_argument("--noise_dir", type=str, required=True, help="Directory with 2000+ noise WAV/MP3s")
    parser.add_argument("--out_dir", type=str, required=True, help="Output dir for 40,000 noisy WAVs")
    parser.add_argument("--snr_list", nargs="+", type=float, default=[-5, -10], help="SNRs to apply (default: -5 -10)")
    parser.add_argument("--total_base_count", type=int, default=20000, help="Number of base (clean+noise) pairs")
    parser.add_argument("--metadata_csv", type=str, default="noisy_metadata.csv", help="Path to save metadata CSV")

    args = parser.parse_args()

    main(
        clean_dir=args.clean_dir,
        noise_dir=args.noise_dir,
        out_dir=args.out_dir,
        snr_values=args.snr_list,
        total_base_count=args.total_base_count,
        metadata_csv=args.metadata_csv
    )
