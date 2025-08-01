import os
import csv
import torchaudio
import torch
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm

# ===== CONFIG =====
AUDIO_DIRS = [
    "/home/users0/haquefa/data/cv/split/test/clean",
    "/home/users0/haquefa/data/cv/3sec/test/clean_voice",
    "/home/users0/haquefa/data/cv/5sec/test/clean_voice",
    "/home/users0/haquefa/data/LibriSpeech/split/test/clean",
    "/home/users0/haquefa/data/LibriSpeech/3sec/test/clean_voice",
    "/home/users0/haquefa/data/LibriSpeech/5sec/test/clean_voice"
]
CSV_PATH = "/home/users0/haquefa/data/silence_report.csv"  # 🔁 Output path
AMP_THRESHOLD_MAX = 1e-3
AMP_THRESHOLD_MEAN = 1e-4

def check_silence(file_path, root_dir, max_thresh=AMP_THRESHOLD_MAX, mean_thresh=AMP_THRESHOLD_MEAN):
    try:
        wav, sr = torchaudio.load(file_path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)

        max_amp = wav.abs().max().item()
        mean_amp = wav.abs().mean().item()
        is_silent = max_amp < max_thresh or mean_amp < mean_thresh

        return {
            "directory": os.path.basename(root_dir),
            "filename": os.path.relpath(file_path, root_dir),
            "max_amplitude": max_amp,
            "mean_amplitude": mean_amp,
            "is_silent": is_silent,
            "error": ""
        }

    except Exception as e:
        return {
            "directory": os.path.basename(root_dir),
            "filename": os.path.relpath(file_path, root_dir),
            "max_amplitude": -1,
            "mean_amplitude": -1,
            "is_silent": False,
            "error": str(e)
        }

def detect_silent_files_parallel(audio_dirs, csv_path):
    file_root_pairs = []
    for dir_path in audio_dirs:
        for fname in sorted(os.listdir(dir_path)):
            if fname.endswith(".wav"):
                file_root_pairs.append((os.path.join(dir_path, fname), dir_path))

    print(f"🧠 Checking {len(file_root_pairs)} WAV files across {len(audio_dirs)} directories...")

    with Pool(cpu_count()) as pool:
        results = list(tqdm(pool.starmap(partial(check_silence), file_root_pairs), total=len(file_root_pairs)))

    with open(csv_path, 'w', newline='') as f:
        fieldnames = ["directory", "filename", "max_amplitude", "mean_amplitude", "is_silent", "error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"✅ Done. Report saved to: {csv_path}")

if __name__ == "__main__":
    detect_silent_files_parallel(AUDIO_DIRS, CSV_PATH)
