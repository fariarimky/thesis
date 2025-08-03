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
DIR_TO_SET = {
    "/home/users0/haquefa/data/cv/split/test/clean": "CV_split",
    "/home/users0/haquefa/data/cv/3sec/test/clean_voice": "CV_3sec",
    "/home/users0/haquefa/data/cv/5sec/test/clean_voice": "CV_5sec",
    "/home/users0/haquefa/data/LibriSpeech/split/test/clean": "LS_split",
    "/home/users0/haquefa/data/LibriSpeech/3sec/test/clean_voice": "LS_3sec",
    "/home/users0/haquefa/data/LibriSpeech/5sec/test/clean_voice": "LS_5sec"
}
CSV_PATH = "/home/users0/haquefa/data/silence_report_revised.csv"
AMP_THRESHOLD_MAX = 1e-3
AMP_THRESHOLD_MEAN = 1e-4
ENERGY_VAR_THRESH = 1e-6
ZCR_THRESH = 0.12
FRAME_MS = 30

# ===== Feature extractors =====
def framewise_energy(waveform, frame_len, hop_len):
    frames = waveform.unfold(1, frame_len, hop_len)
    return frames.pow(2).mean(dim=2).squeeze()

def zero_crossing_rate(waveform, frame_len, hop_len):
    frames = waveform.unfold(1, frame_len, hop_len)
    signs = torch.sign(frames)
    zc = (signs[:, :, 1:] - signs[:, :, :-1]).abs().sum(dim=2) / 2
    return zc.float().mean().item()

# ===== Classification logic =====
def classify_audio(wav, sr):
    max_amp = wav.abs().max().item()
    mean_amp = wav.abs().mean().item()

    if max_amp >= AMP_THRESHOLD_MAX or mean_amp >= AMP_THRESHOLD_MEAN:
        return max_amp, mean_amp, "normal"

    frame_len = int(sr * FRAME_MS / 1000)
    hop_len = frame_len // 2

    energy = framewise_energy(wav, frame_len, hop_len)
    energy_var = energy.var().item()
    zcr = zero_crossing_rate(wav, frame_len, hop_len)

    if energy_var < ENERGY_VAR_THRESH and zcr > ZCR_THRESH:
        return max_amp, mean_amp, "white_noise"
    elif energy_var >= ENERGY_VAR_THRESH:
        return max_amp, mean_amp, "low_energy_speech"
    else:
        return max_amp, mean_amp, "silent"

# ===== Silence checker =====
def check_silence(file_path, root_dir):
    try:
        wav, sr = torchaudio.load(file_path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)

        max_amp, mean_amp, label = classify_audio(wav, sr)

        return {
            "set": DIR_TO_SET[root_dir],
            "directory": os.path.basename(root_dir),
            "filename": os.path.relpath(file_path, root_dir),
            "max_amplitude": max_amp,
            "mean_amplitude": mean_amp,
            "label": label,
            "error": ""
        }

    except Exception as e:
        return {
            "set": DIR_TO_SET[root_dir],
            "directory": os.path.basename(root_dir),
            "filename": os.path.relpath(file_path, root_dir),
            "max_amplitude": -1,
            "mean_amplitude": -1,
            "label": "error",
            "error": str(e)
        }

# ===== Runner =====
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
        fieldnames = ["set", "directory", "filename", "max_amplitude", "mean_amplitude", "label", "error"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"✅ Done. Report saved to: {csv_path}")

if __name__ == "__main__":
    detect_silent_files_parallel(AUDIO_DIRS, CSV_PATH)
