import torchaudio
import torch
import numpy as np
import os
from tqdm import tqdm
import csv
from multiprocessing import Pool, cpu_count
from functools import partial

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
CSV_PATH = "/home/users0/haquefa/data/silence_report_revised_parallel.csv"
VAD_THRESHOLD = 0.5
FRAME_MS = 30
ENERGY_VAR_THRESH = 1e-6
ZCR_MEAN_THRESH = 0.15

# === Load Silero VAD model once globally
model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad', trust_repo=True)
get_speech_timestamps = utils[0]

def fallback_zcr_energy(waveform, sr):
    frame_len = int(sr * (FRAME_MS / 1000))
    hop_len = frame_len // 2

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    frames = waveform.unfold(1, frame_len, hop_len)
    energy = frames.pow(2).mean(dim=2).squeeze()
    energy_var = energy.var().item()

    signs = torch.sign(frames)
    zcr = (signs[:, :, 1:] - signs[:, :, :-1]).abs().sum(dim=2) / 2
    zcr_mean = zcr.float().mean().item()

    return energy_var, zcr_mean

def detect_voice_and_features(file_path, set_name):
    try:
        waveform, sr = torchaudio.load(file_path)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
            waveform = resampler(waveform)
            sr = 16000

        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        speech_segments = get_speech_timestamps(waveform, model, sampling_rate=16000)
        total_speech_samples = sum([seg['end'] - seg['start'] for seg in speech_segments])
        speech_ratio = total_speech_samples / waveform.shape[1]

        energy_var, zcr_mean = fallback_zcr_energy(waveform, sr)
        max_amp = waveform.abs().max().item()
        mean_amp = waveform.abs().mean().item()

        if speech_ratio > VAD_THRESHOLD:
            label = "speech (Silero VAD)"
        elif energy_var > ENERGY_VAR_THRESH and zcr_mean < ZCR_MEAN_THRESH:
            label = "speech (ZCR+energy)"
        else:
            label = "no speech"

        return {
            "filename": os.path.basename(file_path),
            "set": set_name,
            "speech_ratio": speech_ratio,
            "energy_variance": energy_var,
            "zcr_mean": zcr_mean,
            "max_amplitude": max_amp,
            "mean_amplitude": mean_amp,
            "label": label
        }

    except Exception as e:
        return {
            "filename": os.path.basename(file_path),
            "set": set_name,
            "speech_ratio": -1,
            "energy_variance": -1,
            "zcr_mean": -1,
            "max_amplitude": -1,
            "mean_amplitude": -1,
            "label": "error: " + str(e)
        }

def collect_files_with_sets(audio_dirs):
    file_set_pairs = []
    for audio_dir in audio_dirs:
        set_name = DIR_TO_SET[audio_dir]
        for fname in os.listdir(audio_dir):
            if fname.endswith(".wav"):
                full_path = os.path.join(audio_dir, fname)
                file_set_pairs.append((full_path, set_name))
    return file_set_pairs

def main():
    file_set_pairs = collect_files_with_sets(AUDIO_DIRS)
    print(f"🧠 Checking {len(file_set_pairs)} files across {len(AUDIO_DIRS)} sets...")

    with Pool(cpu_count()) as pool:
        results = list(tqdm(pool.starmap(detect_voice_and_features, file_set_pairs), total=len(file_set_pairs)))

    with open(CSV_PATH, "w", newline="") as f:
        fieldnames = ["filename", "set", "speech_ratio", "energy_variance", "zcr_mean",
                      "max_amplitude", "mean_amplitude", "label"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"✅ Done. Report saved to {CSV_PATH}")

if __name__ == "__main__":
    main()
#this worked better