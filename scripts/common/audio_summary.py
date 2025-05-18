#!/usr/bin/env python3
import os
import glob
import torchaudio
import pandas as pd
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# ====== CONFIG ======
AUDIO_DIR = ""
OUTPUT_CSV = ""
CV_AUDIO_DIR = "/home/users0/haquefa/data/cv/en/clips"  # Common Voice audio directory
LS_AUDIO_DIR = "/home/users0/haquefa/data/LibriSpeech/mp3"  # LibriSpeech MP3 directory
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"  # ESC-50 noise dataset

CV_OUTPUT_CSV = "/home/users0/haquefa/data/cv/en/audio_metadata.csv"
LS_OUTPUT_CSV = "/home/users0/haquefa/data/LibriSpeech/audio_metadata.csv"
ESC50_OUTPUT_CSV = "/home/users0/haquefa/data/ESC-50-master/audio_metadata.csv"

SUPPORTED_FORMATS = [".wav", ".mp3"]  # Allowed file extensions
TSV_PATH = "/home/users0/haquefa/data/cv/en/validated.tsv"

def get_mp3_files_from_validated(tsv_path, mp3_dir):
    """Load only validated MP3 file paths from TSV"""
    with open(tsv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()[1:]  # Skip header
    file_names = [line.strip().split("\t")[1] for line in lines if line.strip()]

    valid_paths = []
    for fname in file_names:
        path = os.path.join(mp3_dir, fname)
        if os.path.exists(path):
            valid_paths.append(path)
    return valid_paths

def extract_metadata(path):
    try:
        waveform, sample_rate = torchaudio.load(path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        duration = waveform.shape[1] / sample_rate
        num_channels = waveform.shape[0]
        max_amplitude = waveform.max().item()
        min_amplitude = waveform.min().item()
        mean_amplitude = waveform.mean().item()
        std_amplitude = waveform.std().item()

        return {
            "filename": os.path.basename(path),
            "path": path,
            "format": os.path.splitext(path)[-1],
            "sample_rate": sample_rate,
            "channels": num_channels,
            "duration_sec": duration,
            "max_amplitude": max_amplitude,
            "min_amplitude": min_amplitude,
            "mean_amplitude": mean_amplitude,
            "std_amplitude": std_amplitude
        }
    except Exception as e:
        print(f"Error processing {path}: {e}")
        return None

def getSummary(source):
    print("Scanning audio files...")

    if source == "cv":
        AUDIO_DIR = CV_AUDIO_DIR
        OUTPUT_CSV = CV_OUTPUT_CSV
        audio_files = get_mp3_files_from_validated(TSV_PATH, AUDIO_DIR)
    elif source == "esc50":
        AUDIO_DIR = ESC50_DIR
        OUTPUT_CSV = ESC50_OUTPUT_CSV
        audio_files = [f for ext in SUPPORTED_FORMATS for f in glob.glob(os.path.join(AUDIO_DIR, f"**/*{ext}"), recursive=True)]
    elif source == "ls":
        AUDIO_DIR = LS_AUDIO_DIR
        OUTPUT_CSV = LS_OUTPUT_CSV
        audio_files = [f for ext in SUPPORTED_FORMATS for f in glob.glob(os.path.join(AUDIO_DIR, f"**/*{ext}"), recursive=True)]
    else:
        raise ValueError("Invalid source. Choose from: 'cv', 'esc50', 'ls'")

    # Use multiprocessing for faster metadata extraction
    with Pool(cpu_count()) as pool:
        results = list(tqdm(pool.imap(extract_metadata, audio_files), total=len(audio_files)))

    # Filter out failed cases (None)
    data = [r for r in results if r is not None]

    # Save to CSV
    df = pd.DataFrame(data)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved metadata for {len(df)} audio files to {OUTPUT_CSV}\n")

    # Print statistical summary
    print("===== STATISTICAL SUMMARY =====")
    print(df.describe(include='all'))

if __name__ == "__main__":
    getSummary("ls")  # Change to 'cv', 'esc50', or 'ls' as needed
