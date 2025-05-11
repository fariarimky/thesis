import os
import glob
import random
import csv
import torch
import torchaudio
import multiprocessing
from pydub import AudioSegment
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# Config
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
MP3_DIR = "/home/users0/haquefa/data/LibriSpeech"
CLEAN_DIR = "/home/users0/haquefa/data/LibriSpeech/wav/clean"
NOISY_DIR = "/home/users0/haquefa/data/LibriSpeech/wav/noisy"
SAMPLE_RATE = 16000
SNR_RANGE = (5, 15)

# Force CPU for all torch ops
device = torch.device("cpu")

os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(NOISY_DIR, exist_ok=True)
ESC_NOISE_PATHS = glob.glob(os.path.join(ESC50_DIR, "*.wav"))

def mp3_to_wav_tensor(mp3_path):
    audio = AudioSegment.from_mp3(mp3_path)
    audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1)
    wav_tensor = torch.tensor(audio.get_array_of_samples(), dtype=torch.float32) / 32768.0
    return wav_tensor.unsqueeze(0)

def load_and_resample(filepath, target_sr=SAMPLE_RATE):
    waveform, sr = torchaudio.load(filepath)
    if sr != target_sr:
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
    return waveform

def normalize(waveform):
    return waveform / (waveform.abs().max() + 1e-7)

def mix_at_snr(clean, noise, snr_db):
    if noise.size(1) < clean.size(1):
        noise = noise.repeat(1, (clean.size(1) // noise.size(1)) + 1)
    noise = noise[:, :clean.size(1)]
    clean = normalize(clean)
    noise = normalize(noise)
    clean_rms = torch.sqrt(torch.mean(clean ** 2))
    noise_rms = torch.sqrt(torch.mean(noise ** 2))
    snr_linear = 10 ** (snr_db / 20)
    scale = clean_rms / (noise_rms * snr_linear + 1e-7)
    noisy = clean + scale * noise
    return normalize(noisy)

def save_as_pcm16(waveform, path, sample_rate):
    waveform = torch.clamp(waveform, -1.0, 1.0)
    int_waveform = (waveform * 32767.0).short().float()
    torchaudio.save(path, int_waveform, sample_rate, encoding="PCM_S", bits_per_sample=16)

def process_file(mp3_path_and_snr):
    mp3_path, snr_logger = mp3_path_and_snr
    filename = os.path.splitext(os.path.basename(mp3_path))[0] + ".wav"
    clean_path = os.path.join(CLEAN_DIR, filename)
    noisy_path = os.path.join(NOISY_DIR, filename)
    if os.path.exists(clean_path) and os.path.exists(noisy_path):
        return
    try:
        clean = mp3_to_wav_tensor(mp3_path)
        save_as_pcm16(clean, clean_path, SAMPLE_RATE)
        noise_path = random.choice(ESC_NOISE_PATHS)
        noise = load_and_resample(noise_path).mean(dim=0, keepdim=True)
        snr_db = random.uniform(*SNR_RANGE)
        noisy = mix_at_snr(clean, noise, snr_db)
        save_as_pcm16(noisy, noisy_path, SAMPLE_RATE)
        snr_logger.append((filename, round(snr_db, 2)))
        print(f"✓ {filename} (SNR: {snr_db:.1f} dB)")
    except Exception as e:
        print(f"✗ Error processing {mp3_path}: {e}")

def main():
    mp3_files = glob.glob(os.path.join(MP3_DIR, "**/*.mp3"), recursive=True)
    print(f"Found {len(mp3_files)} MP3 files.")
    manager = multiprocessing.Manager()
    snr_logger = manager.list()
    num_workers = min(64, cpu_count())
    with Pool(num_workers) as pool:
        for _ in tqdm(pool.imap_unordered(process_file, [(mp3, snr_logger) for mp3 in mp3_files]),
                      total=len(mp3_files), desc="Processing MP3s"):
            pass
    log_path = os.path.join(NOISY_DIR, "snr_log.csv")
    with open(log_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "snr_db"])
        writer.writerows(snr_logger)
    print(f"\n✅ Saved SNR log to: {log_path}")

if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main()
