#!/usr/bin/env python3
import os
import glob
import random
import torch
import torchaudio
import numpy as np
from torchaudio.functional import resample
from torch.cuda.amp import autocast
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
import time

# ======= CONFIG =======
SAMPLE_RATE = 16000
CHUNK_SEC = 3  # 3-second chunks
CHUNK_SAMPLES = CHUNK_SEC * SAMPLE_RATE
SNR_RANGE = (5, 15)
NUM_WORKERS = 8  # CPU threads for I/O
GPU_BATCH_SIZE = 32  # Chunks processed per GPU batch

# Paths
MP3_DIR = "/home/users0/haquefa/data/cv/en/clips"
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
OUTPUT_DIR = "/home/users0/haquefa/data/cv"

# Create output directories
os.makedirs(f"{OUTPUT_DIR}/wavs/clean", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/wavs/noisy", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/mels/clean", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/mels/noisy", exist_ok=True)

# ======= GPU INIT =======
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.backends.cudnn.benchmark = True  # Enable CuDNN optimizations


# ======= PRELOAD NOISES ON GPU =======
@torch.no_grad()
def load_noises():
    """Load all ESC-50 noises directly to GPU memory"""
    noises = []
    for wav_path in glob.glob(f"{ESC50_DIR}/audio/*.wav"):
        try:
            wav, sr = torchaudio.load(wav_path)
            if sr != SAMPLE_RATE:
                wav = resample(wav, sr, SAMPLE_RATE)
            noises.append(wav.mean(dim=0).to(device))  # Mono on GPU
        except Exception as e:
            print(f"Error loading {wav_path}: {e}")
    return noises


print("Loading ESC-50 noises to GPU...")
ESC_NOISES = load_noises()
print(f"Loaded {len(ESC_NOISES)} noise samples on {device}")

# ======= GPU MEL SPECTROGRAM =======
mel_fn = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=1024,
    hop_length=256,
    n_mels=80,
    power=1.0
).to(device)


@torch.no_grad()
def compute_mel(wav):
    """GPU-accelerated Mel computation with autocast"""
    with autocast():
        mel = torch.log10(mel_fn(wav) + 1e-7) * 10  # Power to dB
        return (mel - mel.min()) / (mel.max() - mel.min() + 1e-7)  # Normalized 0-1


# ======= BATCHED GPU PROCESSING =======
def process_batch(batch_mp3_paths):
    try:
        # 1. Load all MP3s in batch (CPU)
        clean_batch = []
        valid_paths = []
        for mp3_path in batch_mp3_paths:
            try:
                wav, sr = torchaudio.load(mp3_path, format="mp3")
                if sr != SAMPLE_RATE:
                    wav = resample(wav, sr, SAMPLE_RATE)
                clean_batch.append(wav.mean(dim=0))  # Mono
                valid_paths.append(mp3_path)
            except Exception as e:
                print(f"⚠️ Failed {mp3_path}: {e}")

        if not clean_batch:
            return []

        # 2. Process on GPU
        with torch.no_grad():
            # Pad and stack
            max_len = max(w.shape[0] for w in clean_batch)
            clean_stack = torch.stack([
                torch.nn.functional.pad(w, (0, max_len - w.shape[0]))
                for w in clean_batch
            ]).to(device)

            # Generate noise
            noise_stack = torch.stack([
                random.choice(ESC_NOISES)[:max_len].to(device)
                for _ in range(len(clean_batch))
            ])

            # Mix at random SNR
            snr = torch.FloatTensor(len(clean_batch)).uniform_(*SNR_RANGE).to(device)
            clean_pwr = torch.mean(clean_stack ** 2, dim=1)
            noise_pwr = torch.mean(noise_stack ** 2, dim=1)
            scale = torch.sqrt(clean_pwr / (10 ** (snr / 10))) / torch.sqrt(noise_pwr + 1e-7)
            noisy_stack = torch.clamp(clean_stack + scale[:, None] * noise_stack, -0.99, 0.99)

            # Compute Mels
            clean_mels = compute_mel(clean_stack.unsqueeze(1))
            noisy_mels = compute_mel(noisy_stack.unsqueeze(1))

            # Move back to CPU for saving
            clean_stack = clean_stack.cpu()
            noisy_stack = noisy_stack.cpu()
            clean_mels = clean_mels.cpu()
            noisy_mels = noisy_mels.cpu()

        # 3. Save all results
        results = []
        for i, mp3_path in enumerate(valid_paths):
            base_name = os.path.splitext(os.path.basename(mp3_path))[0]
            chunks = (clean_stack[i].shape[0] + CHUNK_SAMPLES - 1) // CHUNK_SAMPLES

            for j in range(chunks):
                start = j * CHUNK_SAMPLES
                end = start + CHUNK_SAMPLES

                # Save waveforms
                chunk_name = f"{base_name}_{j}"
                torchaudio.save(
                    f"{OUTPUT_DIR}/wavs/clean/{chunk_name}.wav",
                    clean_stack[i, start:end].unsqueeze(0),
                    SAMPLE_RATE,
                    encoding="PCM_S",
                    bits_per_sample=16
                )
                torchaudio.save(
                    f"{OUTPUT_DIR}/wavs/noisy/{chunk_name}.wav",
                    noisy_stack[i, start:end].unsqueeze(0),
                    SAMPLE_RATE,
                    encoding="PCM_S",
                    bits_per_sample=16
                )

                # Save Mels
                mel_start = start // 256  # Hop_length=256
                mel_end = mel_start + (CHUNK_SAMPLES // 256)
                torch.save(
                    clean_mels[i, :, mel_start:mel_end],
                    f"{OUTPUT_DIR}/mels/clean/{chunk_name}.pt"
                )
                torch.save(
                    noisy_mels[i, :, mel_start:mel_end],
                    f"{OUTPUT_DIR}/mels/noisy/{chunk_name}.pt"
                )

            results.append(f"✅ {base_name} ({chunks} chunks)")

        return results

    except Exception as e:
        print(f"⚠️ Batch failed: {e}")
        return [f"❌ {mp3_path}: Batch error" for mp3_path in batch_mp3_paths]


# ======= MAIN EXECUTION =======
def main():
    mp3_files = glob.glob(f"{MP3_DIR}/*.mp3")
    random.shuffle(mp3_files)
    print(f"Found {len(mp3_files)} MP3 files | GPU: {torch.cuda.get_device_name(0)}")

    # Process in batches
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        batches = [mp3_files[i:i + GPU_BATCH_SIZE] for i in range(0, len(mp3_files), GPU_BATCH_SIZE)]

        with tqdm(total=len(batches)) as pbar:
            for batch_results in executor.map(process_batch, batches):
                for result in batch_results:
                    pbar.write(result)
                pbar.update(1)


if __name__ == "__main__":
    torch.set_num_threads(1)
    start_time = time.time()
    main()
    print(f"\nProcessing completed in {(time.time() - start_time) / 3600:.2f} hours")