import os
import torch
import torchaudio
import torchaudio.transforms as T
import numpy as np
from tqdm import tqdm
from pesq import pesq
from pystoi import stoi
import csv

from model import Generator  # your uploaded model

# ===== CONFIG =====
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16000
TEST_MODE=True
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80

# ===== MEL + VOCODER =====
mel_transform = T.MelSpectrogram(
    sample_rate=SAMPLE_RATE,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    win_length=N_FFT,
    n_mels=N_MELS,
    power=1.0,
).to(DEVICE)

griffin_lim = T.GriffinLim(
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    win_length=N_FFT,
    power=1.0,
    n_iter=32,
).to(DEVICE)

def wav_to_logmel(wav):
    mel = mel_transform(wav)
    return torch.log(mel + 1e-7)

def logmel_to_wav(logmel):
    """
    Convert [1, 80, T] log-mel spectrogram to waveform using pseudo-inverse mel filter + Griffin-Lim.
    """
    logmel = logmel.squeeze(0).to(DEVICE)         # [80, T]
    mel = torch.exp(logmel) - 1e-7                # [80, T]

    # Build mel filter bank manually
    mel_fb = torchaudio.functional.melscale_fbanks(
        n_freqs=N_FFT // 2 + 1,
        f_min=0.0,
        f_max=SAMPLE_RATE / 2,
        n_mels=N_MELS,
        sample_rate=SAMPLE_RATE,
        norm="slaney",
        mel_scale="htk"
    ).to(DEVICE)  # [80, 513]

    mel_fb_inv = torch.pinverse(mel_fb).T         # [513, 80]
    linear = torch.matmul(mel_fb_inv, mel)        # [513, T]
    linear = torch.clamp(linear, min=0.0)

    linear = linear.unsqueeze(0)                  # [1, 513, T]
    return griffin_lim(linear)



@torch.no_grad()
def denoise_waveform(model, wav, chunk_size=48000, overlap=0.5):
    step = int(chunk_size * (1 - overlap))
    total_len = wav.shape[1]
    enhanced_chunks = []

    for start in range(0, total_len, step):
        end = start + chunk_size
        chunk = wav[:, start:end]
        if chunk.shape[1] < chunk_size:
            chunk = torch.nn.functional.pad(chunk, (0, chunk_size - chunk.shape[1]))

        logmel = wav_to_logmel(chunk.to(DEVICE))       # [1, 80, T]
        logmel = logmel.unsqueeze(0)                   # [1, 1, 80, T]
        enhanced_logmel = model(logmel)                # [1, 1, 80, T]
        enhanced_chunks.append(enhanced_logmel.squeeze(0).cpu())

    full_enhanced_logmel = torch.cat(enhanced_chunks, dim=-1)  # [1, 80, T]
    enhanced_wav = logmel_to_wav(full_enhanced_logmel.to(DEVICE))
    return enhanced_wav.unsqueeze(0).cpu()

def evaluate(clean, enhanced):
    min_len = min(clean.shape[1], enhanced.shape[1])
    clean_np = clean[:, :min_len].squeeze().numpy()
    enh_np = enhanced[:, :min_len].squeeze().numpy()
    pesq_score = pesq(SAMPLE_RATE, clean_np, enh_np, 'nb')
    stoi_score = stoi(clean_np, enh_np, SAMPLE_RATE, extended=False)
    return pesq_score, stoi_score

def process_directory(noisy_dir, clean_dir, output_dir, model_path, csv_path,
                      chunk_size=48000, overlap=0.5):
    os.makedirs(output_dir, exist_ok=True)
    model = Generator().to(DEVICE)

    checkpoint = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["G"] if "G" in checkpoint else checkpoint)
    model.eval()

    wav_files = [f for f in os.listdir(noisy_dir) if f.endswith(".wav")]
    if TEST_MODE: wav_files = wav_files[:10]
    print(f"🧠 Processing {len(wav_files)} files...")

    results = []

    for fname in tqdm(wav_files):
        noisy_path = os.path.join(noisy_dir, fname)
        clean_path = os.path.join(clean_dir, fname)
        out_path = os.path.join(output_dir, fname)

        # Load files
        noisy, sr = torchaudio.load(noisy_path)
        clean, sr2 = torchaudio.load(clean_path)
        if sr != SAMPLE_RATE:
            noisy = torchaudio.functional.resample(noisy, sr, SAMPLE_RATE)
        if sr2 != SAMPLE_RATE:
            clean = torchaudio.functional.resample(clean, sr2, SAMPLE_RATE)
        if noisy.shape[0] > 1:
            noisy = noisy.mean(dim=0, keepdim=True)
        if clean.shape[0] > 1:
            clean = clean.mean(dim=0, keepdim=True)

        # Denoise
        enhanced = denoise_waveform(model, noisy, chunk_size, overlap)
        enhanced = enhanced.squeeze(0)
        torchaudio.save(out_path, enhanced, SAMPLE_RATE)

        # Evaluate
        try:
            pesq_score, stoi_score = evaluate(clean, enhanced)
        except Exception as e:
            pesq_score, stoi_score = -1, -1
            print(f"⚠️ Evaluation failed for {fname}: {e}")

        results.append({
            "filename": fname,
            "pesq": pesq_score,
            "stoi": stoi_score,
        })

    # Save CSV
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "pesq", "stoi"])
        writer.writeheader()
        writer.writerows(results)

    print(f"✅ Done. Enhanced WAVs: {output_dir}")
    print(f"📊 Evaluation results saved to: {csv_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--noisy_dir", required=True, help="Directory of noisy WAVs")
    parser.add_argument("--clean_dir", required=True, help="Directory of clean WAVs (same filenames)")
    parser.add_argument("--output_dir", required=True, help="Where to save denoised WAVs")
    parser.add_argument("--model_path", required=True, help="Path to generator checkpoint")
    parser.add_argument("--csv_path", required=True, help="Where to save PESQ/STOI results")
    parser.add_argument("--chunk_size", type=int, default=48000)
    parser.add_argument("--overlap", type=float, default=0.5)
    args = parser.parse_args()

    process_directory(
        noisy_dir=args.noisy_dir,
        clean_dir=args.clean_dir,
        output_dir=args.output_dir,
        model_path=args.model_path,
        csv_path=args.csv_path,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
