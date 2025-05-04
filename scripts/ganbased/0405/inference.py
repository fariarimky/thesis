import os
import torch
import torchaudio
import numpy as np
from tqdm import tqdm
from pathlib import Path
from model import UNetGenerator
from train import extract_features

# Config
CHECKPOINT = "/home/users0/haquefa/thesis/models/checkpoints/controlled/best_generator.pt"
INPUT_DIR = "/home/users0/haquefa/data/cv/links/test/noisy"
OUTPUT_DIR = "/home/users0/haquefa/data/cv/enhanced_controlled"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def apply_spectral_gate(wav, sr=16000, n_fft=1024, hop_length=256, threshold_db=-25):
    stft = torch.stft(wav, n_fft, hop_length=hop_length, return_complex=True)
    mag = torch.abs(stft)
    phase = torch.angle(stft)

    # Estimate noise floor from first 100ms
    noise_frames = int(0.1 * sr / hop_length)
    noise_estimate = torch.mean(mag[..., :noise_frames], dim=-1, keepdim=True)

    # Create mask
    threshold = 10 ** (threshold_db / 20) * noise_estimate
    mask = (mag > threshold).float()

    # Apply mask with smoothing
    mask = torch.nn.functional.avg_pool2d(
        mask.unsqueeze(0), kernel_size=(3, 3), padding=1, stride=1
    ).squeeze(0)

    enhanced = mag * mask * torch.exp(1j * phase)
    return torch.istft(enhanced, n_fft, hop_length=hop_length, length=wav.size(-1))


def enhance_file(model, input_path, output_path):
    try:
        # Load and preprocess
        wav, sr = torchaudio.load(input_path)
        if sr != 16000:
            wav = torchaudio.functional.resample(wav, sr, 16000)
        wav = wav.mean(dim=0, keepdim=True)  # to mono

        # Extract features
        mel = extract_features(wav).unsqueeze(0)  # [1,1,80,T]

        # Enhance
        with torch.no_grad():
            enhanced_mel = model(mel)

        # Convert back to waveform (pseudo-inverse)
        inv_mel = torchaudio.transforms.InverseMelScale(
            n_stft=512, n_mels=80, sample_rate=16000
        ).to(DEVICE)(enhanced_mel.squeeze(0).exp())

        griffin_lim = torchaudio.transforms.GriffinLim(
            n_fft=1024, hop_length=256
        ).to(DEVICE)
        enhanced_wav = griffin_lim(inv_mel)

        # Apply spectral gate
        enhanced_wav = apply_spectral_gate(enhanced_wav)

        # Normalize and save
        enhanced_wav = enhanced_wav / (enhanced_wav.abs().max() + 1e-7)
        torchaudio.save(output_path, enhanced_wav.cpu(), 16000)

    except Exception as e:
        print(f"Error processing {input_path}: {str(e)}")


def main():
    # Load model
    model = UNetGenerator().to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()

    # Process files
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    files = [f for f in os.listdir(INPUT_DIR) if f.endswith('.wav')]

    for file in tqdm(files):
        input_path = os.path.join(INPUT_DIR, file)
        output_path = os.path.join(OUTPUT_DIR, file)
        enhance_file(model, input_path, output_path)


if __name__ == "__main__":
    main()