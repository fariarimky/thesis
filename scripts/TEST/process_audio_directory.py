#!/usr/bin/env python3
import os
import torch
import torchaudio
import numpy as np
from scipy.io.wavfile import read as wav_read, write as wav_write
import argparse
import glob
from tqdm import tqdm
import json
import soundfile as sf


# ====== CONFIG LOADING ======
def load_config(mode, dataset_type):
    """Load configuration based on mode and dataset type"""
    from config import CONFIGS

    config_key = f"{mode}_{dataset_type}"

    if config_key not in CONFIGS:
        raise ValueError(f"Invalid configuration: {config_key}. Available: {list(CONFIGS.keys())}")

    return CONFIGS[config_key]


# ====== MODEL SETUP ======
def load_model(model_path, device):
    """Load the pre-trained generator model"""
    from model import Generator

    model = Generator()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["G"])
    model = model.to(device).float()
    model.eval()
    return model


# ====== AUDIO PROCESSING ======
def load_and_preprocess_audio(input_path, sample_rate):
    """Load audio file with robust error handling"""
    try:
        waveform, orig_sr = torchaudio.load(input_path)
    except:
        try:
            waveform, orig_sr = sf.read(input_path)
            waveform = torch.tensor(waveform, dtype=torch.float32)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
        except:
            orig_sr, waveform = wav_read(input_path)
            waveform = torch.tensor(waveform, dtype=torch.float32)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)

    # Convert to mono
    if waveform.dim() > 1 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if needed
    if orig_sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, orig_sr, sample_rate)

    return waveform.squeeze().numpy()


def compute_mel_spectrogram(audio_chunk, sample_rate, n_fft, hop_length, n_mels, device):
    """Compute mel spectrogram matching your training pipeline"""
    # Convert to tensor
    audio_tensor = torch.tensor(audio_chunk, dtype=torch.float32).to(device)
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0)

    # Create mel transform
    mel_fn = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=1.0
    ).to(device)

    # Compute mel spectrogram
    mel = mel_fn(audio_tensor)

    # Apply the EXACT same preprocessing as your training
    # From your working scripts: log10 compression and scaling
    mel = torch.log10(mel + 1e-7) * 10

    # Normalize: (mel + 80.0) / 105.0 (from your inference scripts)
    mel = (mel + 80.0) / 105.0

    return mel  # [1, 80, T]


def vocode_mel_to_wav(mel_spectrogram, sample_rate, n_fft, hop_length, n_mels, device):
    """Convert mel spectrogram back to waveform using Griffin-Lim"""
    # Denormalize: reverse the normalization
    mel_denorm = mel_spectrogram * 105.0 - 80.0

    # Reverse log compression: 10^(mel/10)
    mel_denorm = 10 ** (mel_denorm / 10.0)
    mel_denorm = torch.clamp(mel_denorm, min=1e-7)

    # Create vocoder transforms
    mel_inv = torchaudio.transforms.InverseMelScale(
        n_stft=n_fft // 2 + 1,
        n_mels=n_mels,
        sample_rate=sample_rate
    )

    griffin_lim = torchaudio.transforms.GriffinLim(
        n_fft=n_fft,
        hop_length=hop_length,
        power=1.0,
        n_iter=60
    )

    # Convert mel → spectrogram → waveform
    spec = mel_inv(mel_denorm)
    waveform = griffin_lim(spec)

    return waveform.squeeze()


# ====== SINGLE FILE PROCESSING ======
def process_single_audio_file(input_wav_path, output_dir, config, device, model):
    """Process a single audio file"""
    filename = os.path.basename(input_wav_path)
    file_base = os.path.splitext(filename)[0]
    file_output_dir = os.path.join(output_dir, file_base)
    os.makedirs(file_output_dir, exist_ok=True)

    try:
        # Load audio
        audio = load_and_preprocess_audio(input_wav_path, config['SAMPLE_RATE'])

        # Split into chunks
        chunk_samples = config['CHUNK_SAMPLES']
        total_samples = len(audio)
        chunks = []
        for start in range(0, total_samples, chunk_samples):
            end = min(start + chunk_samples, total_samples)
            chunk = audio[start:end]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode='constant')
            chunks.append(chunk)

        enhanced_chunks = []

        for i, chunk in enumerate(chunks):
            # Compute mel spectrogram
            mel_input = compute_mel_spectrogram(
                chunk, config['SAMPLE_RATE'], config['N_FFT'],
                config['HOP_LENGTH'], config['N_MELS'], device
            )

            # Ensure proper length
            current_length = mel_input.size(-1)
            if current_length > config['FIXED_LENGTH']:
                mel_input = mel_input[:, :, :config['FIXED_LENGTH']]
            elif current_length < config['FIXED_LENGTH']:
                padding = torch.zeros(1, config['N_MELS'], config['FIXED_LENGTH'] - current_length,
                                      device=device, dtype=mel_input.dtype)
                mel_input = torch.cat([mel_input, padding], dim=-1)

            # Add channel dimension for model: [1, 1, 80, T]
            mel_input = mel_input.unsqueeze(1)

            # Enhance using model
            with torch.no_grad():
                enhanced_mel = model(mel_input)

            # Remove channel dimension and denormalize
            enhanced_mel = enhanced_mel.squeeze(1)  # [1, 80, T]

            # Convert back to waveform
            enhanced_waveform = vocode_mel_to_wav(
                enhanced_mel, config['SAMPLE_RATE'],
                config['N_FFT'], config['HOP_LENGTH'], config['N_MELS'], device
            )

            enhanced_chunks.append(enhanced_waveform.numpy())

        # Combine chunks
        combined_enhanced = np.concatenate(enhanced_chunks)
        combined_enhanced_path = os.path.join(file_output_dir, f"{file_base}_enhanced.wav")
        wav_write(combined_enhanced_path, config['SAMPLE_RATE'], combined_enhanced.astype(np.float32))

        return {
            'filename': filename,
            'success': True,
            'output_path': combined_enhanced_path
        }

    except Exception as e:
        return {
            'filename': filename,
            'success': False,
            'error': str(e)
        }


# ====== MAIN PROCESSING FUNCTION ======
def process_audio_directory(input_dir, output_dir, mode, dataset_type):
    """Process all WAV files in a directory"""
    config = load_config(mode, dataset_type)
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(config['MODEL_PATH'], device)

    wav_files = glob.glob(os.path.join(input_dir, "*.wav"))

    results = []
    for wav_file in tqdm(wav_files, desc="Processing files"):
        result = process_single_audio_file(wav_file, output_dir, config, device, model)
        results.append(result)

    return results


def main():
    parser = argparse.ArgumentParser(description="Process directory of noisy audio files")
    parser.add_argument("input_dir", help="Directory containing input WAV files")
    parser.add_argument("output_dir", help="Directory to save output files")
    parser.add_argument("--mode", "-m", choices=['3sec', '5sec', 'split'],
                        required=True, help="Processing mode: 3sec, 5sec, or split")
    parser.add_argument("--dataset", "-d", choices=['LS', 'CV'],
                        required=True, help="Dataset type: LS (LibriSpeech) or CV (Common Voice)")
    parser.add_argument("--model", help="Override model path from config")

    args = parser.parse_args()

    results = process_audio_directory(
        args.input_dir, args.output_dir, args.mode, args.dataset
    )

    print(f"Processed {len([r for r in results if r['success']])}/{len(results)} files successfully")


if __name__ == "__main__":
    main()