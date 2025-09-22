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
    """Load audio file matching the preprocessing pipeline"""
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

    # Convert to mono (same as the preprocessing: .mean(dim=0))
    if waveform.dim() > 1 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if needed
    if orig_sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, orig_freq=orig_sr, new_freq=sample_rate)

    return waveform.squeeze().numpy()


def compute_mel_spectrogram_exact(audio_chunk, sample_rate, n_fft, hop_length, n_mels, device):
    """EXACT same mel computation as the preprocessing scripts"""
    # Use proper tensor creation
    audio_tensor = torch.from_numpy(audio_chunk.astype(np.float32)).to(device)
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0)  # [1, samples]

    # Create the EXACT same mel transform as the preprocessing
    mel_fn = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=1.0
    ).to(device)

    # EXACT same computation as the preprocessing:
    mel = mel_fn(audio_tensor)  # [1, n_mels, time_frames]
    mel = torch.log10(mel + 1e-7) * 10

    # Convert to float32 (the training uses .float() in dataset)
    mel = mel.float()

    return mel  # [1, 80, T]


def prepare_model_input(mel, fixed_length, device):
    """Prepare mel for model input exactly like the dataset.py"""
    # Normalize exactly like the dataset.py: (mel + 80.0) / 105.0
    mel_normalized = (mel + 80.0) / 105.0

    # Handle length exactly like the dataset.py
    current_length = mel_normalized.size(-1)
    if current_length > fixed_length:
        mel_normalized = mel_normalized[:, :, :fixed_length]
    elif current_length < fixed_length:
        # Pad with zeros (the dataset just crops, but we need consistent size)
        padding = torch.zeros(1, 80, fixed_length - current_length,
                              device=device, dtype=mel_normalized.dtype)
        mel_normalized = torch.cat([mel_normalized, padding], dim=-1)

    # Add channel dimension: [1, 1, 80, T] to match the inference scripts
    mel_normalized = mel_normalized.unsqueeze(1)

    return mel_normalized


def vocode_mel_to_wav_exact(mel_spectrogram, sample_rate, n_fft, hop_length, n_mels, device):
    """Convert mel back to waveform with proper numerical stability"""
    # Move to CPU for vocoding
    mel_spectrogram = mel_spectrogram.cpu()

    # CRITICAL FIX: Clamp mel values to reasonable range before exponential
    # the training data likely has mel values between -80 and +80
    mel_denorm = torch.clamp(mel_spectrogram, min=-80.0, max=80.0)

    # Reverse the exact preprocessing: torch.log10(mel + 1e-7) * 10
    # This becomes: 10^(mel/10) - 1e-7
    mel_denorm = 10 ** (mel_denorm / 10.0) - 1e-7

    # Clamp to prevent negative values
    mel_denorm = torch.clamp(mel_denorm, min=1e-10)

    # Use the EXACT same vocoder as the scripts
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

    # Normalize the waveform to prevent extreme amplitudes
    max_amp = torch.max(torch.abs(waveform))
    if max_amp > 1.0:
        waveform = waveform / max_amp

    return waveform.squeeze()


# ====== SINGLE FILE PROCESSING ======
def process_single_audio_file(input_wav_path, output_dir, config, device, model):
    """Process a single audio file using EXACT same pipeline as the working scripts"""
    filename = os.path.basename(input_wav_path)
    file_base = os.path.splitext(filename)[0]
    file_output_dir = os.path.join(output_dir, file_base)
    os.makedirs(file_output_dir, exist_ok=True)

    try:
        # Load audio
        audio = load_and_preprocess_audio(input_wav_path, config['SAMPLE_RATE'])
        print(f"Audio loaded: {len(audio)} samples, max amplitude: {np.max(np.abs(audio)):.6f}")

        # Split into chunks exactly like the preprocessing
        chunk_samples = config['CHUNK_SAMPLES']
        total_samples = len(audio)
        chunks = []

        for start in range(0, total_samples, chunk_samples):
            end = min(start + chunk_samples, total_samples)
            chunk = audio[start:end]
            if len(chunk) < chunk_samples:
                # Pad with zeros like the preprocessing
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode='constant')
            chunks.append(chunk)

        enhanced_chunks = []
        print(f"Processing {len(chunks)} chunks for {filename}...")

        for i, chunk in enumerate(chunks):
            if i % 50 == 0:  # Print progress every 50 chunks
                print(f"  Processing chunk {i + 1}/{len(chunks)}...")

            # Compute mel EXACTLY like the preprocessing
            mel_input = compute_mel_spectrogram_exact(
                chunk, config['SAMPLE_RATE'], config['N_FFT'],
                config['HOP_LENGTH'], config['N_MELS'], device
            )

            # Prepare for model EXACTLY like the dataset
            mel_prepared = prepare_model_input(mel_input, config['FIXED_LENGTH'], device)

            # Enhance using model (same as the inference scripts)
            with torch.no_grad():
                enhanced_mel_normalized = model(mel_prepared)

            # Denormalize output exactly like the inference scripts
            enhanced_mel = enhanced_mel_normalized * 105.0 - 80.0
            enhanced_mel = enhanced_mel.squeeze(1)  # Remove channel dim: [1, 80, T]

            # Convert back to waveform using EXACT same vocoder
            enhanced_waveform = vocode_mel_to_wav_exact(
                enhanced_mel, config['SAMPLE_RATE'],
                config['N_FFT'], config['HOP_LENGTH'], config['N_MELS'], device
            )

            # Remove padding from last chunk if needed
            enhanced_waveform_np = enhanced_waveform.numpy()
            original_chunk_length = len(chunks[i]) if i == len(chunks) - 1 else chunk_samples
            if len(enhanced_waveform_np) > original_chunk_length:
                enhanced_waveform_np = enhanced_waveform_np[:original_chunk_length]

            enhanced_chunks.append(enhanced_waveform_np)

        # Combine chunks
        combined_enhanced = np.concatenate(enhanced_chunks)

        # Final normalization to ensure reasonable amplitude
        max_amp = np.max(np.abs(combined_enhanced))
        if max_amp > 1.0:
            combined_enhanced = combined_enhanced / max_amp
            print(f"Normalized final audio by factor {max_amp:.2f}")

        combined_enhanced_path = os.path.join(output_dir, f"{file_base}_enhanced.wav")

        # Save as float32 WAV
        wav_write(combined_enhanced_path, config['SAMPLE_RATE'], combined_enhanced.astype(np.float32))

        # Verify the audio is not silent
        max_amplitude = np.max(np.abs(combined_enhanced))
        print(f"Enhanced audio max amplitude: {max_amplitude:.6f}")

        return {
            'filename': filename,
            'success': True,
            'output_path': combined_enhanced_path,
            'max_amplitude': max_amplitude,
            'num_chunks': len(chunks)
        }

    except Exception as e:
        print(f"Error processing {filename}: {e}")
        import traceback
        traceback.print_exc()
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
    print(f"Using device: {device}")

    print(f"Loading model from: {config['MODEL_PATH']}")
    model = load_model(config['MODEL_PATH'], device)

    wav_files = glob.glob(os.path.join(input_dir, "*.wav"))
    print(f"Found {len(wav_files)} WAV files")

    results = []
    for wav_file in tqdm(wav_files, desc="Processing files"):
        result = process_single_audio_file(wav_file, output_dir, config, device, model)
        results.append(result)

        if result['success']:
            amp = result['max_amplitude']
            status = "✓" if amp > 0.001 else "⚠️ (LOW VOLUME)"
            print(f"{status} {result['filename']} - amplitude: {amp:.6f}")
        else:
            print(f"✗ {result['filename']} - ERROR: {result['error']}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Process directory of noisy audio files")
    parser.add_argument("input_dir", help="Directory containing input WAV files")
    parser.add_argument("output_dir", help="Directory to save output files")
    parser.add_argument("--mode", "-m", choices=['3sec', '5sec', 'split'],
                        required=True, help="Processing mode: 3sec, 5sec, or split")
    parser.add_argument("--dataset", "-d", choices=['LS', 'CV'],
                        required=True, help="Dataset type: LS (LibriSpeech) or CV (Common Voice)")

    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        raise FileNotFoundError(f"Input directory not found: {args.input_dir}")

    # Process the directory
    results = process_audio_directory(
        args.input_dir, args.output_dir, args.mode, args.dataset
    )

    # Print individual results
    print("\nIndividual file results:")
    for result in results:
        status = "✓" if result['success'] else "✗"
        silent = " (SILENT)" if result.get('success', False) and result.get('max_amplitude', 1) < 1e-6 else ""
        print(f"{status} {result['filename']}{silent}")


if __name__ == "__main__":
    main()