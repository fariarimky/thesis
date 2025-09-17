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
    """Load audio file with robust error handling and resample to target sample rate"""
    try:
        # Try torchaudio first
        waveform, orig_sr = torchaudio.load(input_path)
        print(f"Loaded with torchaudio: {input_path}, SR: {orig_sr}")
    except Exception as e:
        print(f"Torchaudio failed for {input_path}: {e}. Trying soundfile...")
        try:
            # Fall back to soundfile
            waveform, orig_sr = sf.read(input_path)
            waveform = torch.tensor(waveform, dtype=torch.float32)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)  # Add channel dimension
            print(f"Loaded with soundfile: {input_path}, SR: {orig_sr}")
        except Exception as sf_error:
            print(f"Soundfile also failed for {input_path}: {sf_error}. Trying scipy...")
            try:
                # Fall back to scipy
                orig_sr, waveform = wav_read(input_path)
                waveform = torch.tensor(waveform, dtype=torch.float32)
                if waveform.dim() == 1:
                    waveform = waveform.unsqueeze(0)  # Add channel dimension
                print(f"Loaded with scipy: {input_path}, SR: {orig_sr}")
            except Exception as scipy_error:
                raise RuntimeError(f"All audio loading methods failed for {input_path}: {scipy_error}")

    # Convert to mono if stereo
    if waveform.dim() > 1 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample if needed
    if orig_sr != sample_rate:
        print(f"Resampling from {orig_sr}Hz to {sample_rate}Hz")
        waveform = torchaudio.functional.resample(waveform, orig_sr, sample_rate)

    return waveform.squeeze().numpy()


def validate_audio_file(file_path):
    """Check if audio file is valid and readable"""
    try:
        # Try to actually load a small portion
        try:
            test_waveform, test_sr = torchaudio.load(file_path, num_frames=1000)
            return True
        except:
            try:
                test_sr, test_data = wav_read(file_path)
                if len(test_data) > 0:
                    return True
            except:
                try:
                    test_data, test_sr = sf.read(file_path, frames=1000)
                    return True
                except:
                    return False
    except:
        return False

    return True


def split_audio_fixed(audio, chunk_samples):
    """Split audio into fixed-length chunks"""
    total_samples = len(audio)
    chunks = []
    chunk_indices = []

    for start in range(0, total_samples, chunk_samples):
        end = min(start + chunk_samples, total_samples)
        chunk = audio[start:end]

        # Pad if necessary to maintain consistent length
        if len(chunk) < chunk_samples:
            chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode='constant')

        chunks.append(chunk)
        chunk_indices.append((start, end))

    return chunks, chunk_indices

def compute_mel_spectrogram(audio_chunk, sample_rate, n_fft, hop_length, n_mels, device):
    """Compute mel spectrogram from audio chunk"""
    mel_fn = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        power=1.0
    ).to(device)

    # Convert numpy array to tensor and move to device
    audio_tensor = torch.tensor(audio_chunk, dtype=torch.float32).to(device)

    # Add batch dimension if needed
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0)

    # Compute mel spectrogram
    mel = mel_fn(audio_tensor)

    # Apply log compression (same as your training preprocessing)
    mel = torch.log10(mel + 1e-7) * 10

    # Normalize like in your preprocessing: (mel + 80.0) / 105.0
    mel = (mel + 80.0) / 105.0

    return mel  # [1, 80, T]


def vocode_mel_to_wav(mel_spectrogram, sample_rate, n_fft, hop_length, n_mels, device):
    """Convert mel spectrogram back to waveform using Griffin-Lim"""
    # Ensure mel spectrogram is on CPU for vocoding
    mel_spectrogram = mel_spectrogram.cpu()

    # Denormalize: reverse the normalization applied during preprocessing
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
        # First validate the file
        if not validate_audio_file(input_wav_path):
            raise RuntimeError(f"Invalid or corrupted audio file: {input_wav_path}")

        # Load and preprocess input audio
        print(f"Loading {filename}...")
        audio = load_and_preprocess_audio(input_wav_path, config['SAMPLE_RATE'])

        if len(audio) == 0:
            raise RuntimeError(f"Empty audio file: {input_wav_path}")

        print(f"Audio length: {len(audio) / config['SAMPLE_RATE']:.2f}s")

        # Split into chunks based on mode
        audio_chunks, chunk_indices = split_audio_fixed(audio, config['CHUNK_SAMPLES'])

        enhanced_chunks = []
        noisy_chunks = []

        print(f"Processing {len(audio_chunks)} chunks...")
        # Process each chunk
        for i, (chunk, (start, end)) in enumerate(zip(audio_chunks, chunk_indices)):
            # Save noisy chunk
            noisy_chunk_path = os.path.join(file_output_dir, f"noisy_chunk_{i:03d}.wav")
            wav_write(noisy_chunk_path, config['SAMPLE_RATE'], chunk.astype(np.float32))
            noisy_chunks.append(chunk)

            # Compute mel spectrogram
            mel_input = compute_mel_spectrogram(
                chunk, config['SAMPLE_RATE'], config['N_FFT'],
                config['HOP_LENGTH'], config['N_MELS'], device
            )

            # Ensure proper length for model input
            current_length = mel_input.size(-1)
            if current_length > config['FIXED_LENGTH']:
                mel_input = mel_input[:, :, :config['FIXED_LENGTH']]
            elif current_length < config['FIXED_LENGTH']:
                # Pad if too short (this should match your training)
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
            enhanced_mel = enhanced_mel * 105.0 - 80.0  # Denormalize

            # Convert back to waveform
            enhanced_waveform = vocode_mel_to_wav(
                enhanced_mel, config['SAMPLE_RATE'],
                config['N_FFT'], config['HOP_LENGTH'], config['N_MELS'], device
            )

            # Trim padding if this was the last chunk
            enhanced_waveform_np = enhanced_waveform.numpy()
            original_length = end - start
            if i == len(audio_chunks) - 1 and len(chunk) > original_length:
                enhanced_waveform_np = enhanced_waveform_np[:original_length]

            # Save enhanced chunk
            enhanced_chunk_path = os.path.join(file_output_dir, f"enhanced_chunk_{i:03d}.wav")
            wav_write(enhanced_chunk_path, config['SAMPLE_RATE'], enhanced_waveform_np.astype(np.float32))
            enhanced_chunks.append(enhanced_waveform_np)

            # Debug: Check if audio is not silent
            if np.max(np.abs(enhanced_waveform_np)) < 1e-6:
                print(f"⚠️  Warning: Enhanced chunk {i} appears to be silent")

        # Combine chunks back into full audio
        combined_noisy = np.concatenate(noisy_chunks)
        combined_noisy_path = os.path.join(file_output_dir, f"{file_base}_noisy.wav")
        wav_write(combined_noisy_path, config['SAMPLE_RATE'], combined_noisy.astype(np.float32))

        combined_enhanced = np.concatenate(enhanced_chunks)
        combined_enhanced_path = os.path.join(file_output_dir, f"{file_base}_enhanced.wav")
        wav_write(combined_enhanced_path, config['SAMPLE_RATE'], combined_enhanced.astype(np.float32))

        # Check if enhanced audio is not silent
        if np.max(np.abs(combined_enhanced)) < 1e-6:
            print(f"❌ ERROR: Enhanced audio is completely silent!")

        # Return processing info
        return {
            'filename': filename,
            'success': True,
            'num_chunks': len(audio_chunks),
            'output_directory': file_output_dir,
            'noisy_output': combined_noisy_path,
            'enhanced_output': combined_enhanced_path,
            'max_amplitude': float(np.max(np.abs(combined_enhanced)))
        }

    except Exception as e:
        error_msg = f"Error processing {filename}: {str(e)}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return {
            'filename': filename,
            'success': False,
            'error': error_msg,
            'output_directory': file_output_dir
        }


# ====== DIRECTORY PROCESSING ======
def process_audio_directory(input_dir, output_dir, mode, dataset_type):
    """Process all WAV files in a directory"""
    # Load configuration
    config = load_config(mode, dataset_type)

    os.makedirs(output_dir, exist_ok=True)

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    print(f"Loading {dataset_type} model for {mode} mode...")
    model = load_model(config['MODEL_PATH'], device)

    # Find all WAV files in input directory
    wav_files = glob.glob(os.path.join(input_dir, "*.wav"))
    if not wav_files:
        raise FileNotFoundError(f"No WAV files found in directory: {input_dir}")

    print(f"Found {len(wav_files)} WAV files to process")

    # First validate all files
    print("Validating audio files...")
    valid_files = []
    for wav_file in wav_files:
        if validate_audio_file(wav_file):
            valid_files.append(wav_file)
        else:
            print(f"⚠️  Skipping invalid file: {wav_file}")

    if not valid_files:
        raise RuntimeError("No valid WAV files found to process")

    print(f"Proceeding with {len(valid_files)} valid files")

    # Process each file
    results = []
    for wav_file in tqdm(valid_files, desc="Processing files"):
        result = process_single_audio_file(wav_file, output_dir, config, device, model)
        results.append(result)

        if not result['success']:
            print(f"❌ Failed to process {wav_file}: {result['error']}")
        elif 'max_amplitude' in result and result['max_amplitude'] < 1e-6:
            print(f"❌ Enhanced audio is silent for {wav_file}")

    # Save processing summary
    summary_path = os.path.join(output_dir, "processing_summary.json")
    with open(summary_path, 'w') as f:
        json.dump({
            'mode': mode,
            'dataset_type': dataset_type,
            'config': config,
            'processed_files': results,
            'success_count': sum(1 for r in results if r['success']),
            'total_files': len(results),
            'valid_files_count': len(valid_files),
            'invalid_files_count': len(wav_files) - len(valid_files)
        }, f, indent=2)

    # Print summary
    success_count = sum(1 for r in results if r['success'])
    silent_count = sum(1 for r in results if r.get('success', False) and r.get('max_amplitude', 1) < 1e-6)

    print(f"\n{'=' * 50}")
    print(f"PROCESSING COMPLETE!")
    print(f"{'=' * 50}")
    print(f"Successfully processed: {success_count}/{len(results)} files")
    print(f"Silent enhanced audio: {silent_count}/{success_count} files")
    print(f"Valid files found: {len(valid_files)}/{len(wav_files)}")
    print(f"Results saved to: {output_dir}")
    print(f"Summary saved to: {summary_path}")

    return results


# ====== COMMAND LINE INTERFACE ======
def main():
    parser = argparse.ArgumentParser(description="Process directory of noisy audio files with configurable modes")
    parser.add_argument("input_dir", help="Directory containing input WAV files")
    parser.add_argument("output_dir", help="Directory to save output files")
    parser.add_argument("--mode", "-m", choices=['3sec', '5sec', 'split'],
                        required=True, help="Processing mode: 3sec, 5sec, or split")
    parser.add_argument("--dataset", "-d", choices=['LS', 'CV'],
                        required=True, help="Dataset type: LS (LibriSpeech) or CV (Common Voice)")
    parser.add_argument("--model", help="Override model path from config")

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