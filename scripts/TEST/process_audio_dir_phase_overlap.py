#!/usr/bin/env python3
import os
import torch
import torchaudio
import numpy as np
from scipy.io.wavfile import read as wav_read, write as wav_write
import argparse
import glob
from tqdm import tqdm
import soundfile as sf
import traceback


# ====== CONFIG LOADING ======
def load_config(mode, dataset_type):
    from config import CONFIGS
    config_key = f"{mode}_{dataset_type}"
    if config_key not in CONFIGS:
        raise ValueError(f"Invalid configuration: {config_key}. Available: {list(CONFIGS.keys())}")
    return CONFIGS[config_key]


def load_model(model_path, device):
    from model import Generator
    model = Generator()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["G"])
    model = model.to(device).float()
    model.eval()
    return model


def load_and_preprocess_audio(input_path, sample_rate):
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
    if waveform.dim() > 1 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if orig_sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, orig_sr, sample_rate)
    return waveform.squeeze().numpy()


def stft_mel_phase(audio_chunk, sample_rate, n_fft, hop_length, n_mels, device):
    if isinstance(audio_chunk, np.ndarray):
        audio_tensor = torch.tensor(audio_chunk, dtype=torch.float32).to(device)
    else:
        audio_tensor = audio_chunk.to(device)
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0)

    spec_transform = torchaudio.transforms.Spectrogram(
        n_fft=n_fft, hop_length=hop_length, power=None
    ).to(device)
    complex_spec = spec_transform(audio_tensor)
    magnitude = complex_spec.abs()
    phase = complex_spec.angle()

    mel_scale = torchaudio.transforms.MelScale(
        n_mels=n_mels, sample_rate=sample_rate,
        n_stft=n_fft // 2 + 1, f_min=0.0, f_max=sample_rate // 2
    ).to(device)
    mel_mag = mel_scale(magnitude)
    mel_mag = torch.log10(mel_mag + 1e-7) * 10
    mel_mag = (mel_mag + 80.0) / 105.0
    return mel_mag, phase, magnitude.shape[-1]


def mel_to_wav_with_phase(enhanced_mel, original_phase, original_frames,
                          sample_rate, n_fft, hop_length, n_mels, device):
    mel_denorm = enhanced_mel * 105.0 - 80.0
    mel_denorm = 10 ** (mel_denorm / 10.0)
    mel_denorm = torch.clamp(mel_denorm, min=1e-7)

    inv_mel = torchaudio.transforms.InverseMelScale(
        n_stft=n_fft // 2 + 1, n_mels=n_mels, sample_rate=sample_rate
    ).to(device)
    linear_mag = inv_mel(mel_denorm)

    if linear_mag.shape[-1] > original_frames:
        linear_mag = linear_mag[:, :, :original_frames]
    elif linear_mag.shape[-1] < original_frames:
        pad = torch.zeros(1, linear_mag.shape[1],
                          original_frames - linear_mag.shape[-1],
                          device=device, dtype=linear_mag.dtype)
        linear_mag = torch.cat([linear_mag, pad], dim=-1)

    if original_phase.shape[-1] > linear_mag.shape[-1]:
        original_phase = original_phase[:, :, :linear_mag.shape[-1]]
    complex_spec = linear_mag * torch.exp(1j * original_phase)

    istft = torchaudio.transforms.InverseSpectrogram(
        n_fft=n_fft, hop_length=hop_length
    ).to(device)
    expected_length = original_frames * hop_length + n_fft
    waveform = istft(complex_spec, length=expected_length)
    return waveform.squeeze()


def process_single_audio_file(input_wav_path, output_dir, config, device, model):
    filename = os.path.basename(input_wav_path)
    file_base = os.path.splitext(filename)[0]
    file_output_dir = os.path.join(output_dir, file_base)
    os.makedirs(file_output_dir, exist_ok=True)

    try:
        print(f"Processing {filename}...")
        audio = load_and_preprocess_audio(input_wav_path, config['SAMPLE_RATE'])
        total_samples = len(audio)
        print(f"  Loaded audio length: {total_samples} samples")

        chunk_samples = config['CHUNK_SAMPLES']
        hop_samples = chunk_samples // 2   # 50% overlap
        starts = list(range(0, total_samples, hop_samples))

        # Prepare overlapping chunks with their start positions
        chunks_info = []
        for start in starts:
            end = min(start + chunk_samples, total_samples)
            chunk = audio[start:end]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode='constant')
            chunks_info.append((start, end, chunk))
        print(f"  Split into {len(chunks_info)} overlapping chunks")

        enhanced_pieces = []   # list of (start, waveform_array)

        for i, (start, end, chunk) in enumerate(chunks_info):
            print(f"  Processing chunk {i+1}/{len(chunks_info)}...", end=' ')
            # Compute mel and phase
            mel_input, phase, orig_frames = stft_mel_phase(
                chunk, config['SAMPLE_RATE'], config['N_FFT'],
                config['HOP_LENGTH'], config['N_MELS'], device
            )
            # Pad/crop to fixed length
            current_length = mel_input.size(-1)
            if current_length > config['FIXED_LENGTH']:
                mel_input = mel_input[:, :, :config['FIXED_LENGTH']]
                phase = phase[:, :, :config['FIXED_LENGTH']]
                orig_frames = config['FIXED_LENGTH']
            elif current_length < config['FIXED_LENGTH']:
                pad_mel = torch.zeros(1, config['N_MELS'],
                                      config['FIXED_LENGTH'] - current_length,
                                      device=device, dtype=mel_input.dtype)
                mel_input = torch.cat([mel_input, pad_mel], dim=-1)
                pad_phase = torch.zeros(1, phase.shape[1],
                                        config['FIXED_LENGTH'] - current_length,
                                        device=device, dtype=phase.dtype)
                phase = torch.cat([phase, pad_phase], dim=-1)

            mel_input = mel_input.unsqueeze(1)   # [1,1,80,T_fixed]
            with torch.no_grad():
                enhanced_mel = model(mel_input)
            enhanced_mel = enhanced_mel.squeeze(1)

            # Reconstruct waveform
            enhanced_wave = mel_to_wav_with_phase(
                enhanced_mel, phase, orig_frames,
                config['SAMPLE_RATE'], config['N_FFT'],
                config['HOP_LENGTH'], config['N_MELS'], device
            )
            # Trim to actual length (may be less than chunk_samples at last chunk)
            actual_len = min(end, total_samples) - start
            enhanced_wave = enhanced_wave[:actual_len].cpu().numpy()
            enhanced_pieces.append((start, enhanced_wave))
            print("done")

        # Cross‑fade overlapping pieces
        output_len = total_samples
        combined = np.zeros(output_len, dtype=np.float32)
        weights = np.zeros(output_len, dtype=np.float32)

        for start, piece in enhanced_pieces:
            piece_len = len(piece)
            end = start + piece_len
            # Build fade window (linear)
            window = np.ones(piece_len)
            fade_len = min(hop_samples, piece_len // 2)
            if start > 0:
                window[:fade_len] = np.linspace(0, 1, fade_len)
            if end < output_len:
                window[-fade_len:] = np.linspace(1, 0, fade_len)
            combined[start:end] += piece * window
            weights[start:end] += window

        # Normalise and clip
        weights = np.maximum(weights, 1e-8)
        combined = combined / weights
        combined = np.clip(combined, -1.0, 1.0)

        # Save output
        output_path = os.path.join(file_output_dir, f"{file_base}_enhanced.wav")
        wav_write(output_path, config['SAMPLE_RATE'], combined.astype(np.float32))
        print(f"  Saved to {output_path}")
        return {'filename': filename, 'success': True, 'output_path': output_path}

    except Exception as e:
        print(f"  FAILED: {e}")
        traceback.print_exc()
        return {'filename': filename, 'success': False, 'error': str(e)}


def process_audio_directory(input_dir, output_dir, mode, dataset_type):
    config = load_config(mode, dataset_type)
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    try:
        model = load_model(config['MODEL_PATH'], device)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Failed to load model: {e}")
        traceback.print_exc()
        return []

    wav_files = glob.glob(os.path.join(input_dir, "*.wav"))
    print(f"Found {len(wav_files)} WAV files")
    if not wav_files:
        return []

    results = []
    for wav_file in tqdm(wav_files, desc="Processing files"):
        result = process_single_audio_file(wav_file, output_dir, config, device, model)
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--mode", "-m", choices=['3sec', '5sec', 'split'], required=True)
    parser.add_argument("--dataset", "-d", choices=['LS', 'CV'], required=True)
    parser.add_argument("--model", help="Override model path")
    args = parser.parse_args()

    if args.model:
        from config import CONFIGS
        CONFIGS[f"{args.mode}_{args.dataset}"]['MODEL_PATH'] = args.model

    results = process_audio_directory(args.input_dir, args.output_dir, args.mode, args.dataset)
    success_count = sum(1 for r in results if r['success'])
    print(f"Processed {success_count}/{len(results)} files successfully")


if __name__ == "__main__":
    main()