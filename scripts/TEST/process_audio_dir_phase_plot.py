#!/usr/bin/env python3
import os
import shutil
import csv
import torch
import torchaudio
import numpy as np
from scipy.io.wavfile import read as wav_read, write as wav_write
import argparse
import glob
from tqdm import tqdm
import soundfile as sf
import traceback
import matplotlib.pyplot as plt
from pesq import pesq
from pystoi import stoi


# ====== HELPER: CLEAR OUTPUT DIRECTORY ======
def clear_output_dir(output_dir):
    """Remove all contents of output directory if it exists."""
    if os.path.exists(output_dir):
        print(f"Clearing output directory: {output_dir}")
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)


# ====== METRICS FUNCTIONS ======
def calculate_snr(clean, processed):
    """Calculate Signal-to-Noise Ratio (SNR) in dB."""
    noise = clean - processed
    snr = 10 * np.log10(np.sum(clean**2) / (np.sum(noise**2) + 1e-8))
    return snr

def calculate_pesq(clean, processed, sr=16000):
    """Calculate PESQ (Perceptual Evaluation of Speech Quality)."""
    clean = np.clip(clean, -1, 1)
    processed = np.clip(processed, -1, 1)
    min_len = min(len(clean), len(processed))
    clean = clean[:min_len]
    processed = processed[:min_len]
    pesq_score = pesq(sr, clean, processed, 'wb')
    return pesq_score

def calculate_stoi(clean, processed, sr=16000):
    """Calculate STOI (Short-Time Objective Intelligibility)."""
    min_len = min(len(clean), len(processed))
    clean = clean[:min_len]
    processed = processed[:min_len]
    stoi_score = stoi(clean, processed, sr, extended=False)
    return stoi_score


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


def load_audio_as_numpy(path, target_sr=None):
    """Load any audio file, resample if needed, return (audio, sr) as numpy float32."""
    try:
        waveform, sr = torchaudio.load(path)
    except:
        try:
            waveform, sr = sf.read(path)
            waveform = torch.tensor(waveform, dtype=torch.float32)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
        except:
            sr, waveform = wav_read(path)
            waveform = torch.tensor(waveform, dtype=torch.float32)
            if waveform.dim() == 1:
                waveform = waveform.unsqueeze(0)
    # Convert to mono
    if waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    waveform = waveform.squeeze().numpy()
    if target_sr is not None and sr != target_sr:
        waveform = torch.from_numpy(waveform).float().unsqueeze(0)
        waveform = torchaudio.functional.resample(waveform, sr, target_sr)
        waveform = waveform.squeeze().numpy()
        sr = target_sr
    return waveform, sr


def compute_spectrogram(audio, sr, n_fft=1024, hop_length=256):
    spec = torchaudio.transforms.Spectrogram(n_fft=n_fft, hop_length=hop_length, power=2)(
        torch.from_numpy(audio).float().unsqueeze(0)
    )
    spec_db = 10 * torch.log10(spec + 1e-10)
    bin_width = sr / n_fft
    spec_db = spec_db - 10 * np.log10(bin_width)
    return spec_db.squeeze().numpy()


def plot_comparison(original_path, noisy_path, denoised_path, output_image_path, sr=16000):
    orig, _ = load_audio_as_numpy(original_path, sr)
    noisy, _ = load_audio_as_numpy(noisy_path, sr)
    denoised, _ = load_audio_as_numpy(denoised_path, sr)

    min_len = min(len(orig), len(noisy), len(denoised))
    orig = orig[:min_len]
    noisy = noisy[:min_len]
    denoised = denoised[:min_len]
    diff = noisy - denoised

    # Metrics
    snr_noisy = calculate_snr(orig, noisy)
    snr_denoised = calculate_snr(orig, denoised)
    pesq_score = calculate_pesq(orig, denoised, sr)
    stoi_score = calculate_stoi(orig, denoised, sr)

    metrics_text = (f"SNR (Noisy vs Clean): {snr_noisy:.2f} dB\n"
                    f"SNR (Denoised vs Clean): {snr_denoised:.2f} dB\n"
                    f"PESQ (Denoised): {pesq_score:.2f}\n"
                    f"STOI (Denoised): {stoi_score:.3f}")

    spec_orig = compute_spectrogram(orig, sr)
    spec_noisy = compute_spectrogram(noisy, sr)
    spec_denoised = compute_spectrogram(denoised, sr)
    spec_diff = compute_spectrogram(diff, sr)

    time = np.linspace(0, min_len / sr, min_len)
    spec_time = np.linspace(0, min_len / sr, spec_orig.shape[1])
    freq = np.linspace(0, sr / 2, spec_orig.shape[0])

    fig, axes = plt.subplots(2, 4, figsize=(16, 9))
    fig.suptitle(f"Comparison: {os.path.basename(original_path)}", fontsize=14, y=0.98)
    #fig.text(0.5, 0.94, metrics_text, ha='center', fontsize=10,
    #         bbox=dict(facecolor='white', alpha=0.8, edgecolor='gray'))

    # Waveforms
    axes[0,0].plot(time, orig, color='b', linewidth=0.5)
    axes[0,0].set_title("Original")
    axes[0,0].set_ylabel("Amplitude")
    axes[0,0].set_xlabel("Time (s)")
    axes[0,0].grid(True, alpha=0.3)

    axes[0,1].plot(time, noisy, color='orange', linewidth=0.5)
    axes[0,1].set_title("Noisy Input")
    axes[0,1].set_xlabel("Time (s)")
    axes[0,1].grid(True, alpha=0.3)

    axes[0,2].plot(time, denoised, color='green', linewidth=0.5)
    axes[0,2].set_title("Denoised Output")
    axes[0,2].set_xlabel("Time (s)")
    axes[0,2].grid(True, alpha=0.3)

    axes[0,3].plot(time, diff, color='red', linewidth=0.5)
    axes[0,3].set_title("Difference (Noisy - Denoised)")
    axes[0,3].set_xlabel("Time (s)")
    axes[0,3].grid(True, alpha=0.3)

    # Spectrograms with plasma colormap (purple to yellow)
    cmap = 'plasma'
    im1 = axes[1,0].imshow(spec_orig, aspect='auto', origin='lower', cmap=cmap,
                           vmin=-100, vmax=0,
                           extent=[spec_time[0], spec_time[-1], freq[0], freq[-1]])
    axes[1,0].set_title("Original Spectrogram")
    axes[1,0].set_ylabel("Frequency (Hz)")
    axes[1,0].set_xlabel("Time (s)")
    plt.colorbar(im1, ax=axes[1,0], label="dBFS/Hz")

    im2 = axes[1,1].imshow(spec_noisy, aspect='auto', origin='lower', cmap=cmap,
                           vmin=-100, vmax=0,
                           extent=[spec_time[0], spec_time[-1], freq[0], freq[-1]])
    axes[1,1].set_title("Noisy Spectrogram")
    axes[1,1].set_xlabel("Time (s)")
    plt.colorbar(im2, ax=axes[1,1], label="dBFS/Hz")

    im3 = axes[1,2].imshow(spec_denoised, aspect='auto', origin='lower', cmap=cmap,
                           vmin=-100, vmax=0,
                           extent=[spec_time[0], spec_time[-1], freq[0], freq[-1]])
    axes[1,2].set_title("Denoised Spectrogram")
    axes[1,2].set_xlabel("Time (s)")
    plt.colorbar(im3, ax=axes[1,2], label="dBFS/Hz")

    im4 = axes[1,3].imshow(spec_diff, aspect='auto', origin='lower', cmap=cmap,
                           vmin=-100, vmax=0,
                           extent=[spec_time[0], spec_time[-1], freq[0], freq[-1]])
    axes[1,3].set_title("Difference Spectrogram")
    axes[1,3].set_xlabel("Time (s)")
    plt.colorbar(im4, ax=axes[1,3], label="dBFS/Hz")

    #plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.tight_layout()
    plt.savefig(output_image_path, dpi=150)
    plt.close()
    print(f"  Plot saved: {output_image_path}")


def find_original_file(noisy_filename, original_dir):
    import re
    base = os.path.basename(noisy_filename)
    base_no_ext = os.path.splitext(base)[0]
    parts = base_no_ext.split('_')
    emotion_parts = []
    for p in parts[1:]:
        if p.isupper() or p.startswith('20') or p in ['RAFA', 'VoIP', 'Bottom', 'voiceChat', 'Omnidirectional']:
            break
        emotion_parts.append(p)
    if not emotion_parts:
        match = re.search(r'(_\d|_RAFA|_VoIP)', base_no_ext)
        if match:
            emotion = base_no_ext[:match.start()]
        else:
            emotion = base_no_ext
        emotion = emotion.split('_', 1)[-1] if '_' in emotion else emotion
    else:
        emotion = '_'.join(emotion_parts)
    candidate = os.path.join(original_dir, emotion + '.wav')
    if os.path.exists(candidate):
        return candidate
    candidate2 = os.path.join(original_dir, emotion)
    if os.path.exists(candidate2):
        return candidate2
    return None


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


def process_single_audio_file(input_wav_path, output_dir, config, device, model,
                              plot=False, original_dir=None, plot_dir=None):
    filename = os.path.basename(input_wav_path)
    file_base = os.path.splitext(filename)[0]
    file_output_dir = os.path.join(output_dir, file_base)
    os.makedirs(file_output_dir, exist_ok=True)

    # We'll return metrics only if original_dir is provided and matching file exists
    metrics = None

    try:
        print(f"Processing {filename}...")
        audio = load_and_preprocess_audio(input_wav_path, config['SAMPLE_RATE'])
        total_samples = len(audio)
        print(f"  Loaded audio length: {total_samples} samples")

        chunk_samples = config['CHUNK_SAMPLES']
        hop_samples = chunk_samples // 4  # 75% overlap

        window = torch.hann_window(chunk_samples, device=device, dtype=torch.float32)

        starts = list(range(0, total_samples, hop_samples))

        output_accum = np.zeros(total_samples + chunk_samples, dtype=np.float32)
        weight_accum = np.zeros(total_samples + chunk_samples, dtype=np.float32)

        for i, start in enumerate(tqdm(starts, desc="  Chunks", leave=False)):
            end = min(start + chunk_samples, total_samples)
            chunk = audio[start:end]
            if len(chunk) < chunk_samples:
                chunk = np.pad(chunk, (0, chunk_samples - len(chunk)), mode='constant')

            chunk_tensor = torch.from_numpy(chunk).float().to(device) * window

            mel_input, phase, orig_frames = stft_mel_phase(
                chunk_tensor.cpu().numpy(),
                config['SAMPLE_RATE'], config['N_FFT'],
                config['HOP_LENGTH'], config['N_MELS'], device
            )

            current_len = mel_input.size(-1)
            if current_len > config['FIXED_LENGTH']:
                mel_input = mel_input[:, :, :config['FIXED_LENGTH']]
                phase = phase[:, :, :config['FIXED_LENGTH']]
                orig_frames = config['FIXED_LENGTH']
            elif current_len < config['FIXED_LENGTH']:
                pad_mel = torch.zeros(1, config['N_MELS'],
                                      config['FIXED_LENGTH'] - current_len,
                                      device=device, dtype=mel_input.dtype)
                mel_input = torch.cat([mel_input, pad_mel], dim=-1)
                pad_phase = torch.zeros(1, phase.shape[1],
                                        config['FIXED_LENGTH'] - current_len,
                                        device=device, dtype=phase.dtype)
                phase = torch.cat([phase, pad_phase], dim=-1)

            mel_input = mel_input.unsqueeze(1)
            with torch.no_grad():
                enhanced_mel = model(mel_input)
            enhanced_mel = enhanced_mel.squeeze(1)

            recon = mel_to_wav_with_phase(
                enhanced_mel, phase, orig_frames,
                config['SAMPLE_RATE'], config['N_FFT'],
                config['HOP_LENGTH'], config['N_MELS'], device
            )
            if recon.size(0) < chunk_samples:
                recon = torch.nn.functional.pad(recon, (0, chunk_samples - recon.size(0)))
            else:
                recon = recon[:chunk_samples]

            recon = recon * window

            output_accum[start:start + chunk_samples] += recon.cpu().numpy()
            weight_accum[start:start + chunk_samples] += window.cpu().numpy()

        valid_len = total_samples
        weight_accum = weight_accum[:valid_len]
        weight_accum = np.maximum(weight_accum, 1e-8)
        combined = output_accum[:valid_len] / weight_accum
        combined = np.clip(combined, -1.0, 1.0)

        output_path = os.path.join(file_output_dir, f"{file_base}_enhanced.wav")
        wav_write(output_path, config['SAMPLE_RATE'], combined.astype(np.float32))
        print(f"  Saved to {output_path}")

        # Compute metrics if original_dir provided
        if original_dir:
            original_path = find_original_file(input_wav_path, original_dir)
            if original_path is not None:
                # Load original, noisy (input), and denoised
                orig, _ = load_audio_as_numpy(original_path, config['SAMPLE_RATE'])
                noisy_audio, _ = load_audio_as_numpy(input_wav_path, config['SAMPLE_RATE'])
                den_audio, _ = load_audio_as_numpy(output_path, config['SAMPLE_RATE'])
                # Trim to shortest
                min_len = min(len(orig), len(noisy_audio), len(den_audio))
                orig = orig[:min_len]
                noisy_audio = noisy_audio[:min_len]
                den_audio = den_audio[:min_len]
                # Calculate metrics
                snr_noisy = calculate_snr(orig, noisy_audio)
                snr_den = calculate_snr(orig, den_audio)
                pesq_noisy = calculate_pesq(orig, noisy_audio, config['SAMPLE_RATE'])
                pesq_den = calculate_pesq(orig, den_audio, config['SAMPLE_RATE'])
                stoi_noisy = calculate_stoi(orig, noisy_audio, config['SAMPLE_RATE'])
                stoi_den = calculate_stoi(orig, den_audio, config['SAMPLE_RATE'])
                delta_pesq = pesq_den - pesq_noisy
                delta_stoi = stoi_den - stoi_noisy
                metrics = {
                    'filename': filename,
                    'snr_noisy': snr_noisy,
                    'snr_denoised': snr_den,
                    'pesq_noisy': pesq_noisy,
                    'pesq_denoised': pesq_den,
                    'delta_pesq': delta_pesq,
                    'stoi_noisy': stoi_noisy,
                    'stoi_denoised': stoi_den,
                    'delta_stoi': delta_stoi
                }
                print(f"  Metrics: SNR noisy={snr_noisy:.2f}, SNR denoised={snr_den:.2f}")
                print(f"           PESQ: noisy={pesq_noisy:.2f} -> denoised={pesq_den:.2f} (Δ={delta_pesq:+.2f})")
                print(f"           STOI: noisy={stoi_noisy:.3f} -> denoised={stoi_den:.3f} (Δ={delta_stoi:+.3f})")
            else:
                print(f"  Warning: Could not find original file for {filename}, metrics not computed")

        # Plotting if requested
        if plot and original_dir:
            if original_path is None:
                original_path = find_original_file(input_wav_path, original_dir)
            if original_path is None:
                print(f"  Warning: Cannot generate plot, original file not found for {filename}")
            else:
                save_plot_dir = plot_dir if plot_dir else file_output_dir
                os.makedirs(save_plot_dir, exist_ok=True)
                plot_filename = f"{file_base}_comparison.png"
                plot_path = os.path.join(save_plot_dir, plot_filename)
                plot_comparison(original_path, input_wav_path, output_path, plot_path, sr=config['SAMPLE_RATE'])

        return {'filename': filename, 'success': True, 'output_path': output_path, 'metrics': metrics}

    except Exception as e:
        print(f"  FAILED: {e}")
        traceback.print_exc()
        return {'filename': filename, 'success': False, 'error': str(e), 'metrics': None}


def process_audio_directory(input_dir, output_dir, mode, dataset_type,
                            plot=False, original_dir=None, plot_dir=None):
    # Clear output directory every time
    clear_output_dir(output_dir)

    config = load_config(mode, dataset_type)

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
        result = process_single_audio_file(wav_file, output_dir, config, device, model,
                                           plot=plot, original_dir=original_dir, plot_dir=plot_dir)
        results.append(result)

    # Write metrics to CSV if original_dir was provided
    if original_dir:
        csv_path = os.path.join(output_dir, "metrics.csv")
        with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['filename', 'snr_noisy', 'snr_denoised',
                          'pesq_noisy', 'pesq_denoised', 'delta_pesq',
                          'stoi_noisy', 'stoi_denoised', 'delta_stoi']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for res in results:
                if res['success'] and res['metrics'] is not None:
                    writer.writerow(res['metrics'])
        print(f"Metrics saved to {csv_path}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", help="Directory with noisy WAV files")
    parser.add_argument("output_dir", help="Output directory for denoised audio")
    parser.add_argument("--mode", "-m", choices=['3sec', '5sec', 'split'], required=True)
    parser.add_argument("--dataset", "-d", choices=['LS', 'CV'], required=True)
    parser.add_argument("--model", help="Override model path from config")
    parser.add_argument("--plot", action="store_true", help="Generate comparison plots")
    parser.add_argument("--original_dir", help="Directory containing original clean audio files (required for metrics and plotting)")
    parser.add_argument("--plot_dir", help="Directory to save plots (default: inside each file's subfolder)")
    args = parser.parse_args()

    if args.model:
        from config import CONFIGS
        CONFIGS[f"{args.mode}_{args.dataset}"]['MODEL_PATH'] = args.model

    # original_dir is now required for metrics (CSV) and optionally for plots
    if args.plot and args.original_dir is None:
        parser.error("--plot requires --original_dir to be specified")

    results = process_audio_directory(args.input_dir, args.output_dir, args.mode, args.dataset,
                                      plot=args.plot, original_dir=args.original_dir, plot_dir=args.plot_dir)
    success_count = sum(1 for r in results if r['success'])
    print(f"Processed {success_count}/{len(results)} files successfully")


if __name__ == "__main__":
    main()