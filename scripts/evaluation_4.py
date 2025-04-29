#!/usr/bin/env python3
import os
import torch
import torchaudio
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
import numpy as np
from pesq import pesq
from pystoi import stoi
import soundfile as sf
from tqdm import tqdm
import json
import warnings
from datetime import datetime
import torch.multiprocessing as mp
import librosa
import matplotlib.pyplot as plt

from scripts.model_enhanced import UNetGenerator

# Suppress warnings
warnings.filterwarnings("ignore")

# Configuration
CONFIG = {
    "model_dir": "/home/users0/haquefa/thesis/models/gan",
    "noisy_dir": "/home/users0/haquefa/data/cv/links/test/noisy",
    "clean_dir": "/home/users0/haquefa/data/cv/links/test/clean",
    "output_dir": "/home/users0/haquefa/data/cv/evaluation_results",
    "sample_rate": 16000,
    "max_length": 16000 * 5,
    "min_duration": 1.0,
    "batch_size": 4,
    "num_workers": 2,
    "num_folds": 10,
    "n_fft": 400,
    "hop_length": 160,
    "n_mels": 80,
    "griffin_lim_iters": 128,
    "mel_fmin": 0.0,
    "mel_fmax": 8000.0,
    "debug_samples": 20
}


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def cleanup():
    dist.destroy_process_group()


class SpeechDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, target_sample_rate=16000, max_length=16000 * 5):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.target_sample_rate = target_sample_rate
        self.max_length = max_length
        noisy_files = set([f for f in os.listdir(noisy_dir) if f.endswith(".wav")])
        clean_files = set([f for f in os.listdir(clean_dir) if f.endswith(".wav")])
        self.valid_files = sorted(list(noisy_files & clean_files))
        if not self.valid_files:
            raise ValueError(f"No matching WAV files found between {noisy_dir} and {clean_dir}")

    def __len__(self):
        return len(self.valid_files)

    def pad_or_truncate(self, waveform):
        if waveform.size(1) > self.max_length:
            return waveform[:, :self.max_length]
        return torch.nn.functional.pad(waveform, (0, max(0, self.max_length - waveform.size(1))))

    def __getitem__(self, idx):
        filename = self.valid_files[idx]
        noisy_path = os.path.join(self.noisy_dir, filename)
        clean_path = os.path.join(self.clean_dir, filename)

        try:
            noisy_waveform, _ = librosa.load(noisy_path, sr=self.target_sample_rate)
            clean_waveform, _ = librosa.load(clean_path, sr=self.target_sample_rate)
            noisy_waveform = torch.from_numpy(noisy_waveform).float().unsqueeze(0)
            clean_waveform = torch.from_numpy(clean_waveform).float().unsqueeze(0)
            noisy_waveform = self.pad_or_truncate(noisy_waveform)
            clean_waveform = self.pad_or_truncate(clean_waveform)
            if torch.max(torch.abs(noisy_waveform)) < 0.001:
                raise ValueError(f"Noisy audio is silent in {filename}")
            if torch.max(torch.abs(clean_waveform)) < 0.001:
                raise ValueError(f"Clean audio is silent in {filename}")
            noisy_waveform = noisy_waveform / (torch.max(torch.abs(noisy_waveform)) + 1e-7)
            clean_waveform = clean_waveform / (torch.max(torch.abs(clean_waveform)) + 1e-7)
            return noisy_waveform.squeeze(0), clean_waveform.squeeze(0), filename
        except Exception as e:
            print(f"Error loading {filename}: {str(e)}")
            dummy = torch.zeros(self.max_length)
            return dummy, dummy, None


class MelProcessor:
    def __init__(self, config, device):
        self.config = config
        self.device = device

        # Forward mel transform with proper scaling
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=config["sample_rate"],
            n_fft=config["n_fft"],
            hop_length=config["hop_length"],
            n_mels=config["n_mels"],
            f_min=max(config["mel_fmin"], 50.0),  # Increased minimum frequency
            f_max=config["mel_fmax"],
            center=True,
            pad_mode="reflect",
            power=1.0  # Use linear scale instead of power
        ).to(self.device)

        # Inverse mel transform compatible with torchaudio 2.1.0
        self.inverse_mel = torchaudio.transforms.InverseMelScale(
            n_stft=config["n_fft"] // 2 + 1,
            n_mels=config["n_mels"],
            sample_rate=config["sample_rate"],
            f_min=max(config["mel_fmin"], 50.0),
            f_max=config["mel_fmax"]
        ).to(self.device)

        # Improved Griffin-Lim parameters
        self.griffin_lim = torchaudio.transforms.GriffinLim(
            n_fft=config["n_fft"],
            hop_length=config["hop_length"],
            n_iter=config["griffin_lim_iters"],
            power=1.0,
            momentum=0.99,
            rand_init=True
        ).to(self.device)

    def audio_to_mel(self, waveform):
        """Convert waveform to mel-spectrogram with proper scaling"""
        mel = self.mel_transform(waveform.unsqueeze(1))
        return torch.log1p(mel)  # More stable than log10

    def mel_to_audio(self, mel, debug_dir=None, filename=None):
        """Convert mel-spectrogram back to audio with stability checks"""
        try:
            batch_size = mel.shape[0]
            audio_outputs = []

            for i in range(batch_size):
                single_mel = mel[i].unsqueeze(0)

                # Convert from log back to linear with stability checks
                single_mel = torch.expm1(single_mel)
                single_mel = torch.clamp(single_mel, min=1e-10, max=1e4)

                # Debug logging
                if debug_dir and filename and i == 0:
                    os.makedirs(debug_dir, exist_ok=True)
                    print(f"\nDebugging sample {filename}")
                    print(f"Input mel shape: {single_mel.shape}")
                    print(
                        f"Input mel stats - min: {single_mel.min().item():.4f}, max: {single_mel.max().item():.4f}, mean: {single_mel.mean().item():.4f}")

                # Convert mel to linear spectrogram with stability checks
                spec = self.inverse_mel(single_mel)
                spec = torch.clamp(spec, min=1e-10, max=1e4)

                if debug_dir and filename and i == 0:
                    print(f"Linear spec shape: {spec.shape}")
                    print(
                        f"Linear spec stats - min: {spec.min().item():.4f}, max: {spec.max().item():.4f}, mean: {spec.mean().item():.4f}")

                # Reconstruct audio with post-processing
                audio = self.griffin_lim(spec).squeeze(1)

                # Normalize and handle silent audio
                audio = torch.nan_to_num(audio)
                max_val = torch.max(torch.abs(audio))
                if max_val < 0.01:  # Considered silent
                    print(f"Warning: Silent audio detected for {filename}")
                    audio = torch.randn_like(audio) * 0.01  # Add noise
                else:
                    audio = audio / (max_val + 1e-7) * 0.99  # Normalize to [-0.99, 0.99]

                if debug_dir and filename and i == 0:
                    print(f"Reconstructed audio shape: {audio.shape}")
                    print(
                        f"Audio stats - min: {audio.min().item():.4f}, max: {audio.max().item():.4f}, mean: {audio.mean().item():.4f}")

                audio_outputs.append(audio)

            return torch.cat(audio_outputs, dim=0)

        except Exception as e:
            print(f"Audio reconstruction error: {str(e)}")
            # Return silent audio with proper shape
            return torch.zeros(mel.shape[0], self.config["max_length"]).to(self.device)


def save_debug_outputs(clean_audio, enhanced_audio, filename, debug_dir, sample_count, sr):
    if sample_count >= CONFIG["debug_samples"]:
        return

    base_name = os.path.splitext(filename)[0]
    os.makedirs(debug_dir, exist_ok=True)

    # Check for NaN/inf values
    if not np.all(np.isfinite(enhanced_audio)):
        print(f"Enhanced audio contains NaN/inf values for {filename}")
        enhanced_audio = np.nan_to_num(enhanced_audio)

    try:
        # Save audio files
        sf.write(os.path.join(debug_dir, f"{base_name}_clean.wav"),
                 np.clip(clean_audio, -1, 1), sr)
        sf.write(os.path.join(debug_dir, f"{base_name}_enhanced.wav"),
                 np.clip(enhanced_audio, -1, 1), sr)

        # Compute spectrograms
        clean_spec = librosa.stft(np.nan_to_num(clean_audio), n_fft=CONFIG["n_fft"], hop_length=CONFIG["hop_length"])
        enhanced_spec = librosa.stft(np.nan_to_num(enhanced_audio), n_fft=CONFIG["n_fft"],
                                     hop_length=CONFIG["hop_length"])

        # Plot spectrograms
        plt.figure(figsize=(10, 4))
        plt.imshow(librosa.power_to_db(np.abs(clean_spec) ** 2), aspect='auto', origin='lower')
        plt.title("Clean Spectrogram")
        plt.colorbar(format='%+2.0f dB')
        plt.tight_layout()
        plt.savefig(os.path.join(debug_dir, f"{base_name}_clean_spec.png"))
        plt.close()

        plt.figure(figsize=(10, 4))
        plt.imshow(librosa.power_to_db(np.abs(enhanced_spec) ** 2), aspect='auto', origin='lower')
        plt.title("Enhanced Spectrogram")
        plt.colorbar(format='%+2.0f dB')
        plt.tight_layout()
        plt.savefig(os.path.join(debug_dir, f"{base_name}_enhanced_spec.png"))
        plt.close()
    except Exception as e:
        print(f"Error saving debug outputs for {filename}: {str(e)}")


def evaluate_model(rank, world_size, model_path, config):
    setup(rank, world_size)
    torch.cuda.set_device(rank)
    device = torch.device(f'cuda:{rank}')

    # Initialize dataset and loader
    dataset = SpeechDataset(
        noisy_dir=config["noisy_dir"],
        clean_dir=config["clean_dir"],
        target_sample_rate=config["sample_rate"],
        max_length=config["max_length"]
    )
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
    loader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        sampler=sampler,
        num_workers=config["num_workers"] // world_size,
        pin_memory=True,
        persistent_workers=True
    )

    # Load model
    model = UNetGenerator().to(device)
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
    except Exception as e:
        print(f"Error loading model from {model_path}: {str(e)}")
        cleanup()
        return None

    model = DDP(model, device_ids=[rank])
    model.eval()

    # Initialize processor
    mel_processor = MelProcessor(config, device)
    debug_dir = os.path.join(config["output_dir"], f"debug_fold_{os.path.basename(model_path)}")
    local_metrics = {'pesq': [], 'stoi': [], 'filenames': []}
    sample_count = 0

    with torch.no_grad():
        for noisy_wav, clean_wav, filenames in tqdm(loader, desc=f"Rank {rank}", disable=rank != 0):
            # Skip invalid samples
            valid_indices = [i for i, f in enumerate(filenames) if f is not None]
            if not valid_indices:
                continue

            noisy_wav = noisy_wav[valid_indices].to(device, non_blocking=True)
            clean_wav = clean_wav[valid_indices].to(device, non_blocking=True)
            filenames = [filenames[i] for i in valid_indices]

            # Convert to mel-spectrogram
            noisy_mel = mel_processor.audio_to_mel(noisy_wav)

            # Process through model
            enhanced_mel = model(noisy_mel)

            # Debug logging for first sample in batch
            if sample_count < config["debug_samples"]:
                print(f"\nProcessing sample {filenames[0]}")
                print(
                    f"Noisy mel stats - min: {noisy_mel.min().item():.4f}, max: {noisy_mel.max().item():.4f}, mean: {noisy_mel.mean().item():.4f}")
                print(
                    f"Enhanced mel stats - min: {enhanced_mel.min().item():.4f}, max: {enhanced_mel.max().item():.4f}, mean: {enhanced_mel.mean().item():.4f}")

            # Convert back to audio
            enhanced_wav = mel_processor.mel_to_audio(
                enhanced_mel,
                debug_dir=debug_dir if sample_count < config["debug_samples"] else None,
                filename=os.path.splitext(filenames[0])[0] if sample_count < config["debug_samples"] else None
            )

            enhanced_wav = enhanced_wav.cpu().numpy()
            clean_wav = clean_wav.cpu().numpy()

            for i in range(len(filenames)):
                filename = filenames[i]
                if len(enhanced_wav[i]) < config["min_duration"] * config["sample_rate"]:
                    continue

                # Save debug outputs
                save_debug_outputs(
                    clean_wav[i], enhanced_wav[i],
                    filename, debug_dir, sample_count,
                    config["sample_rate"]
                )
                sample_count += 1

                # Skip if audio is silent or contains NaN/inf
                if np.max(np.abs(enhanced_wav[i])) < 0.01:
                    print(f"Enhanced audio is silent for {filename}")
                    continue

                try:
                    # Clean up audio data
                    enhanced_audio = np.nan_to_num(enhanced_wav[i])
                    clean_audio = np.nan_to_num(clean_wav[i])

                    # Calculate metrics
                    pesq_val = pesq(
                        config["sample_rate"],
                        np.clip(clean_audio, -1, 1),
                        np.clip(enhanced_audio, -1, 1),
                        'wb'
                    )
                    stoi_val = stoi(
                        np.clip(clean_audio, -1, 1),
                        np.clip(enhanced_audio, -1, 1),
                        config["sample_rate"]
                    )

                    local_metrics['pesq'].append(pesq_val)
                    local_metrics['stoi'].append(stoi_val)
                    local_metrics['filenames'].append(filename)
                except Exception as e:
                    print(f"Error calculating metrics for {filename}: {str(e)}")

    # Gather results
    all_metrics = [None] * world_size
    dist.all_gather_object(all_metrics, local_metrics)
    cleanup()

    if rank == 0:
        combined_metrics = {'pesq': [], 'stoi': [], 'filenames': []}
        for m in all_metrics:
            if m is not None:  # Skip None results from failed processes
                combined_metrics['pesq'].extend(m['pesq'])
                combined_metrics['stoi'].extend(m['stoi'])
                combined_metrics['filenames'].extend(m['filenames'])
        return combined_metrics
    return None


def main(rank, world_size):
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    all_results = {}

    for fold in range(1, CONFIG["num_folds"] + 1):
        model_path = os.path.join(CONFIG["model_dir"], f"fold_{fold}_best_generator.pth")
        if not os.path.exists(model_path):
            if rank == 0:
                print(f"Model not found for fold {fold}, skipping...")
            continue

        if rank == 0:
            print(f"\nEvaluating fold {fold} model...")

        metrics = evaluate_model(rank, world_size, model_path, CONFIG)

        if rank == 0 and metrics:
            # Filter out NaN values
            valid_pesq = [x for x in metrics['pesq'] if not np.isnan(x)]
            valid_stoi = [x for x in metrics['stoi'] if not np.isnan(x)]

            fold_results = {
                'pesq_mean': float(np.mean(valid_pesq)) if valid_pesq else float('nan'),
                'pesq_std': float(np.std(valid_pesq)) if valid_pesq else float('nan'),
                'stoi_mean': float(np.mean(valid_stoi)) if valid_stoi else float('nan'),
                'stoi_std': float(np.std(valid_stoi)) if valid_stoi else float('nan'),
                'num_samples': len(valid_pesq),
                'num_failed': len(metrics['pesq']) - len(valid_pesq)
            }
            all_results[f'fold_{fold}'] = fold_results

            # Save detailed results
            fold_dir = os.path.join(CONFIG["output_dir"], f"fold_{fold}")
            os.makedirs(fold_dir, exist_ok=True)

            with open(os.path.join(fold_dir, "results.json"), 'w') as f:
                json.dump({
                    'timestamp': datetime.now().isoformat(),
                    'config': CONFIG,
                    'metrics': fold_results,
                    'detailed_results': [
                        {
                            'filename': metrics['filenames'][i],
                            'pesq': float(metrics['pesq'][i]),
                            'stoi': float(metrics['stoi'][i])
                        } for i in range(len(metrics['pesq']))
                    ]
                }, f, indent=2)

            print(f"Fold {fold} results:")
            print(f"  PESQ: {fold_results['pesq_mean']:.3f} ± {fold_results['pesq_std']:.3f}")
            print(f"  STOI: {fold_results['stoi_mean']:.3f} ± {fold_results['stoi_std']:.3f}")
            print(f"  Successful samples: {fold_results['num_samples']}")
            print(f"  Failed samples: {fold_results['num_failed']}")

    if rank == 0 and all_results:
        valid_results = [(k, v) for k, v in all_results.items() if not np.isnan(v['pesq_mean'])]
        if valid_results:
            best_fold = max(valid_results, key=lambda x: x[1]['pesq_mean'])

            with open(os.path.join(CONFIG["output_dir"], "final_results.json"), 'w') as f:
                json.dump({
                    'timestamp': datetime.now().isoformat(),
                    'best_model': best_fold[0],
                    'best_pesq': best_fold[1]['pesq_mean'],
                    'best_stoi': best_fold[1]['stoi_mean'],
                    'all_results': all_results
                }, f, indent=2)

            print("\nFinal Results:")
            print(f"Best model: {best_fold[0]}")
            print(f"PESQ: {best_fold[1]['pesq_mean']:.3f}")
            print(f"STOI: {best_fold[1]['stoi_mean']:.3f}")

            # Create symlink to best model
            best_model_path = os.path.join(CONFIG["model_dir"], f"{best_fold[0]}_best_generator.pth")
            symlink_path = os.path.join(CONFIG["model_dir"], "best_generator.pth")
            if os.path.exists(symlink_path):
                os.remove(symlink_path)
            os.symlink(best_model_path, symlink_path)
            print(f"Created symlink to best model at {symlink_path}")
        else:
            print("\nNo valid models found with successful metric calculations")


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    world_size = torch.cuda.device_count()
    print(f"Found {world_size} GPUs")

    if world_size == 0:
        raise RuntimeError("No GPUs found")

    try:
        mp.spawn(main, args=(world_size,), nprocs=world_size, join=True)
    except KeyboardInterrupt:
        print("\nEvaluation interrupted by user")
    except Exception as e:
        print(f"Error during evaluation: {str(e)}")