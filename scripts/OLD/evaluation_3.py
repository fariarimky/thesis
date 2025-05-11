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
    "batch_size": 256,  # Reduced batch size for stability
    "num_workers": 8,
    "num_folds": 10,
    # Mel-spectrogram parameters (must match training)
    "n_fft": 400,
    "hop_length": 160,
    "n_mels": 80,
    "griffin_lim_iters": 32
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

        # Verify files exist in both directories
        noisy_files = set([f for f in os.listdir(noisy_dir) if f.endswith(".wav")])
        clean_files = set([f for f in os.listdir(clean_dir) if f.endswith(".wav")])
        self.valid_files = sorted(list(noisy_files & clean_files))

        if not self.valid_files:
            raise ValueError(f"No matching WAV files found between {noisy_dir} and {clean_dir}")

    def __len__(self):
        return len(self.valid_files)

    def pad_or_truncate(self, waveform):
        """Ensure waveform has exactly max_length samples"""
        if waveform.size(1) > self.max_length:
            return waveform[:, :self.max_length]
        return torch.nn.functional.pad(waveform, (0, max(0, self.max_length - waveform.size(1))))

    def __getitem__(self, idx):
        filename = self.valid_files[idx]

        noisy_path = os.path.join(self.noisy_dir, filename)
        clean_path = os.path.join(self.clean_dir, filename)

        # Load waveforms
        noisy_waveform, sr = torchaudio.load(noisy_path)
        clean_waveform, sr_clean = torchaudio.load(clean_path)

        # Resample if needed
        if sr != self.target_sample_rate:
            noisy_waveform = torchaudio.functional.resample(
                noisy_waveform, sr, self.target_sample_rate)
        if sr_clean != self.target_sample_rate:
            clean_waveform = torchaudio.functional.resample(
                clean_waveform, sr_clean, self.target_sample_rate)

        # Pad/truncate and normalize
        noisy_waveform = self.pad_or_truncate(noisy_waveform)
        clean_waveform = self.pad_or_truncate(clean_waveform)

        # Normalize to [-1, 1] range
        noisy_waveform = noisy_waveform / (torch.max(torch.abs(noisy_waveform)) + 1e-7)
        clean_waveform = clean_waveform / (torch.max(torch.abs(clean_waveform)) + 1e-7)

        return noisy_waveform.squeeze(0), clean_waveform.squeeze(0), filename


class MelProcessor:
    def __init__(self, config, device):
        self.config = config
        self.device = device

        # Forward transform: waveform -> mel-spectrogram
        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=config["sample_rate"],
            n_fft=config["n_fft"],
            hop_length=config["hop_length"],
            n_mels=config["n_mels"],
            center=True,
            pad_mode="reflect"
        ).to(self.device)

        # Inverse transform: mel-spectrogram -> linear spectrogram -> waveform
        self.inverse_mel = torchaudio.transforms.InverseMelScale(
            n_stft=config["n_fft"] // 2 + 1,
            n_mels=config["n_mels"],
            sample_rate=config["sample_rate"]
        ).to(self.device)

        self.griffin_lim = torchaudio.transforms.GriffinLim(
            n_fft=config["n_fft"],
            hop_length=config["hop_length"],
            n_iter=config["griffin_lim_iters"]
        ).to(self.device)

    def audio_to_mel(self, waveform):
        """Convert waveform to mel-spectrogram"""
        return self.mel_transform(waveform.unsqueeze(1))

    def mel_to_audio(self, mel):
        """Convert mel-spectrogram back to audio"""
        # Convert mel to linear spectrogram first
        spec = self.inverse_mel(mel)
        # Then use Griffin-Lim
        return self.griffin_lim(spec).squeeze(1)


def evaluate_model(rank, world_size, model_path, config):
    """Evaluate a single model on one GPU"""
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

    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False
    )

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
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model = DDP(model, device_ids=[rank])
    model.eval()

    # Initialize processor
    mel_processor = MelProcessor(config, device)

    # Local metrics storage
    local_metrics = {
        'pesq': [],
        'stoi': [],
        'filenames': []
    }

    with torch.no_grad():
        for noisy_wav, clean_wav, filenames in tqdm(loader, desc=f"Rank {rank}", disable=rank != 0):
            noisy_wav = noisy_wav.to(device, non_blocking=True)
            clean_wav = clean_wav.to(device, non_blocking=True)

            # Convert to mel-spectrogram
            noisy_mel = mel_processor.audio_to_mel(noisy_wav)

            # Process through model
            enhanced_mel = model(noisy_mel)

            # Convert back to audio
            enhanced_wav = mel_processor.mel_to_audio(enhanced_mel)

            # Move to CPU for metric calculation
            enhanced_wav = enhanced_wav.cpu().numpy()
            clean_wav = clean_wav.cpu().numpy()

            for i in range(len(filenames)):
                if len(enhanced_wav[i]) < config["min_duration"] * config["sample_rate"]:
                    continue

                try:
                    pesq_val = pesq(
                        config["sample_rate"],
                        clean_wav[i],
                        enhanced_wav[i],
                        'wb'
                    )
                    stoi_val = stoi(
                        clean_wav[i],
                        enhanced_wav[i],
                        config["sample_rate"]
                    )

                    local_metrics['pesq'].append(pesq_val)
                    local_metrics['stoi'].append(stoi_val)
                    local_metrics['filenames'].append(filenames[i])
                except:
                    continue

    # Gather results from all processes
    all_metrics = [None] * world_size
    dist.all_gather_object(all_metrics, local_metrics)

    cleanup()

    # Only rank 0 processes the final results
    if rank == 0:
        # Combine results from all processes
        combined_metrics = {
            'pesq': [],
            'stoi': [],
            'filenames': []
        }

        for m in all_metrics:
            combined_metrics['pesq'].extend(m['pesq'])
            combined_metrics['stoi'].extend(m['stoi'])
            combined_metrics['filenames'].extend(m['filenames'])

        return combined_metrics
    return None


def main(rank, world_size):
    # Create output directory
    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    # Evaluate each fold model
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
            # Save fold results
            fold_results = {
                'pesq_mean': float(np.mean(metrics['pesq'])),
                'pesq_std': float(np.std(metrics['pesq'])),
                'stoi_mean': float(np.mean(metrics['stoi'])),
                'stoi_std': float(np.std(metrics['stoi'])),
                'num_samples': len(metrics['pesq'])
            }

            all_results[f'fold_{fold}'] = fold_results

            # Save detailed results
            detailed_results = {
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
            }

            fold_dir = os.path.join(CONFIG["output_dir"], f"fold_{fold}")
            os.makedirs(fold_dir, exist_ok=True)

            with open(os.path.join(fold_dir, "results.json"), 'w') as f:
                json.dump(detailed_results, f, indent=2)

            print(f"Fold {fold} results:")
            print(f"  PESQ: {fold_results['pesq_mean']:.3f} ± {fold_results['pesq_std']:.3f}")
            print(f"  STOI: {fold_results['stoi_mean']:.3f} ± {fold_results['stoi_std']:.3f}")
            print(f"  Samples: {fold_results['num_samples']}")

    # Determine best model
    if rank == 0 and all_results:
        best_fold = max(all_results.items(), key=lambda x: x[1]['pesq_mean'])

        final_results = {
            'timestamp': datetime.now().isoformat(),
            'best_model': best_fold[0],
            'best_pesq': best_fold[1]['pesq_mean'],
            'best_stoi': best_fold[1]['stoi_mean'],
            'all_results': all_results
        }

        with open(os.path.join(CONFIG["output_dir"], "final_results.json"), 'w') as f:
            json.dump(final_results, f, indent=2)

        print("\nFinal Results:")
        print(f"Best model: {best_fold[0]}")
        print(f"PESQ: {best_fold[1]['pesq_mean']:.3f}")
        print(f"STOI: {best_fold[1]['stoi_mean']:.3f}")

        # Create symlink to best model
        best_model_path = os.path.join(CONFIG["model_dir"], f"{best_fold[0]}_best_generator.pth")
        os.symlink(best_model_path, os.path.join(CONFIG["model_dir"], "best_generator.pth"))
        print(f"Created symlink to best model at {os.path.join(CONFIG['model_dir'], 'best_generator.pth')}")


if __name__ == "__main__":
    # Set torch options
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    # Initialize multiprocessing
    world_size = torch.cuda.device_count()
    print(f"Found {world_size} GPUs")

    if world_size == 0:
        raise RuntimeError("No GPUs found")

    mp.spawn(
        main,
        args=(world_size,),
        nprocs=world_size,
        join=True
    )