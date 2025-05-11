#!/usr/bin/env python3
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import librosa
from pesq import pesq
from pystoi import stoi
from tqdm import tqdm
import time
import json
from scripts.model_enhanced import UNetGenerator
from scripts.dataset import PrecomputedMelDataset
import warnings

# Suppress warnings
warnings.filterwarnings("ignore")

# Configuration
MODELS_DIR = "/home/users0/haquefa/thesis/models/gan"
NOISY_DIR = "/home/users0/haquefa/data/cv/mels/test/noisy"
CLEAN_DIR = "/home/users0/haquefa/data/cv/mels/test/clean"
OUTPUT_DIR = "/home/users0/haquefa/data/cv/evaluation_results"

NUM_FOLDS = 10
BATCH_SIZE = 512  # Per GPU
NUM_WORKERS = 16  # Per GPU
MAX_LENGTH = 512
MIN_DURATION = 1.0  # seconds
SAMPLE_RATE = 16000


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)


def cleanup():
    dist.destroy_process_group()


def evaluate_fold(fold_num, rank, world_size):
    """Evaluate one fold on a single GPU"""
    setup(rank, world_size)

    model_path = f"{MODELS_DIR}/fold_{fold_num}_best_generator.pth"
    if not os.path.exists(model_path):
        return None

    # Load model
    model = UNetGenerator().to(rank)
    model.load_state_dict(torch.load(model_path, map_location=f"cuda:{rank}"))
    model = DDP(model, device_ids=[rank])
    model.eval()

    # Dataset and loader
    dataset = PrecomputedMelDataset(NOISY_DIR, CLEAN_DIR, MAX_LENGTH)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=False)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        persistent_workers=True
    )

    metrics = {'pesq': [], 'stoi': [], 'l1': [], 'count': 0}
    audio_executor = ThreadPoolExecutor(max_workers=8)

    with torch.no_grad():
        for noisy, clean in tqdm(loader, desc=f"Fold {fold_num} GPU {rank}", position=rank):
            noisy = noisy.to(rank, non_blocking=True)
            clean = clean.to(rank, non_blocking=True)

            # Process batch
            fake = model(noisy)
            min_T = min(fake.shape[3], clean.shape[3])
            fake = fake[:, :, :, :min_T]
            clean = clean[:, :, :, :min_T]

            # Calculate metrics in parallel
            futures = []
            for i in range(fake.shape[0]):
                futures.append(audio_executor.submit(
                    process_sample,
                    fake[i].cpu().numpy(),
                    clean[i].cpu().numpy()
                ))

            # Collect results
            for future in futures:
                result = future.result()
                if result:
                    metrics['pesq'].append(result[0])
                    metrics['stoi'].append(result[1])
                    metrics['l1'].append(result[2])
                    metrics['count'] += 1

    cleanup()
    return metrics


def process_sample(fake_mel, clean_mel):
    """Process one sample with enhanced validation"""
    try:
        # Convert to audio
        fake_audio = librosa.feature.inverse.mel_to_audio(
            librosa.db_to_power(np.clip(fake_mel, -80, 0)),
            sr=SAMPLE_RATE, n_fft=1024, hop_length=256, n_iter=32,
            fmin=50, fmax=8000, center=False
        )
        clean_audio = librosa.feature.inverse.mel_to_audio(
            librosa.db_to_power(np.clip(clean_mel, -80, 0)),
            sr=SAMPLE_RATE, n_fft=1024, hop_length=256, n_iter=32,
            fmin=50, fmax=8000, center=False
        )

        # Validate
        min_len = int(MIN_DURATION * SAMPLE_RATE)
        if (len(fake_audio) < min_len or len(clean_audio) < min_len or
                np.max(np.abs(fake_audio)) < 1e-6 or np.max(np.abs(clean_audio)) < 1e-6):
            return None

        # Match lengths
        min_len = min(len(fake_audio), len(clean_audio))
        fake_audio = fake_audio[:min_len]
        clean_audio = clean_audio[:min_len]

        # Calculate metrics
        pesq_val = pesq(SAMPLE_RATE, clean_audio, fake_audio, 'wb')
        stoi_val = stoi(clean_audio, fake_audio, SAMPLE_RATE, extended=False)
        l1_loss = np.mean(np.abs(fake_mel - clean_mel))

        return pesq_val, stoi_val, l1_loss
    except Exception as e:
        return None


def main():
    print(f"Starting evaluation with {torch.cuda.device_count()} GPUs")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    world_size = torch.cuda.device_count()
    fold_results = {}

    for fold in range(1, NUM_FOLDS + 1):
        print(f"\n{'=' * 40}\nEvaluating Fold {fold}/{NUM_FOLDS}\n{'=' * 40}")
        start_time = time.time()

        # Run on all GPUs
        processes = []
        for rank in range(world_size):
            p = mp.Process(
                target=worker_fn,
                args=(fold, rank, world_size)
            )
            p.start()
            processes.append(p)

        for p in processes:
            p.join()

        # Load and combine results
        combined_metrics = {'pesq': [], 'stoi': [], 'l1': [], 'count': 0}
        for rank in range(world_size):
            with open(f"{OUTPUT_DIR}/fold_{fold}_gpu_{rank}.json", 'r') as f:
                metrics = json.load(f)
                for k in combined_metrics:
                    if k in metrics:
                        combined_metrics[k].extend(metrics[k])

        # Save combined results
        results = {
            'pesq': np.mean(combined_metrics['pesq']) if combined_metrics['pesq'] else np.nan,
            'stoi': np.mean(combined_metrics['stoi']) if combined_metrics['stoi'] else np.nan,
            'l1': np.mean(combined_metrics['l1']) if combined_metrics['l1'] else np.nan,
            'count': combined_metrics['count']
        }

        fold_results[f"fold_{fold}"] = results
        print(f"Completed in {(time.time() - start_time) / 60:.1f} minutes")
        print(f"PESQ: {results['pesq']:.3f}, STOI: {results['stoi']:.3f}, L1: {results['l1']:.4f}")

        with open(f"{OUTPUT_DIR}/fold_{fold}_results.json", 'w') as f:
            json.dump(results, f)


def worker_fn(fold_num, rank, world_size):
    """Worker function that saves results to disk"""
    metrics = evaluate_fold(fold_num, rank, world_size)
    with open(f"{OUTPUT_DIR}/fold_{fold_num}_gpu_{rank}.json", 'w') as f:
        json.dump(metrics, f)


if __name__ == "__main__":
    # Hardware optimizations
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    torch.multiprocessing.set_start_method('spawn')

    main()