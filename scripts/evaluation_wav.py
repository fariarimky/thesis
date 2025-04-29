#!/usr/bin/env python3
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
import numpy as np
from pesq import pesq
from pystoi import stoi
import time
import json
import warnings
from datetime import timedelta
import soundfile as sf

from model_enhanced import UNetGenerator
from scripts.dataset import SpeechDataset

# Suppress warnings
warnings.filterwarnings("ignore")

# Configuration
MODELS_DIR = "/home/users0/haquefa/thesis/models/gan"
NOISY_DIR = "/home/users0/haquefa/data/cv/links/test/noisy"
CLEAN_DIR = "/home/users0/haquefa/data/cv/links/test/clean"
OUTPUT_DIR = "/home/users0/haquefa/data/cv/evaluation_results"

NUM_FOLDS = 10
BATCH_SIZE = 128
SAMPLE_RATE = 16000
MIN_DURATION = 1.0  # seconds


def setup(rank, world_size):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30))
    torch.cuda.set_device(rank)


def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()


def evaluate_fold(rank, world_size, fold_num):
    try:
        print(f"Rank {rank}: Starting evaluation for fold {fold_num}")
        setup(rank, world_size)

        model_path = f"{MODELS_DIR}/fold_{fold_num}_best_generator.pth"
        if not os.path.exists(model_path):
            print(f"Rank {rank}: Model not found at {model_path}")
            return None

        # Load model
        model = UNetGenerator().to(rank)
        state_dict = torch.load(model_path, map_location=f"cuda:{rank}")
        model.load_state_dict(state_dict)
        model = DDP(model, device_ids=[rank])
        model.eval()

        # Dataset and loader - using num_workers=0 to avoid nested multiprocessing
        dataset = SpeechDataset(NOISY_DIR, CLEAN_DIR)
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False
        )

        loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=0,  # Critical: no nested multiprocessing
            pin_memory=True
        )

        metrics = {'pesq': [], 'stoi': [], 'count': 0}

        with torch.no_grad():
            for batch_idx, (noisy, clean) in enumerate(loader):
                try:
                    noisy = noisy.to(rank, non_blocking=True)
                    clean = clean.to(rank, non_blocking=True)

                    # Debug: Check input shapes and values
                    print(f"Rank {rank}: Batch {batch_idx} - noisy shape: {noisy.shape}, clean shape: {clean.shape}")
                    print(f"Rank {rank}: Noisy range: [{noisy.min().item():.3f}, {noisy.max().item():.3f}]")
                    print(f"Rank {rank}: Clean range: [{clean.min().item():.3f}, {clean.max().item():.3f}]")

                    # Process batch
                    fake = model(noisy.unsqueeze(1)).squeeze(1)
                    print(f"Rank {rank}: Fake audio range: [{fake.min().item():.3f}, {fake.max().item():.3f}]")

                    # Calculate metrics
                    for i in range(fake.shape[0]):
                        fake_audio = fake[i].cpu().numpy()
                        clean_audio = clean[i].cpu().numpy()

                        # Debug: Check audio lengths
                        print(f"Rank {rank}: Sample {i} - fake len: {len(fake_audio)}, clean len: {len(clean_audio)}")

                        if len(fake_audio) < MIN_DURATION * SAMPLE_RATE:
                            print(f"Rank {rank}: Sample too short, skipping")
                            continue

                        try:
                            # Debug: Save intermediate audio for inspection
                            os.makedirs(f"{OUTPUT_DIR}/debug", exist_ok=True)
                            sf.write(f"{OUTPUT_DIR}/debug/rank_{rank}_fold_{fold_num}_sample_{i}_clean.wav",
                                     clean_audio, SAMPLE_RATE)
                            sf.write(f"{OUTPUT_DIR}/debug/rank_{rank}_fold_{fold_num}_sample_{i}_fake.wav", fake_audio,
                                     SAMPLE_RATE)

                            pesq_val = pesq(SAMPLE_RATE, clean_audio, fake_audio, 'wb')
                            stoi_val = stoi(clean_audio, fake_audio, SAMPLE_RATE)

                            print(f"Rank {rank}: Sample {i} - PESQ: {pesq_val:.3f}, STOI: {stoi_val:.3f}")

                            metrics['pesq'].append(pesq_val)
                            metrics['stoi'].append(stoi_val)
                            metrics['count'] += 1
                        except Exception as e:
                            print(f"Rank {rank}: Metric calculation failed: {str(e)}")
                            continue

                except Exception as e:
                    print(f"Rank {rank}: Batch {batch_idx} failed: {str(e)}")
                    continue

        # Save results from this rank
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(f"{OUTPUT_DIR}/fold_{fold_num}_rank_{rank}_results.json", 'w') as f:
            json.dump(metrics, f)

        return metrics

    except Exception as e:
        print(f"Rank {rank}: Evaluation failed: {str(e)}")
        raise
    finally:
        cleanup()


def main():
    print(f"Starting evaluation with {torch.cuda.device_count()} GPUs")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    world_size = torch.cuda.device_count()

    # Print GPU information
    print(f"Available GPUs: {world_size}")
    for i in range(world_size):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    for fold in range(1, NUM_FOLDS + 1):
        print(f"\n{'=' * 40}\nEvaluating Fold {fold}/{NUM_FOLDS}\n{'=' * 40}")
        start_time = time.time()

        # Using torch.multiprocessing.spawn
        mp.spawn(
            evaluate_fold,
            args=(world_size, fold),
            nprocs=world_size,
            join=True
        )

        # Combine results from all ranks
        combined_metrics = {'pesq': [], 'stoi': [], 'count': 0}
        for rank in range(world_size):
            result_file = f"{OUTPUT_DIR}/fold_{fold}_rank_{rank}_results.json"
            if os.path.exists(result_file):
                with open(result_file, 'r') as f:
                    metrics = json.load(f)
                    combined_metrics['pesq'].extend(metrics['pesq'])
                    combined_metrics['stoi'].extend(metrics['stoi'])
                    combined_metrics['count'] += metrics['count']

        # Save combined results
        fold_results = {
            'pesq': np.mean(combined_metrics['pesq']) if combined_metrics['pesq'] else np.nan,
            'stoi': np.mean(combined_metrics['stoi']) if combined_metrics['stoi'] else np.nan,
            'count': combined_metrics['count']
        }

        with open(f"{OUTPUT_DIR}/fold_{fold}_combined_results.json", 'w') as f:
            json.dump(fold_results, f)

        print(f"Fold {fold} completed in {(time.time() - start_time) / 60:.1f} minutes")
        print(f"PESQ: {fold_results['pesq']:.3f}, STOI: {fold_results['stoi']:.3f}, Samples: {fold_results['count']}")


if __name__ == "__main__":
    # Hardware optimizations
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')

    # Set multiprocessing start method
    mp.set_start_method('spawn')

    main()