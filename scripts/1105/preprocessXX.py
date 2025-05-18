#!/usr/bin/env python3
import os
import glob
import random
import logging
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchaudio
from torch.utils.data import DataLoader, DistributedSampler

# ======= CONFIG =======
SAMPLE_RATE = 16000
CHUNK_SEC = 3
CHUNK_SAMPLES = CHUNK_SEC * SAMPLE_RATE
SNR_RANGE = (5, 15)
MIN_FILE_SIZE = 10 * 1024  # 10KB

# Paths
MP3_DIR = "/home/users0/haquefa/data/cv/en/clips"
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
OUTPUT_DIR = "/home/users0/haquefa/data/cv"
TSV_PATH = "/home/users0/haquefa/data/cv/en/validated.tsv"

# Initialize logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


class AudioProcessor:
    def __init__(self, device):
        self.device = device
        self.mel_fn = torchaudio.transforms.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=1024,
            hop_length=256,
            n_mels=80,
            power=1.0
        ).to(device)

        self.esc_noises = []
        self._load_noises()
        self.batch_size = self._auto_tune_batch_size()
        logging.info(f"Auto-tuned batch size: {self.batch_size}")

    def _load_noises(self):
        """Pre-load ESC-50 noises"""
        for p in glob.glob(f"{ESC50_DIR}/*.wav"):
            try:
                wav, sr = torchaudio.load(p)
                wav = torchaudio.functional.resample(wav.mean(dim=0), orig_freq=sr, new_freq=SAMPLE_RATE)
                if len(wav) >= CHUNK_SAMPLES:
                    self.esc_noises.append(wav.to(self.device))
            except Exception as e:
                logging.warning(f"Failed loading noise {p}: {e}")

        if not self.esc_noises:
            logging.warning("No noise files loaded! Using silent noise as fallback.")
            self.esc_noises.append(torch.zeros(CHUNK_SAMPLES).to(self.device))

    def _auto_tune_batch_size(self):
        """Dynamically determine max batch size"""
        torch.cuda.empty_cache()
        test_sizes = [32, 64, 128, 256]  # Test batch sizes

        dummy_input = torch.randn(1, CHUNK_SAMPLES).to(self.device)

        for bs in test_sizes:
            try:
                # Test noise addition and MEL computation
                dummy_batch = dummy_input.repeat(bs, 1)
                _ = self._add_noise(dummy_batch)
                _ = self.mel_fn(dummy_batch)
                torch.cuda.empty_cache()
            except RuntimeError:  # OOM
                return test_sizes[max(0, test_sizes.index(bs) - 1)]

        return test_sizes[-1]

    def _add_noise(self, clean_batch):
        """Add noise with random SNR"""
        noise_batch = torch.stack([
            random.choice(self.esc_noises)[:CHUNK_SAMPLES]
            for _ in range(len(clean_batch))
        ])

        snrs = torch.FloatTensor(len(clean_batch)).uniform_(*SNR_RANGE).to(self.device)
        scales = (torch.norm(clean_batch, dim=1) / (10 ** (snrs / 20))) / (torch.norm(noise_batch, dim=1) + 1e-7)
        return torch.clamp(clean_batch + scales.view(-1, 1) * noise_batch, -1.0, 1.0)

    def process(self, mp3_paths):
        """Process files in batches without OOM"""
        results = []

        for path in mp3_paths:
            try:
                # 1. Load and split into chunks
                wav, sr = torchaudio.load(path)
                wav = torchaudio.functional.resample(wav.mean(dim=0), orig_freq=sr, new_freq=SAMPLE_RATE)

                if len(wav) < CHUNK_SAMPLES:
                    logging.info(f"⏭ {os.path.basename(path)}: Too short")
                    continue

                chunks = wav.unfold(0, CHUNK_SAMPLES, CHUNK_SAMPLES).to(self.device)
                num_chunks = chunks.size(0)

                # 2. Process in batches
                for i in range(0, num_chunks, self.batch_size):
                    batch = chunks[i:i + self.batch_size]
                    noisy_batch = self._add_noise(batch)

                    # Compute MEL spectrograms
                    with torch.cuda.amp.autocast():
                        clean_mel = torch.log10(self.mel_fn(batch) + 1e-7) * 10
                        noisy_mel = torch.log10(self.mel_fn(noisy_batch) + 1e-7) * 10

                    # Save
                    self._save_batch(
                        batch_start_idx=i,
                        file_path=path,
                        clean_mel=clean_mel.cpu(),
                        noisy_mel=noisy_mel.cpu()
                    )

                    # Free memory
                    del batch, noisy_batch, clean_mel, noisy_mel
                    torch.cuda.empty_cache()

                results.append(f"✅ {os.path.basename(path)}: {num_chunks} chunks")

            except Exception as e:
                logging.error(f"❌ {os.path.basename(path)}: {str(e)}")

        return results

    def _save_batch(self, batch_start_idx, file_path, clean_mel, noisy_mel):
        """Save chunks with atomic writes"""
        base = os.path.splitext(os.path.basename(file_path))[0]

        for i in range(len(clean_mel)):
            chunk_name = f"{base}_{batch_start_idx + i}"

            # Save clean
            tmp_clean = f"{OUTPUT_DIR}/mel/clean/{chunk_name}.tmp"
            torch.save(clean_mel[i], tmp_clean)
            os.replace(tmp_clean, f"{OUTPUT_DIR}/mel/clean/{chunk_name}.pt")

            # Save noisy
            tmp_noisy = f"{OUTPUT_DIR}/mel/noisy/{chunk_name}.tmp"
            torch.save(noisy_mel[i], tmp_noisy)
            os.replace(tmp_noisy, f"{OUTPUT_DIR}/mel/noisy/{chunk_name}.pt")


def setup(rank, world_size):
    """Initialize distributed training"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def process_worker(rank, world_size, mp3_files):
    """Worker for distributed processing"""
    setup(rank, world_size)
    torch.cuda.set_device(rank)

    try:
        # Split files across workers
        sampler = DistributedSampler(mp3_files, shuffle=True)
        dataloader = DataLoader(
            mp3_files,
            batch_size=max(1, len(mp3_files) // (world_size * 4)),
            sampler=sampler,
            num_workers=4,
            persistent_workers=True
        )

        processor = AudioProcessor(rank)
        for batch in dataloader:
            results = processor.process(batch)
            for r in results:
                logging.info(f"[GPU {rank}] {r}")

    finally:
        dist.destroy_process_group()


def get_mp3_files_from_validated(tsv_path, mp3_dir):
    """Load only validated MP3 file paths"""
    with open(tsv_path, "r", encoding="utf-8") as f:
        lines = f.readlines()[1:]  # Skip header
    file_names = [line.strip().split("\t")[1] for line in lines if line.strip()]

    valid_paths = []
    for fname in file_names:
        path = os.path.join(mp3_dir, fname)
        if os.path.exists(path) and os.path.getsize(path) >= MIN_FILE_SIZE:
            valid_paths.append(path)
    return valid_paths


if __name__ == "__main__":
    # Create output directories
    os.makedirs(f"{OUTPUT_DIR}/mel/clean", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/mel/noisy", exist_ok=True)

    # Get MP3 files
    mp3_files = get_mp3_files_from_validated(TSV_PATH, MP3_DIR)
    logging.info(f"Found {len(mp3_files)} MP3 files")

    # Launch distributed workers
    world_size = torch.cuda.device_count()
    if world_size > 1:
        mp.spawn(process_worker, args=(world_size, mp3_files), nprocs=world_size)
    else:
        processor = AudioProcessor(torch.device("cuda:0"))
        processor.process(mp3_files)