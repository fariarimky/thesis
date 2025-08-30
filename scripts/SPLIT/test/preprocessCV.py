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
BATCH_SIZE = 256
MIN_FILE_SIZE = 10 * 1024  # 10KB
ENERGY_THRESHOLD = 1e-4  # Filter out silent chunks

# Paths
MP3_DIR = "/home/users0/haquefa/data/test/cv/en/clips"
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
OUTPUT_DIR = "/home/users0/haquefa/data/test/cv"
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
        self.batch_size = BATCH_SIZE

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

    def _add_noise(self, clean_batch):
        """Add noise with random SNR"""
        noise_batch = torch.stack([
            random.choice(self.esc_noises)[:CHUNK_SAMPLES].clone()
            for _ in range(len(clean_batch))
        ])

        snrs = torch.FloatTensor(len(clean_batch)).uniform_(*SNR_RANGE).to(self.device)
        scales = (torch.norm(clean_batch, dim=1) / (10 ** (snrs / 20))) / (torch.norm(noise_batch, dim=1) + 1e-7)
        return torch.clamp(clean_batch + scales.view(-1, 1) * noise_batch, -1.0, 1.0)

    def _save_wav(self, audio_tensor, output_path):
        """Save audio tensor as WAV file"""
        if audio_tensor.dim() == 1:
            audio_tensor = audio_tensor.unsqueeze(0)
        torchaudio.save(output_path, audio_tensor, SAMPLE_RATE)

    def _save_mel_pair(self, clean_mel, noisy_mel, output_path):
        """Save clean and noisy mel pair together"""
        torch.save({
            'clean_mel': clean_mel,
            'noisy_mel': noisy_mel
        }, output_path)

    def process(self, mp3_paths):
        """Process files in batches and save once per file"""
        results = []

        for path in mp3_paths:
            try:
                # Load and split into chunks
                wav, sr = torchaudio.load(path)
                wav = torchaudio.functional.resample(wav.mean(dim=0), orig_freq=sr, new_freq=SAMPLE_RATE)

                if len(wav) < CHUNK_SAMPLES:
                    logging.info(f"\u23ed {os.path.basename(path)}: Too short")
                    continue

                chunks = wav.unfold(0, CHUNK_SAMPLES, CHUNK_SAMPLES).clone().to(self.device)
                num_chunks = chunks.size(0)

                # Create output directories
                base_name = os.path.splitext(os.path.basename(path))[0]
                os.makedirs(f"{OUTPUT_DIR}/clean_voice", exist_ok=True)
                os.makedirs(f"{OUTPUT_DIR}/noisy_voice", exist_ok=True)
                os.makedirs(f"{OUTPUT_DIR}/mel_pairs", exist_ok=True)

                # Process in batches
                for i in range(0, num_chunks, self.batch_size):
                    batch = chunks[i:i + self.batch_size].clone()
                    energy = batch.abs().mean(dim=1)
                    valid = energy >= ENERGY_THRESHOLD
                    if not valid.any():
                        logging.info(f"\u26a0 Skipping low-energy batch in {os.path.basename(path)}")
                        continue

                    # Filter out silent chunks in the batch
                    batch = batch[valid]
                    noisy_batch = self._add_noise(batch)

                    # Compute MEL spectrograms
                    with torch.cuda.amp.autocast():
                        clean_mel = torch.log10(self.mel_fn(batch) + 1e-7).half() * 10
                        noisy_mel = torch.log10(self.mel_fn(noisy_batch) + 1e-7).half() * 10

                    # Save each chunk individually
                    for j in range(batch.size(0)):
                        chunk_idx = i + j

                        # Save audio as WAV
                        clean_path = f"{OUTPUT_DIR}/clean_voice/{base_name}_{chunk_idx}.wav"
                        noisy_path = f"{OUTPUT_DIR}/noisy_voice/{base_name}_{chunk_idx}.wav"
                        self._save_wav(batch[j].cpu(), clean_path)
                        self._save_wav(noisy_batch[j].cpu(), noisy_path)

                        # Save mel pair as PT
                        mel_path = f"{OUTPUT_DIR}/mel_pairs/{base_name}_{chunk_idx}.pt"
                        self._save_mel_pair(
                            clean_mel[j].cpu(),
                            noisy_mel[j].cpu(),
                            mel_path
                        )

                    # Free memory
                    del batch, noisy_batch, clean_mel, noisy_mel
                    torch.cuda.empty_cache()

                results.append(f"\u2705 {os.path.basename(path)}: {num_chunks} chunks processed")

            except Exception as e:
                logging.error(f"\u274c {os.path.basename(path)}: {str(e)}")

        return results


def setup(rank, world_size):
    """Initialize distributed training"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    dist.init_process_group("nccl", rank=rank, world_size=world_size)


def process_worker(rank, world_size, mp3_files):
    setup(rank, world_size)
    torch.cuda.set_device(rank)

    try:
        shard = mp3_files[rank::world_size]
        logging.info(f"[GPU {rank}] Processing {len(shard)} files")

        processor = AudioProcessor(rank)
        results = processor.process(shard)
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
    logging.info(f"Start")

    # Create all necessary output directories
    os.makedirs(f"{OUTPUT_DIR}/clean_voice", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/noisy_voice", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/mel_pairs", exist_ok=True)

    # Verify directory creation
    for dir_type in ["clean_voice", "noisy_voice", "mel_pairs"]:
        if os.path.exists(f"{OUTPUT_DIR}/{dir_type}"):
            logging.info(f"Created directory: {OUTPUT_DIR}/{dir_type}")
        else:
            logging.error(f"Failed to create directory: {OUTPUT_DIR}/{dir_type}")

    # Get MP3 files
    #mp3_files = get_mp3_files_from_validated(TSV_PATH, MP3_DIR)
    mp3_files = glob.glob(os.path.join(MP3_DIR, "**/*.mp3"), recursive=True)
    logging.info(f"Found {len(mp3_files)} MP3 files")

    # Launch distributed workers
    world_size = torch.cuda.device_count()
    if world_size > 1:
        mp.spawn(process_worker, args=(world_size, mp3_files), nprocs=world_size)
    else:
        processor = AudioProcessor(torch.device("cuda:0"))
        processor.process(mp3_files)