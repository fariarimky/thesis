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
TEST_SAMPLE = 5
MIN_FILE_SIZE = 10 * 1024  # 10KB
ENERGY_THRESHOLD = 1e-4  # Filter out silent chunks

# Paths
MP3_DIR = "/home/users0/haquefa/data/LibriSpeech/mp3"
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
OUTPUT_DIR = "/home/users0/haquefa/data/LibriSpeech/test"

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

    def process(self, mp3_paths):
        """Process files in batches and save once per file"""
        results = []

        for path in mp3_paths:
            try:
                file_size_mb = os.path.getsize(path) / (1024 * 1024)
                logging.info(f"📦 {os.path.basename(path)}: size = {file_size_mb:.2f} MB")

                # Load and split into chunks
                wav, sr = torchaudio.load(path)
                wav = torchaudio.functional.resample(wav.mean(dim=0), orig_freq=sr, new_freq=SAMPLE_RATE)

                if len(wav) < CHUNK_SAMPLES:
                    logging.info(f"\u23ed {os.path.basename(path)}: Too short")
                    continue

                chunks = wav.unfold(0, CHUNK_SAMPLES, CHUNK_SAMPLES).clone().to(self.device)
                num_chunks = chunks.size(0)

                # Accumulate all chunks
                all_clean_mel = []
                all_noisy_mel = []
                all_clean_audio = []
                all_noisy_audio = []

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

                    # Accumulate
                    all_clean_mel.append(clean_mel.cpu())
                    all_noisy_mel.append(noisy_mel.cpu())
                    all_clean_audio.append(batch.cpu())
                    all_noisy_audio.append(noisy_batch.cpu())

                    # Free memory
                    del batch, noisy_batch, clean_mel, noisy_mel
                    torch.cuda.empty_cache()

                # Save all accumulated chunks
                if all_clean_mel:
                    clean_mel_tensor = torch.cat(all_clean_mel, dim=0)
                    noisy_mel_tensor = torch.cat(all_noisy_mel, dim=0)
                    clean_audio_tensor = torch.cat(all_clean_audio, dim=0)
                    noisy_audio_tensor = torch.cat(all_noisy_audio, dim=0)

                    self._save_file(
                        file_path=path,
                        clean_mel=clean_mel_tensor,
                        noisy_mel=noisy_mel_tensor,
                        clean_audio=clean_audio_tensor,
                        noisy_audio=noisy_audio_tensor
                    )
                    num_saved = clean_mel_tensor.size(0)
                    results.append(f"\u2705 {os.path.basename(path)}: {num_saved} chunks")
                else:
                    results.append(f"\u26a0 {os.path.basename(path)}: No valid chunks")

            except Exception as e:
                logging.error(f"\u274c {os.path.basename(path)}: {str(e)}")

        return results

    def _save_file(self, file_path, clean_mel, noisy_mel, clean_audio, noisy_audio):
        base = os.path.splitext(os.path.basename(file_path))[0]
        output_path = f"{OUTPUT_DIR}/mel/combined/{base}.pt"

        save_dict = {
            "clean_mel": clean_mel.half(),
            "noisy_mel": noisy_mel.half(),
            "clean_audio": clean_audio.half(),
            "noisy_audio": noisy_audio.half()
        }

        torch.save(save_dict, output_path)
        pt_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        file_size_mb = os.path.getsize(file_path) / (1024 * 1024)
        ratio = pt_size_mb / file_size_mb if file_size_mb > 0 else float('inf')
        logging.info(f"💾 {base}.pt: size = {pt_size_mb:.2f} MB (ratio: {ratio:.2f}x)")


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


if __name__ == "__main__":
    os.makedirs(f"{OUTPUT_DIR}/mel/combined", exist_ok=True)

    mp3_files = glob.glob(os.path.join(MP3_DIR, "**/*.mp3"), recursive=True)
    logging.info(f"Found {len(mp3_files)} MP3 files")

    mp3_files = mp3_files[:TEST_SAMPLE]  # Testing with a subset

    world_size = torch.cuda.device_count()
    if world_size > 1:
        mp.spawn(process_worker, args=(world_size, mp3_files), nprocs=world_size)
    else:
        processor = AudioProcessor(torch.device("cuda:0"))
        processor.process(mp3_files)