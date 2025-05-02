import os
import torch
import torchaudio
import numpy as np
from tqdm import tqdm
from multiprocessing import get_context, cpu_count

torch.set_float32_matmul_precision('high')


def get_device(worker_id):
    """Assign devices to workers in round-robin fashion"""
    num_gpus = torch.cuda.device_count()
    if num_gpus == 0:
        return torch.device("cpu")
    return torch.device(f"cuda:{worker_id % num_gpus}")


def extract_mel(waveform, sample_rate=16000, n_fft=400, hop_length=160, n_mels=80, device=None):
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    ).to(device)
    waveform = waveform.to(device)
    mel = mel_transform(waveform)  # (1, n_mels, time)
    return mel.squeeze(0).cpu()


def pad_or_truncate(waveform, target_length=16000):
    length = waveform.shape[1]
    if length > target_length:
        return waveform[:, :target_length]
    elif length < target_length:
        pad_size = target_length - length
        return torch.nn.functional.pad(waveform, (0, pad_size))
    else:
        return waveform


def process_single(args):
    wav_path, mel_path, target_length, use_pt, worker_id = args
    if os.path.exists(mel_path):
        return

    device = get_device(worker_id)
    try:
        waveform, sr = torchaudio.load(wav_path)
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        waveform = pad_or_truncate(waveform, target_length)
        mel = extract_mel(waveform, device=device)

        if use_pt:
            torch.save(mel, mel_path)
        else:
            np.save(mel_path, mel.numpy())
    except Exception as e:
        print(f"Failed to process {wav_path}: {e}")


def process_directory(wav_dir, save_dir, use_pt=True, target_length=16000, num_workers=cpu_count()):
    os.makedirs(save_dir, exist_ok=True)
    file_list = [f for f in os.listdir(wav_dir) if f.endswith('.wav')]
    args_list = []
    for i, fname in enumerate(file_list):
        wav_path = os.path.join(wav_dir, fname)
        mel_path = os.path.join(save_dir, fname.replace('.wav', '.pt' if use_pt else '.npy'))
        args_list.append((wav_path, mel_path, target_length, use_pt, i))

    print(f"Processing {len(args_list)} files in {wav_dir}")
    print(f"Using {torch.cuda.device_count()} GPUs and {num_workers} workers")

    ctx = get_context("spawn")
    with ctx.Pool(num_workers) as pool:
        list(tqdm(pool.imap(process_single, args_list), total=len(args_list)))


if __name__ == "__main__":
    base_in = "/home/users0/haquefa/data/cv/links"
    base_out = "/home/users0/haquefa/data/cv/mels"

    # Print GPU information
    print(f"Available GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

    process_directory(f"{base_in}/train/noisy", f"{base_out}/train/noisy", use_pt=True)
    process_directory(f"{base_in}/train/clean", f"{base_out}/train/clean", use_pt=True)
    process_directory(f"{base_in}/test/noisy", f"{base_out}/test/noisy", use_pt=True)
    process_directory(f"{base_in}/test/clean", f"{base_out}/test/clean", use_pt=True)
