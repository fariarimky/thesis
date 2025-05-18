import os
import random
import torch
import torchaudio
from multiprocessing import Pool, cpu_count

def convert_mp3_to_wav_with_torchaudio(mp3_path, wav_path, target_sample_rate=16000):
    """ Load MP3 with torchaudio (ffmpeg backend) and save as WAV """
    waveform, sample_rate = torchaudio.load(mp3_path)
    # Resample if needed
    if sample_rate != target_sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sample_rate)
        waveform = resampler(waveform)
    # Convert to mono
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    torchaudio.save(wav_path, waveform, target_sample_rate)

def add_noise(waveform, noise_level=0.05):
    """ Add Gaussian noise """
    noise = noise_level * torch.randn_like(waveform)
    noisy_waveform = waveform + noise
    return torch.clamp(noisy_waveform, -1.0, 1.0)

def process_single_file(args):
    """ Process a single file entry: clean + noisy """
    line, clips_dir, clean_dir, noisy_dir, sample_rate = args
    parts = line.strip().split('\t')
    if len(parts) < 2:
        return
    file_name = parts[1]
    mp3_path = os.path.join(clips_dir, file_name)
    clean_wav_path = os.path.join(clean_dir, file_name.replace(".mp3", ".wav"))
    noisy_wav_path = os.path.join(noisy_dir, file_name.replace(".mp3", ".wav"))

    if not os.path.exists(mp3_path):
        return

    # Skip if already processed
    if os.path.exists(clean_wav_path) and os.path.exists(noisy_wav_path):
        return

    try:
        convert_mp3_to_wav_with_torchaudio(mp3_path, clean_wav_path, target_sample_rate=sample_rate)
        waveform, sr = torchaudio.load(clean_wav_path)
        noisy_waveform = add_noise(waveform)
        torchaudio.save(noisy_wav_path, noisy_waveform, sr)
        print(f"Processed {file_name}")
    except Exception as e:
        print(f"Error processing {file_name}: {e}")

def process_data_parallel(tsv_path, clips_dir, clean_dir, noisy_dir, test_ratio=0.1, sample_rate=16000):
    """ Prepares and dispatches processing in parallel """
    os.makedirs(clean_dir, exist_ok=True)
    os.makedirs(noisy_dir, exist_ok=True)

    with open(tsv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()[1:]  # Skip header

    random.shuffle(lines)
    test_size = int(len(lines) * test_ratio)
    file_lines = lines  # can split this externally for train/test

    # Prepare arguments for multiprocessing
    args_list = [(line, clips_dir, clean_dir, noisy_dir, sample_rate) for line in file_lines]

    print(f"Starting multiprocessing with {cpu_count()} workers...")
    with Pool(cpu_count()) as pool:
        pool.map(process_single_file, args_list)

if __name__ == "__main__":
    base_path = "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv"
    tsv_path = os.path.join(base_path, "en/validated.tsv")
    clips_dir = os.path.join(base_path, "en/clips")

    # Training set
    process_data_parallel(
        tsv_path,
        clips_dir,
        os.path.join(base_path, "train/clean"),
        os.path.join(base_path, "train/noisy"),
        test_ratio=0.0  # all for training
    )

    # Testing set
    process_data_parallel(
        tsv_path,
        clips_dir,
        os.path.join(base_path, "test/clean"),
        os.path.join(base_path, "test/noisy"),
        test_ratio=0.1  # to reprocess only test files
    )
