import os
import random
import torchaudio
import torch
from pydub import AudioSegment

def convert_mp3_to_wav(mp3_path, wav_path, target_sample_rate=16000):
    """ Convert MP3 to WAV with 16kHz sampling rate """
    audio = AudioSegment.from_mp3(mp3_path)
    audio = audio.set_frame_rate(target_sample_rate).set_channels(1)  # Mono, 16kHz
    audio.export(wav_path, format="wav")

def add_noise(waveform, noise_level=0.05):
    """ Add Gaussian noise to the waveform """
    noise = noise_level * torch.randn_like(waveform)
    noisy_waveform = waveform + noise
    return torch.clamp(noisy_waveform, -1.0, 1.0)  # Keep valid range

def process_data(tsv_path, clips_dir, output_clean_dir, output_noisy_dir, test_ratio=0.1):
    """ Converts MP3 files to WAV and creates noisy versions, split into train/test """
    os.makedirs(output_clean_dir, exist_ok=True)
    os.makedirs(output_noisy_dir, exist_ok=True)

    with open(tsv_path, 'r', encoding="utf-8") as f:
        lines = f.readlines()[1:]  # Skip header

    # Shuffle and split into train/test
    random.shuffle(lines)
    test_size = int(len(lines) * test_ratio)
    test_files = lines[:test_size]
    train_files = lines[test_size:]

    def process_files(file_list, clean_dir, noisy_dir):
        for line in file_list:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                continue
            file_name = parts[1]

            mp3_path = os.path.join(clips_dir, file_name)
            clean_wav_path = os.path.join(clean_dir, file_name.replace(".mp3", ".wav"))
            noisy_wav_path = os.path.join(noisy_dir, file_name.replace(".mp3", ".wav"))

            if os.path.exists(mp3_path):
                convert_mp3_to_wav(mp3_path, clean_wav_path)
                waveform, sr = torchaudio.load(clean_wav_path)
                noisy_waveform = add_noise(waveform, noise_level=0.05)
                torchaudio.save(noisy_wav_path, noisy_waveform, sr)
                print(f"Processed {file_name}")

    # Process training and test data separately
    process_files(train_files, "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/train/clean", "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/train/noisy")
    process_files(test_files, "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/test/clean", "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/test/noisy")

if __name__ == "__main__":
    process_data(
        "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/en/validated.tsv",
        "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/en/clips",
        "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/train/clean",
        "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/train/noisy"
    )
    process_data(
        "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/en/validated.tsv",
        "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/en/clips",
        "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/test/clean",
        "/mount/arbeitsdaten/studenten2/haquefa/faria/data/cv/test/noisy"
    )
