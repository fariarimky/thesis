import os
import glob
import random
import torchaudio
import torch
from torchaudio.transforms import Resample, MelSpectrogram
from torchaudio.functional import amplitude_to_DB
from pydub import AudioSegment
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

# ====== CONFIG ======
SAMPLE_RATE = 16000
TARGET_WIDTH = 1  # mono
NUM_FILES = 5  # Number of files to process and plot
SNR_RANGE = (5, 15)  # dB

MP3_DIR = "/home/users0/haquefa/data/test/cv/en/clips"
ESC50_DIR = "/home/users0/haquefa/data/ESC-50-master/audio"
CLEAN_DIR = "/home/users0/haquefa/data/test/cv/wav/clean"
NOISY_DIR = "/home/users0/haquefa/data/test/cv/wav/noisy_esc50"

os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(NOISY_DIR, exist_ok=True)
ESC_NOISE_FILES = glob.glob(os.path.join(ESC50_DIR, "*.wav"))

def load_mp3_resample(path):
    audio = AudioSegment.from_mp3(path)
    audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(TARGET_WIDTH).set_sample_width(2)
    return audio

def audiosegment_to_tensor(audio):
    samples = torch.tensor(audio.get_array_of_samples(), dtype=torch.float32) / (2 ** 15)
    return samples.unsqueeze(0)

def add_noise(clean, noise, snr_db):
    clean, noise = clean.clone(), noise.clone()
    if noise.shape[1] < clean.shape[1]:
        repeat = (clean.shape[1] // noise.shape[1]) + 1
        noise = noise.repeat(1, repeat)[:, :clean.shape[1]]
    else:
        noise = noise[:, :clean.shape[1]]
    clean_power = clean.norm(p=2)
    noise_power = noise.norm(p=2)
    factor = (clean_power / (10 ** (snr_db / 20))) / noise_power
    noisy = clean + factor * noise
    return torch.clamp(noisy, -1.0, 1.0), noise

def save_waveform(tensor, path):
    torchaudio.save(path, tensor, SAMPLE_RATE, encoding="PCM_S", bits_per_sample=16)

def specshow_torch(waveform, sample_rate=16000, n_fft=400, hop_length=160, n_mels=80, title="Mel Spectrogram"):
    mel_transform = MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels
    )
    mel_spec = mel_transform(waveform)
    mel_db = amplitude_to_DB(mel_spec, multiplier=10, amin=1e-10, db_multiplier=0)
    plt.imshow(mel_db.squeeze().numpy(), aspect="auto", origin="lower", cmap="viridis")
    plt.title(title)
    plt.xlabel("Time Frames")
    plt.ylabel("Mel Bands")
    plt.colorbar(label="dB")

def process_one(file_path):
    fname = os.path.basename(file_path).replace(".mp3", ".wav")
    audio = load_mp3_resample(file_path)
    clean_tensor = audiosegment_to_tensor(audio)
    save_waveform(clean_tensor, os.path.join(CLEAN_DIR, fname))

    noise_path = random.choice(ESC_NOISE_FILES)
    noise_tensor, sr = torchaudio.load(noise_path)
    if sr != SAMPLE_RATE:
        noise_tensor = Resample(orig_freq=sr, new_freq=SAMPLE_RATE)(noise_tensor)

    snr = random.uniform(*SNR_RANGE)
    noisy_tensor, used_noise = add_noise(clean_tensor, noise_tensor, snr)
    save_waveform(noisy_tensor, os.path.join(NOISY_DIR, fname))
    print(f"snr: {snr:.2f} dB")

    return fname, clean_tensor, noisy_tensor, used_noise

if __name__ == "__main__":

    # Process and plot
    mp3_files = sorted(glob.glob(os.path.join(MP3_DIR, "*.mp3")))[:NUM_FILES]
    results = [process_one(mp3_file) for mp3_file in tqdm(mp3_files)]

    for fname, clean_wave, noisy_wave, noise_original in results:
        noise_trimmed = noise_original[:, :clean_wave.shape[1]]
        noise_used = noisy_wave - clean_wave
        t = np.linspace(0, clean_wave.shape[1] / SAMPLE_RATE, clean_wave.shape[1])

        print(f"\\n📄 {fname}")
        print(f"Clean     → min: {clean_wave.min():.3f}, max: {clean_wave.max():.3f}, mean: {clean_wave.mean():.3f}")
        print(f"Noise src → min: {noise_trimmed.min():.3f}, max: {noise_trimmed.max():.3f}, mean: {noise_trimmed.mean():.3f}")
        print(f"Noisy     → min: {noisy_wave.min():.3f}, max: {noisy_wave.max():.3f}, mean: {noisy_wave.mean():.3f}")
        print(f"Noise used→ min: {noise_used.min():.3f}, max: {noise_used.max():.3f}, mean: {noise_used.mean():.3f}")

        # Plot waveforms
        plt.figure(figsize=(14, 6))
        plt.subplot(3, 1, 1)
        plt.plot(t, clean_wave[0].numpy())
        plt.title(f"{fname} - Clean Waveform")

        plt.subplot(3, 1, 2)
        plt.plot(t, noise_used[0].numpy())
        plt.title(f"{fname} - Scaled Noise Added")

        plt.subplot(3, 1, 3)
        plt.plot(t, noisy_wave[0].numpy())
        plt.title(f"{fname} - Noisy Waveform")

        plt.tight_layout()
        plt.show()

        # Plot mel spectrograms
        plt.figure(figsize=(16, 8))
        plt.subplot(3, 1, 1)
        specshow_torch(clean_wave, title=f"{fname} - Clean Mel Spectrogram")

        plt.subplot(3, 1, 2)
        specshow_torch(noise_used, title=f"{fname} - Scaled Noise Mel Spectrogram")

        plt.subplot(3, 1, 3)
        specshow_torch(noisy_wave, title=f"{fname} - Noisy Mel Spectrogram")

        plt.tight_layout()
        plt.show()