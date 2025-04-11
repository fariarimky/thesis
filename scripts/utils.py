import torch
import torchaudio
import torchaudio.transforms as T

def load_audio(file_path, target_sr=16000):
    waveform, sr = torchaudio.load(file_path)
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(waveform)
    return waveform

def save_audio(waveform, save_path, sr=16000):
    torchaudio.save(save_path, waveform, sr)


def extract_features(waveform, device='cuda'):
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=400,
        hop_length=160,
        n_mels=128
    ).to(device)

    features = mel_transform(waveform.to(device))  # (B, n_mels, T)
    return features.unsqueeze(1)  # Add channel dim => (B, 1, n_mels, T)