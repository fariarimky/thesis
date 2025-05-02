import torch
import torchaudio
import torchaudio.transforms as T
import time

def load_audio(file_path, target_sr=16000):
    waveform, sr = torchaudio.load(file_path)
    if sr != target_sr:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sr)(waveform)
    return waveform

def save_audio(waveform, save_path, sr=16000):
    torchaudio.save(save_path, waveform, sr)

def print_system_time():
    """Prints the current system time."""
    current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    print("Current system time:", current_time)

def extract_features(waveform, device='cuda'):
    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=512,  # Increased from 400
        hop_length=160,
        n_mels=64,  # Reduced from 128
        power=1.0
    ).to(device)

    # Ensure proper input shape [B, 1, T]
    if waveform.dim() == 2:
        waveform = waveform.unsqueeze(1)

    # Compute features [B, 1, M, T]
    features = mel_transform(waveform)

    # Debug shapes
    #print(f"Features shape: {features.shape}")  # Should be [B,1,64,T]

    return features