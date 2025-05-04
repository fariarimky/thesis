import torch
import torchaudio
from model import UNetGenerator
from train import extract_features


def load_model(checkpoint_path, device='cuda'):
    model = UNetGenerator().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["generator"])
    model.eval()
    return model


def enhance_audio(model, noisy_waveform, device='cuda'):
    # Extract features
    noisy_feats = extract_features(noisy_waveform.unsqueeze(0).to(device))

    # Generate enhanced features
    with torch.no_grad():
        enhanced_feats = model(noisy_feats)

    # Convert back to waveform (you'll need a proper vocoder here)
    # This is a simplified Griffin-Lim implementation
    inv_mel = torchaudio.transforms.InverseMelScale(
        n_stft=1024 // 2 + 1, n_mels=80, sample_rate=16000
    ).to(device)

    griffin_lim = torchaudio.transforms.GriffinLim(
        n_fft=1024, hop_length=256
    ).to(device)

    spec = torch.exp(enhanced_feats.squeeze(0))
    spec = torch.clamp(spec, max=1e2)  # Prevent explosion
    waveform = griffin_lim(inv_mel(spec))

    return waveform.cpu().squeeze(0)


if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = load_model("checkpoints/latest.pt", device)

    # Load noisy audio
    noisy_waveform, sr = torchaudio.load("noisy_sample.wav")
    if sr != 16000:
        noisy_waveform = torchaudio.functional.resample(noisy_waveform, sr, 16000)

    # Enhance
    enhanced_waveform = enhance_audio(model, noisy_waveform, device)

    # Save result
    torchaudio.save("enhanced_sample.wav", enhanced_waveform.unsqueeze(0), 16000)