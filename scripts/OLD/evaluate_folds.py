import os
import torch
import numpy as np
import soundfile as sf
import librosa
from tqdm import tqdm
from pesq import pesq
from pystoi import stoi
from scripts.model_enhanced import UNetGenerator
from scripts.dataset import PrecomputedMelDataset
from torch.utils.data import DataLoader
import pandas as pd

from scripts.common.utils import print_system_time


def load_model(model_path, device):
    model = UNetGenerator().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def safe_mel_to_audio(mel, sr=22050, n_fft=1024, hop_length=256):
    """Convert mel spectrogram to audio with validation checks"""
    try:
        # Clip and normalize mel values
        mel = np.nan_to_num(mel)
        mel = np.clip(mel, -80, 0)  # Reasonable dB range

        # Convert to power spectrogram
        power = librosa.db_to_power(mel)

        # Griffin-Lim reconstruction
        audio = librosa.feature.inverse.mel_to_audio(
            power, sr=sr, n_fft=n_fft, hop_length=hop_length)

        # Validate audio output
        if not np.all(np.isfinite(audio)):
            raise ValueError("Non-finite audio values")
        return audio
    except Exception as e:
        print(f"Audio reconstruction failed: {str(e)}")
        return np.zeros(hop_length * 10)  # Return silent audio on failure


def evaluate_model(model_path, test_loader, device, max_items=1000):
    model = load_model(model_path, device)
    l1_losses, pesq_scores, stoi_scores = [], [], []

    for idx, (noisy_mel, clean_mel) in enumerate(tqdm(test_loader, desc="Evaluating")):
        if idx >= max_items:  # Limit evaluation for testing
            break

        noisy_mel = noisy_mel.to(device)
        clean_mel = clean_mel.to(device)

        with torch.no_grad():
            fake_mel = model(noisy_mel)
            min_T = min(fake_mel.shape[3], clean_mel.shape[3])
            fake_mel = fake_mel[:, :, :, :min_T]
            clean_mel = clean_mel[:, :, :, :min_T]

            # Calculate L1 loss
            l1_loss = torch.nn.functional.l1_loss(fake_mel, clean_mel).item()
            l1_losses.append(l1_loss)

            # Convert to numpy arrays
            fake_mel_np = fake_mel[0, 0].cpu().numpy()
            clean_mel_np = clean_mel[0, 0].cpu().numpy()

            # Reconstruct audio
            fake_audio = safe_mel_to_audio(fake_mel_np)
            clean_audio = safe_mel_to_audio(clean_mel_np)

            # Skip if reconstruction failed
            if len(fake_audio) < 1024 or len(clean_audio) < 1024:
                continue

            try:
                # Resample to 16kHz for PESQ
                fake_audio_16k = librosa.resample(fake_audio, orig_sr=22050, target_sr=16000)
                clean_audio_16k = librosa.resample(clean_audio, orig_sr=22050, target_sr=16000)

                # Calculate metrics
                pesq_score = pesq(16000, clean_audio_16k, fake_audio_16k, 'wb')
                stoi_score = stoi(clean_audio, fake_audio, 22050)

                pesq_scores.append(pesq_score)
                stoi_scores.append(stoi_score)
            except Exception as e:
                print(f"Metric calculation failed: {str(e)}")
                continue

    return {
        "L1_Loss": np.mean(l1_losses) if l1_losses else np.nan,
        "PESQ": np.mean(pesq_scores) if pesq_scores else np.nan,
        "STOI": np.mean(stoi_scores) if stoi_scores else np.nan,
        "n_valid": len(pesq_scores)
    }


if __name__ == "__main__":
    print_system_time()
    # Configuration
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_dir_noisy = "/home/users0/haquefa/data/cv/mels/test/noisy"
    test_dir_clean = "/home/users0/haquefa/data/cv/mels/test/clean"
    model_dir = "/home/users0/haquefa/thesis/models/gan"
    output_csv = "/home/users0/haquefa/data/cv/evaluation_results.csv"

    # Load test data
    test_dataset = PrecomputedMelDataset(test_dir_noisy, test_dir_clean, max_length=512)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Evaluate all folds
    results = {}
    for fold in range(1, 11):
        model_path = os.path.join(model_dir, f"fold_{fold}_best_generator.pth")
        if os.path.exists(model_path):
            print(f"\nEvaluating Fold {fold}...")
            print_system_time()
            results[f"Fold_{fold}"] = evaluate_model(model_path, test_loader, device)

    # Save and display results
    df = pd.DataFrame(results).T
    df.to_csv(output_csv)
    print("\nEvaluation Results:")
    print(df)

    # Identify best model
    if not df.empty:
        best_fold = df["PESQ"].idxmax()
        print(f"\nBest model: {best_fold} with PESQ: {df.loc[best_fold, 'PESQ']:.3f}")