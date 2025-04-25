import os
import torch
import numpy as np
import librosa
import soundfile as sf
from tqdm import tqdm
from pesq import pesq
from pystoi import stoi
from concurrent.futures import ThreadPoolExecutor
from torch.utils.data import DataLoader
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn.functional as F
from scripts.dataset import PrecomputedMelDataset
from scripts.model_enhanced import UNetGenerator
from scripts.utils import print_system_time


class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 512
    num_workers = 16
    max_workers = 32
    sr = 16000
    n_fft = 1024
    hop_length = 256
    n_mels = 80
    min_audio_length = 0.5  # seconds


def load_model(model_path):
    """Load generator model with validation"""
    try:
        model = UNetGenerator().to(Config.device)
        state_dict = torch.load(model_path, map_location=Config.device)
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception as e:
        print(f"❌ Error loading {model_path}: {str(e)}")
        return None


def safe_mel_to_audio(mel, plot_sample=False):
    """Robust mel-to-audio conversion without verbose parameter"""
    try:
        # 1. Ensure proper dtype (float32)
        mel = mel.astype(np.float32) if isinstance(mel, np.ndarray) else mel.float().cpu().numpy()

        # 2. Validate input range
        if np.max(mel) - np.min(mel) < 1e-6:  # Check for flat/empty spectrogram
            print("⚠️ Flat/empty mel-spectrogram detected")
            return None

        # Clip to reasonable dB range (-80 to 0 dB)
        mel = np.clip(mel, -80, 0)

        # Debug plot
        if plot_sample:
            plt.figure(figsize=(10, 4))
            plt.imshow(mel, aspect='auto', origin='lower')
            plt.colorbar()
            plt.title("Generated Mel-Spectrogram")
            plt.savefig("sample_mel.png", bbox_inches='tight')
            plt.close()

        # Convert to power spectrogram
        power = librosa.db_to_power(mel)

        # Reconstruct audio - REMOVED VERBOSE PARAM
        audio = librosa.feature.inverse.mel_to_audio(
            power,
            sr=Config.sr,
            n_fft=Config.n_fft,
            hop_length=Config.hop_length
        )

        # Output validation
        if not np.isfinite(audio).all():
            print("❌ Non-finite values in audio")
            return None

        if np.all(audio == 0):
            print("⚠️ Silent audio generated")
            return None

        return audio
    except Exception as e:
        print(f"❌ Audio reconstruction failed: {str(e)}")
        return None


def calculate_metrics(fake_mel, clean_mel):
    """Calculate metrics for one audio pair with validation"""
    try:
        fake_audio = safe_mel_to_audio(fake_mel)
        clean_audio = safe_mel_to_audio(clean_mel)

        # Validate audio
        if fake_audio is None or clean_audio is None:
            return None, None

        min_samples = int(Config.min_audio_length * Config.sr)
        if len(fake_audio) < min_samples or len(clean_audio) < min_samples:
            print(f"⚠️ Audio too short: {len(fake_audio) / Config.sr:.2f}s")
            return None, None

        # Resample for PESQ
        fake_16k = librosa.resample(fake_audio, orig_sr=Config.sr, target_sr=16000)
        clean_16k = librosa.resample(clean_audio, orig_sr=Config.sr, target_sr=16000)

        return (
            pesq(16000, clean_16k, fake_16k, 'wb'),
            stoi(clean_audio, fake_audio, Config.sr)
        )
    except Exception as e:
        print(f"❌ Metric calculation failed: {str(e)}")
        return None, None


def evaluate_model(model_path, test_loader):
    """Main evaluation function with robust error handling"""
    model = load_model(model_path)
    if model is None:
        return None

    l1_losses, pesq_scores, stoi_scores = [], [], []

    with ThreadPoolExecutor(max_workers=Config.max_workers) as executor:
        for batch_idx, (noisy_mels, clean_mels) in enumerate(tqdm(test_loader)):
            noisy_mels = noisy_mels.to(Config.device)
            clean_mels = clean_mels.to(Config.device)

            with torch.no_grad(), torch.cuda.amp.autocast():
                fake_mels = model(noisy_mels)
                min_T = min(fake_mels.shape[3], clean_mels.shape[3])
                fake_mels = fake_mels[:, :, :, :min_T]
                clean_mels = clean_mels[:, :, :, :min_T]

                # Calculate L1 losses
                l1_losses.extend([
                    F.l1_loss(f, c).item()
                    for f, c in zip(fake_mels, clean_mels)
                ])

                # Debug first sample
                if batch_idx == 0:
                    sample_mel = fake_mels[0, 0].cpu().numpy()
                    print(
                        f"\nSample mel stats - Min: {sample_mel.min():.2f}, Max: {sample_mel.max():.2f}, Mean: {sample_mel.mean():.2f}")
                    safe_mel_to_audio(sample_mel, plot_sample=True)

            # Submit metric calculations
            futures = []
            for i in range(fake_mels.shape[0]):
                futures.append(executor.submit(
                    calculate_metrics,
                    fake_mels[i, 0].cpu().numpy(),
                    clean_mels[i, 0].cpu().numpy()
                ))

            # Collect results
            for future in futures:
                pesq, stoi = future.result()
                if pesq is not None:
                    pesq_scores.append(pesq)
                    stoi_scores.append(stoi)

    return {
        "L1_Loss": np.mean(l1_losses) if l1_losses else np.nan,
        "PESQ": np.mean(pesq_scores) if pesq_scores else np.nan,
        "STOI": np.mean(stoi_scores) if stoi_scores else np.nan,
        "n_evaluated": len(pesq_scores)
    }


if __name__ == "__main__":
    print_system_time()

    # Setup
    torch.backends.cudnn.benchmark = True
    torch.set_grad_enabled(False)

    # Dataset
    test_dataset = PrecomputedMelDataset(
        "/home/users0/haquefa/data/cv/mels/test/noisy",
        "/home/users0/haquefa/data/cv/mels/test/clean",
        max_length=512
    )
    print(f"🔍 Found {len(test_dataset)} test files")

    # DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        num_workers=Config.num_workers,
        pin_memory=True,
        persistent_workers=True
    )

    # Evaluate all folds
    results = {}
    model_dir = "/home/users0/haquefa/thesis/models/gan"

    for fold in range(1, 11):
        print_system_time()
        model_path = os.path.join(model_dir, f"fold_{fold}_best_generator.pth")
        if os.path.exists(model_path):
            print(f"\n🔧 Evaluating Fold {fold}...")
            results[f"Fold_{fold}"] = evaluate_model(model_path, test_loader)

    # Save results
    df = pd.DataFrame(results).T
    output_csv = "/home/users0/haquefa/data/cv/evaluation_results_fixed.csv"
    df.to_csv(output_csv)

    print("\n📊 Evaluation Results:")
    print(df)

    # Best model selection
    if not df.empty:
        if not df["PESQ"].isna().all():
            best_fold = df["PESQ"].idxmax()
            print(f"\n🏆 Best model: {best_fold} with PESQ: {df.loc[best_fold, 'PESQ']:.3f}")
        else:
            print("\n⚠️ No valid PESQ scores - using L1 loss instead")
            best_fold = df["L1_Loss"].idxmin()
            print(f"🏆 Best model: {best_fold} with L1 Loss: {df.loc[best_fold, 'L1_Loss']:.5f}")

    print(f"\n✅ Results saved to {output_csv}")