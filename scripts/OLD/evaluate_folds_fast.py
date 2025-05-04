import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # Force only GPU 0 to be available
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
from scripts.common.utils import print_system_time
import gc


class Config:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    batch_size = 512
    num_workers = 16
    max_workers = 32
    sr = 16000
    n_fft = 1024
    hop_length = 256
    n_mels = 80
    min_audio_length = 0.5  # seconds
    max_mel_length = 512  # matches training

torch.cuda.set_device(0)

def load_model(model_path):
    """Load generator model with validation"""
    try:
        torch.cuda.empty_cache()
        model = UNetGenerator().to(Config.device)
        state_dict = torch.load(model_path, map_location=Config.device)
        model.load_state_dict(state_dict)
        model.eval()

        print(f"Model loaded on {Config.device}")
        print(f"GPU Memory Allocated: {torch.cuda.memory_allocated(0) / 1e9:.2f}GB")
        print(f"GPU Memory Cached: {torch.cuda.memory_reserved(0) / 1e9:.2f}GB")

        return model
    except Exception as e:
        print(f"❌ Error loading {model_path}: {str(e)}")
        return None


def safe_mel_to_audio(mel, plot_sample=False):
    """Robust mel-to-audio conversion without verbose parameter"""
    try:
        # 1. Ensure proper dtype (float32)
        mel = mel.astype(np.float32) if isinstance(mel, np.ndarray) else mel.float().cpu().numpy()

        if np.max(mel) - np.min(mel) < 1e-6:
            mel = mel + np.random.normal(0, 1e-6, mel.shape)

        # Clip to reasonable dB range (-80 to 0 dB)
        mel = np.clip(mel, -80, 0)
        power = librosa.db_to_power(mel)

        # Debug plot
        if plot_sample:
            plt.figure(figsize=(10, 4))
            plt.imshow(mel, aspect='auto', origin='lower')
            plt.colorbar()
            plt.title("Generated Mel-Spectrogram")
            plt.savefig("sample_mel.png", bbox_inches='tight')
            plt.close()

        audio = librosa.feature.inverse.mel_to_audio(
            power,
            sr=Config.sr,
            n_fft=Config.n_fft,
            hop_length=Config.hop_length,
            n_iter=32,
            fmin=50,
            fmax=8000,
            center=False
        )

        if not np.isfinite(audio).all() or np.all(audio == 0):
            return None

        return audio
    except Exception as e:
        print(f"❌ Audio reconstruction failed: {str(e)}")
        return None


def is_valid_audio(audio, sr):
    """Check if audio is valid for PESQ and STOI"""
    if audio is None:
        return False
    if not np.isfinite(audio).all():
        return False
    if np.allclose(audio, 0, atol=1e-5):
        return False
    if len(audio) < int(Config.min_audio_length * sr):
        return False
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-4:
        return False
    return True


def calculate_metrics(fake_mel, clean_mel, bad_samples_log, idx):
    try:
        fake_audio = safe_mel_to_audio(fake_mel)
        clean_audio = safe_mel_to_audio(clean_mel)

        if not (is_valid_audio(fake_audio, Config.sr) and is_valid_audio(clean_audio, Config.sr)):
            bad_samples_log.append({"index": idx, "reason": "Invalid original audio"})
            return None, None

        # Resample for PESQ
        fake_16k = librosa.resample(fake_audio, orig_sr=Config.sr, target_sr=16000)
        clean_16k = librosa.resample(clean_audio, orig_sr=Config.sr, target_sr=16000)

        if not (is_valid_audio(fake_16k, 16000) and is_valid_audio(clean_16k, 16000)):
            bad_samples_log.append({"index": idx, "reason": "Invalid resampled audio"})
            return None, None

        pesq_score = pesq(16000, clean_16k, fake_16k, 'wb')
        stoi_score = stoi(clean_audio, fake_audio, Config.sr)

        return pesq_score, stoi_score
    except Exception as e:
        bad_samples_log.append({"index": idx, "reason": str(e)})
        return None, None


def process_batch(batch, model):
    noisy_mels, clean_mels = batch
    noisy_mels = noisy_mels.to(Config.device, non_blocking=True)
    clean_mels = clean_mels.to(Config.device, non_blocking=True)

    with torch.no_grad(), torch.cuda.amp.autocast():
        fake_mels = model(noisy_mels)
        min_T = min(fake_mels.shape[3], clean_mels.shape[3])
        fake_mels = fake_mels[:, :, :, :min_T]
        clean_mels = clean_mels[:, :, :, :min_T]

    return fake_mels, clean_mels


def evaluate_model(model_path, test_loader, fold):
    model = load_model(model_path)
    if model is None:
        return None

    l1_losses, pesq_scores, stoi_scores = [], [], []
    bad_samples_log = []

    with ThreadPoolExecutor(max_workers=Config.max_workers) as executor:
        for batch_idx, batch in enumerate(tqdm(test_loader)):
            fake_mels, clean_mels = process_batch(batch, model)

            l1_losses.extend([
                F.l1_loss(f, c).item()
                for f, c in zip(fake_mels, clean_mels)
            ])

            if batch_idx == 0:
                sample_mel = fake_mels[0, 0].cpu().numpy()
                print(f"\nSample mel stats - Min: {sample_mel.min():.2f}, Max: {sample_mel.max():.2f}, Mean: {sample_mel.mean():.2f}")
                safe_mel_to_audio(sample_mel, plot_sample=True)

            # Submit metric calculations
            futures = []
            for i in range(fake_mels.shape[0]):
                futures.append(executor.submit(
                    calculate_metrics,
                    fake_mels[i, 0].cpu().numpy(),
                    clean_mels[i, 0].cpu().numpy(),
                    bad_samples_log,
                    batch_idx * Config.batch_size + i
                ))

            # Collect results
            for future in futures:
                pesq, stoi_val = future.result()
                if pesq is not None:
                    pesq_scores.append(pesq)
                    stoi_scores.append(stoi_val)

            if batch_idx % 100 == 0:
                torch.cuda.empty_cache()
                gc.collect()

    # Save bad samples
    bad_log_path = f"/home/users0/haquefa/data/cv/bad_samples_fold{fold}.csv"
    pd.DataFrame(bad_samples_log).to_csv(bad_log_path, index=False)

    print(f"\n📄 Bad samples for fold {fold} saved to {bad_log_path}")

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
    torch.cuda.empty_cache()

    # Dataset
    test_dataset = PrecomputedMelDataset(
        "/home/users0/haquefa/data/cv/mels/test/noisy",
        "/home/users0/haquefa/data/cv/mels/test/clean",
        max_length=Config.max_mel_length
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
            results[f"Fold_{fold}"] = evaluate_model(model_path, test_loader, fold)
            torch.cuda.empty_cache()

    # Save results
    df = pd.DataFrame(results).T
    output_csv = "/home/users0/haquefa/data/cv/evaluation_results_optimized.csv"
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
