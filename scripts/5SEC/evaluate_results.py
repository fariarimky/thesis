import os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from scipy.io.wavfile import read as wav_read
from pesq import pesq
from pystoi import stoi
import torchaudio
import logging

def setup_logging_and_csv(base_path):
    log_file = os.path.join(base_path, "evaluation.log")
    csv_file = os.path.join(base_path, "evaluation_results.csv")

    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    if not os.path.exists(csv_file):
        pd.DataFrame(columns=[
            "filename", "PESQ_Noisy", "STOI_Noisy",
            "PESQ_Enhanced", "STOI_Enhanced",
            "Delta_PESQ", "Delta_STOI", "SNR_dB", "Set"
        ]).to_csv(csv_file, index=False)
    return csv_file

def evaluate_folder(clean_dir, enhanced_dir, noisy_dir, sample_rate=16000):
    results = []
    for file in tqdm(os.listdir(clean_dir)):
        if not file.endswith(".wav"):
            continue

        clean_path = os.path.join(clean_dir, file)
        enhanced_path = os.path.join(enhanced_dir, file)
        noisy_path = os.path.join(noisy_dir, file)

        if not os.path.exists(enhanced_path) or not os.path.exists(noisy_path):
            continue

        try:
            sr_c, clean = wav_read(clean_path)
            sr_e, enhanced = wav_read(enhanced_path)
            sr_n, noisy = wav_read(noisy_path)

            clean = torch.tensor(clean, dtype=torch.float32)
            enhanced = torch.tensor(enhanced, dtype=torch.float32)
            noisy = torch.tensor(noisy, dtype=torch.float32)

            if sr_c != sample_rate:
                clean = torchaudio.functional.resample(clean, sr_c, sample_rate)
            if sr_e != sample_rate:
                enhanced = torchaudio.functional.resample(enhanced, sr_e, sample_rate)
            if sr_n != sample_rate:
                noisy = torchaudio.functional.resample(noisy, sr_n, sample_rate)

            min_len = min(clean.shape[-1], enhanced.shape[-1], noisy.shape[-1])
            clean = clean[:min_len]
            enhanced = enhanced[:min_len]
            noisy = noisy[:min_len]

            clean /= torch.max(torch.abs(clean))
            enhanced /= torch.max(torch.abs(enhanced))
            noisy /= torch.max(torch.abs(noisy))

            pesq_noisy = pesq(sample_rate, clean.numpy(), noisy.numpy(), 'wb')
            stoi_noisy = stoi(clean.numpy(), noisy.numpy(), sample_rate, extended=False)

            pesq_enh = pesq(sample_rate, clean.numpy(), enhanced.numpy(), 'wb')
            stoi_enh = stoi(clean.numpy(), enhanced.numpy(), sample_rate, extended=False)

            noise = noisy - clean
            snr = 10 * torch.log10(torch.sum(clean ** 2) / (torch.sum(noise ** 2) + 1e-9))

            results.append({
                "filename": file,
                "PESQ_Noisy": pesq_noisy,
                "STOI_Noisy": stoi_noisy,
                "PESQ_Enhanced": pesq_enh,
                "STOI_Enhanced": stoi_enh,
                "Delta_PESQ": pesq_enh - pesq_noisy,
                "Delta_STOI": stoi_enh - stoi_noisy,
                "SNR_dB": snr.item()
            })

        except Exception as e:
            logging.error(f"Failed: {file}, Reason: {e}")
    return pd.DataFrame(results)


def main():
    base = "/home/users0/haquefa/data"
    csv_file = setup_logging_and_csv(base)

    paths = {
        "CV_3sec": ("cv/split/test/clean", "cv/split/test/enhanced_wav", "cv/split/test/noisy"),
        "CV_5sec": ("cv/5sec/test/clean_voice", "cv/5sec/test/enhanced_wav", "cv/5sec/test/noisy_voice"),
        "LS_3sec": ("LibriSpeech/split/test/clean", "LibriSpeech/split/test/enhanced_wav", "LibriSpeech/split/test/noisy"),
        "LS_5sec": ("LibriSpeech/5sec/test/clean_voice", "LibriSpeech/5sec/test/enhanced_wav", "LibriSpeech/5sec/test/noisy_voice")
    }

    for name, (clean_rel, enh_rel, noisy_rel) in paths.items():
        logging.info(f"Evaluating {name}...")
        clean_path = os.path.join(base, clean_rel)
        enhanced_path = os.path.join(base, enh_rel)
        noisy_path = os.path.join(base, noisy_rel)

        df = evaluate_folder(clean_path, enhanced_path, noisy_path)
        df["Set"] = name

        df.to_csv(csv_file, mode='a', header=False, index=False)
        logging.info(f"✅ Appended results for {name} to {csv_file}")

if __name__ == "__main__":
    main()
