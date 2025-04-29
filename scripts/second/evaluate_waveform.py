import os
import torch
import torchaudio
import numpy as np
from pesq import pesq
from pystoi import stoi
import soundfile as sf
from tqdm import tqdm
import json
from datetime import datetime

from scripts.second.train_wavform import WaveformUNet, WaveformDataset

# Configuration
CONFIG = {
    "model_path": "/home/users0/haquefa/thesis/models/waveform/best_model.pth",
    "noisy_dir": "/home/users0/haquefa/data/cv/links/test/noisy",
    "clean_dir": "/home/users0/haquefa/data/cv/links/test/clean",
    "output_dir": "/home/users0/haquefa/data/cv/waveform_eval_results",
    "sample_rate": 16000,
    "max_length": 16000 * 5,  # 5 seconds
    "batch_size": 16,
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}


# Load the model
def load_model():
    model = WaveformUNet()
    model.load_state_dict(torch.load(CONFIG["model_path"]))
    model = model.to(CONFIG["device"])
    model.eval()
    return model


# Evaluation function
def evaluate():
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    model = load_model()
    dataset = WaveformDataset(
        CONFIG["noisy_dir"],
        CONFIG["clean_dir"],
        CONFIG["max_length"],
        CONFIG["sample_rate"]
    )

    loader = DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=4
    )

    metrics = {
        "pesq": [],
        "stoi": [],
        "filenames": []
    }

    with torch.no_grad():
        for noisy, clean, filenames in tqdm(loader, desc="Evaluating"):
            noisy = noisy.to(CONFIG["device"])
            clean = clean.to(CONFIG["device"])

            enhanced = model(noisy)

            # Move to CPU for metric calculation
            enhanced = enhanced.cpu().numpy()
            clean = clean.cpu().numpy()

            for i in range(enhanced.shape[0]):
                # Skip if audio is silent
                if np.max(np.abs(enhanced[i])) < 0.01:
                    print(f"Warning: Silent audio detected for {filenames[i]}")
                    continue

                try:
                    # Calculate metrics
                    pesq_val = pesq(
                        CONFIG["sample_rate"],
                        np.clip(clean[i].squeeze(), -1, 1),
                        np.clip(enhanced[i].squeeze(), -1, 1),
                        'wb'
                    )
                    stoi_val = stoi(
                        np.clip(clean[i].squeeze(), -1, 1),
                        np.clip(enhanced[i].squeeze(), -1, 1),
                        CONFIG["sample_rate"]
                    )

                    metrics["pesq"].append(pesq_val)
                    metrics["stoi"].append(stoi_val)
                    metrics["filenames"].append(filenames[i])

                    # Save enhanced audio
                    sf.write(
                        os.path.join(CONFIG["output_dir"], filenames[i]),
                        np.clip(enhanced[i].squeeze(), -1, 1),
                        CONFIG["sample_rate"]
                    )
                except Exception as e:
                    print(f"Error processing {filenames[i]}: {str(e)}")

    # Save metrics
    results = {
        "timestamp": datetime.now().isoformat(),
        "config": CONFIG,
        "metrics": {
            "pesq_mean": float(np.nanmean(metrics["pesq"])),
            "pesq_std": float(np.nanstd(metrics["pesq"])),
            "stoi_mean": float(np.nanmean(metrics["stoi"])),
            "stoi_std": float(np.nanstd(metrics["stoi"])),
            "num_samples": len(metrics["pesq"]),
            "num_failed": len([x for x in metrics["pesq"] if np.isnan(x)])
        },
        "detailed_results": [
            {
                "filename": metrics["filenames"][i],
                "pesq": float(metrics["pesq"][i]),
                "stoi": float(metrics["stoi"][i])
            } for i in range(len(metrics["pesq"]))
        ]
    }

    with open(os.path.join(CONFIG["output_dir"], "results.json"), 'w') as f:
        json.dump(results, f, indent=2)

    print("\nEvaluation complete!")
    print(f"PESQ: {results['metrics']['pesq_mean']:.3f} ± {results['metrics']['pesq_std']:.3f}")
    print(f"STOI: {results['metrics']['stoi_mean']:.3f} ± {results['metrics']['stoi_std']:.3f}")
    print(f"Processed {results['metrics']['num_samples']} samples")
    print(f"Failed samples: {results['metrics']['num_failed']}")


if __name__ == "__main__":
    evaluate()