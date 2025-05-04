import os
import torch
import torchaudio
import json
from pathlib import Path
from tqdm import tqdm
from torch.multiprocessing import Process

from scripts.ganbased.train_ddp_enhanced_3 import extract_features
from scripts.model_enhanced import UNetGenerator
from hifi_gan.models import Generator as HiFiGenerator

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7,8"

# ========= Config =========
CHECKPOINT_PATH = "/home/users0/haquefa/thesis/models/checkpoints/0305/latest.pt"
INPUT_DIR = "/home/users0/haquefa/data/cv/links/test/noisy"
OUTPUT_DIR = "/home/users0/haquefa/data/cv/3/hifi/enhanced_wavs"
HIFIGAN_CKPT = "/home/users0/haquefa/thesis/hifi_gan/g_02500000"
HIFIGAN_CONFIG = "/home/users0/haquefa/thesis/hifi_gan/config.json"


# ========= Helper Classes =========
class AttrDict(dict):
    def __getattr__(self, key): return self[key]


def load_hifigan(model_path, config_path, device):
    with open(config_path) as f:
        config = AttrDict(json.load(f))
    model = HiFiGenerator(config).to(device)
    state_dict = torch.load(model_path, map_location=device)
    if "generator" in state_dict:
        state_dict = state_dict["generator"]
    model.load_state_dict(state_dict)
    model.eval()
    return model


def extract_features(waveform, device='cuda'):
    waveform = waveform.to(device)
    if waveform.dim() > 1 and waveform.size(0) > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    mel_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=1024,
        hop_length=256,
        n_mels=80,
        power=1.0
    ).to(device)

    mel_output = torch.log(mel_transform(waveform) + 1e-7)
    return mel_output  # Shape: [1, 80, T']


def enhance_worker(rank, files, checkpoint_path, input_dir, output_dir, hifigan_ckpt, hifigan_config):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    # Load Generator
    model = UNetGenerator().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["generator"])
    model.eval()

    # Load Vocoder
    vocoder = load_hifigan(hifigan_ckpt, hifigan_config, device)
    vocoder.eval()

    os.makedirs(output_dir, exist_ok=True)

    for fname in tqdm(files, desc=f"[GPU {rank}]"):
        try:
            wav_path = os.path.join(input_dir, fname)
            waveform, sr = torchaudio.load(wav_path)
            assert sr == 16000, f"Sample rate {sr} != 16000"

            with torch.no_grad():
                # Feature extraction
                mel = extract_features(waveform, device)  # Shape: [1, 80, T]
                #print(f"[Mel Shape]: {mel.shape}")

                # Generator processing
                mel_input = mel.unsqueeze(0)  # Shape: [1, 1, 80, T]
                enhanced = model(mel_input)  # Shape: [1, 1, 80, T']

                # Post-processing generator output
                enhanced = enhanced.squeeze(0).squeeze(0)  # Shape: [80, T']
                #print(f"[Enhanced Mel Shape]: {enhanced.shape}")

                # Normalize and clamp output
                enhanced = torch.clamp(enhanced, min=-10, max=10)

                # Prepare vocoder input
                vocoder_input = enhanced.unsqueeze(0)  # [1, 80, T']

                # Handle DataParallel if needed
                if hasattr(vocoder, 'module') or isinstance(vocoder, torch.nn.DataParallel):
                    actual_vocoder = vocoder.module
                else:
                    actual_vocoder = vocoder

                # Check vocoder input requirements
                if hasattr(actual_vocoder, 'conv_pre'):
                    weight_shape = actual_vocoder.conv_pre.weight.shape
                    if len(weight_shape) == 3 and weight_shape[1] != 80:
                        vocoder_input = vocoder_input.transpose(1, 2)  # [1, T', 80]

                #print(f"[Vocoder Input Shape]: {vocoder_input.shape}")

                # Vocoding
                wav = vocoder(vocoder_input)

                # Post-process waveform
                if wav.dim() > 2:
                    wav = wav.squeeze(0)
                if wav.dim() > 1:
                    wav = wav.mean(dim=0)  # Mix down to mono if needed

                # Normalize and save
                wav = wav / (wav.abs().max() + 1e-7)
                #print(f"[Output Wave Shape]: {wav.shape}")

                # Save with original filename
                torchaudio.save(
                    os.path.join(output_dir, fname),
                    wav.unsqueeze(0).cpu(),
                    16000,
                    format="wav"
                )

        except Exception as e:
            print(f"\n[GPU {rank}] Error processing {fname}: {str(e)}")
            import traceback
            traceback.print_exc()


def parallel_inference(checkpoint_path, input_dir, output_dir, hifigan_ckpt, hifigan_config):
    files = sorted([f for f in os.listdir(input_dir) if f.endswith(".wav")])
    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} GPUs for processing {len(files)} files")

    # Split files evenly across GPUs
    chunk_size = (len(files) // num_gpus)
    chunks =[files[i * chunk_size:(i + 1) * chunk_size] for i in range(num_gpus)]
    chunks[-1].extend(files[num_gpus * chunk_size:])  # Add remaining files to last chunk

    processes = []
    for rank in range(num_gpus):
        p = Process(
            target=enhance_worker,
            args=(
                rank,
                chunks[rank],
                checkpoint_path,
                input_dir,
                output_dir,
                hifigan_ckpt,
                hifigan_config
            )
        )
    p.start()
    processes.append(p)

    try:
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        print("\nInterrupted. Terminating processes...")
        for p in processes:
            p.terminate()
        for p in processes:
            p.join()
        raise


if __name__ == "__main__":
    print("Starting parallel inference...")
    parallel_inference(
        checkpoint_path=CHECKPOINT_PATH,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        hifigan_ckpt=HIFIGAN_CKPT,
        hifigan_config=HIFIGAN_CONFIG
    )
    print("Inference completed!")