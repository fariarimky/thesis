import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from tqdm import tqdm

# === CONFIG ===
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
WIN_LENGTH = 1024
N_MELS = 80
LOG_OFFSET = 1e-7

# === Input paths
CV_MP3_ROOT = "/home/users0/haquefa/data/cv/en/clips"
CV_VALIDATED_TSV = "/home/users0/haquefa/data/cv/en/validated.tsv"
LS_MP3_ROOT = "/home/users0/haquefa/data/LibriSpeech/mp3"

# === Output paths
OUTPUT_WAV_DIR = "/home/users0/haquefa/data/hifigan/train/wav"
OUTPUT_MEL_DIR = "/home/users0/haquefa/data/hifigan/train/mel"
TRAIN_LIST_PATH = "/home/users0/haquefa/data/hifigan/train/train.txt"

os.makedirs(OUTPUT_WAV_DIR, exist_ok=True)
os.makedirs(OUTPUT_MEL_DIR, exist_ok=True)

# === Load validated.tsv for CV
df_validated = pd.read_csv(CV_VALIDATED_TSV, sep="\t")
valid_cv_files = set(df_validated["path"].tolist())

# === Collect MP3 paths (recursively)
def find_mp3_files(base_dir, prefix, filter_set=None):
    files = []
    for root, _, filenames in os.walk(base_dir):
        for fname in filenames:
            if fname.endswith(".mp3"):
                if filter_set and fname not in filter_set:
                    continue
                rel_path = os.path.relpath(os.path.join(root, fname), base_dir)
                id_base = prefix + rel_path.replace("/", "_").replace("\\", "_").replace(".mp3", "")
                files.append((os.path.join(root, fname), id_base))
    return files

# === Processing one MP3 to WAV + mel
def convert_one(mp3_path_and_base):
    import torch
    import torchaudio
    import torchaudio.transforms as T
    from pydub import AudioSegment

    mp3_path, out_base_name = mp3_path_and_base
    try:
        SAMPLE_RATE = 16000
        N_FFT = 1024
        HOP_LENGTH = 256
        WIN_LENGTH = 1024
        N_MELS = 80
        LOG_OFFSET = 1e-7

        mel_transform = T.MelSpectrogram(
            sample_rate=SAMPLE_RATE,
            n_fft=N_FFT,
            win_length=WIN_LENGTH,
            hop_length=HOP_LENGTH,
            n_mels=N_MELS,
            power=1.0,
        )

        # Convert MP3 to WAV
        audio = AudioSegment.from_file(mp3_path)
        audio = audio.set_frame_rate(SAMPLE_RATE).set_channels(1).set_sample_width(2)
        wav_path = os.path.join(OUTPUT_WAV_DIR, f"{out_base_name}.wav")
        audio.export(wav_path, format="wav")

        # Load WAV
        waveform, sr = torchaudio.load(wav_path)
        if sr != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)

        # Compute mel
        mel = mel_transform(waveform)
        mel = torch.log(mel + LOG_OFFSET).squeeze(0)  # shape: [80, T]
        mel_path = os.path.join(OUTPUT_MEL_DIR, f"{out_base_name}.pt")
        torch.save(mel, mel_path)

        return f"{wav_path}|{mel_path}"

    except Exception as e:
        return f"# ERROR: {mp3_path} → {e}"


# === Main logic
if __name__ == "__main__":
    print("Collecting MP3 files...")

    cv_tasks = find_mp3_files(CV_MP3_ROOT, "cv_", filter_set=valid_cv_files)
    ls_tasks = find_mp3_files(LS_MP3_ROOT, "ls_")
    all_tasks = cv_tasks + ls_tasks

    print(f"Total files to process: {len(all_tasks)}")

    with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
        results = list(tqdm(executor.map(convert_one, all_tasks), total=len(all_tasks)))

    # Write valid entries to train.txt
    valid_lines = [r for r in results if not r.startswith("# ERROR")]
    with open(TRAIN_LIST_PATH, "w") as f:
        f.write("\n".join(valid_lines))

    print(f"\n✅ Done! {len(valid_lines)} valid pairs saved to: {TRAIN_LIST_PATH}")
