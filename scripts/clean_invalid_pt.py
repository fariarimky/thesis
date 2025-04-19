import os
import torch
from multiprocessing import Pool, cpu_count
from tqdm import tqdm


def check_file(file_path):
    try:
        _ = torch.load(file_path, map_location='cpu')
        return (file_path, True)
    except:
        return (file_path, False)


def clean_invalid_pt_files(folder):
    print(f"Checking corrupt files in: {folder}")

    # Collect all .pt files
    file_paths = []
    for root, dirs, files in os.walk(folder):
        for file in files:
            if file.endswith(".pt"):
                file_paths.append(os.path.join(root, file))

    # Process files in parallel
    with Pool(processes=max(1, cpu_count() - 2)) as pool:
        results = list(tqdm(pool.imap(check_file, file_paths), total=len(file_paths)))

    # Identify and remove corrupt files
    corrupt_files = [path for path, is_valid in results if not is_valid]

    for corrupt_file in corrupt_files:
        print(f"Removing corrupt file: {corrupt_file}")
        # Uncomment to actually remove files
        # os.remove(corrupt_file)

    print(f"Found {len(corrupt_files)} corrupt files out of {len(file_paths)}")


if __name__ == "__main__":
    folders = [
        "/home/users0/haquefa/data/cv/mels/train/noisy",
        "/home/users0/haquefa/data/cv/mels/train/clean",
        "/home/users0/haquefa/data/cv/mels/test/noisy",
        "/home/users0/haquefa/data/cv/mels/test/clean"
    ]

    for folder in folders:
        clean_invalid_pt_files(folder)