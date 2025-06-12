import torch
import os


def inspect_pt_file(file_path):
    """
    Loads a .pt file and prints its keys and tensor shapes/types.
    """
    try:
        data = torch.load(file_path, map_location='cpu')  # map_location='cpu' is good practice for loading
        print(f"--- Contents of {os.path.basename(file_path)} ---")
        if isinstance(data, dict):
            for key, value in data.items():
                if torch.is_tensor(value):
                    print(f"Key: '{key}' | Type: Tensor | Shape: {value.shape} | Dtype: {value.dtype}")
                else:
                    print(f"Key: '{key}' | Type: {type(value)}")
            print("-" * (len(os.path.basename(file_path)) + 20))  # Adjust separator length
        elif torch.is_tensor(data):
            print(f"Content is a single tensor: | Shape: {data.shape} | Dtype: {data.dtype}")
            print("-" * (len(os.path.basename(file_path)) + 20))
        else:
            print(f"Content is of type: {type(data)}")
            print(f"Value: {data}")
            print("-" * (len(os.path.basename(file_path)) + 20))
    except Exception as e:
        print(f"Error loading {file_path}: {e}")

if __name__ == "__main__":
    # Replace 'pt' with the actual path to your file if it's not in the same directory
    file_to_read = '/home/users0/haquefa/data/cv/5sec/test/mel_pairs/common_voice_en_178_0.pt'
    inspect_pt_file(file_to_read)