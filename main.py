# This is a sample Python script.

# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.
import torch
import torchaudio
import librosa
import transformers
import tempfile

def print_hi(name):
    print(f'Hi, {name}')  # Press Strg+F8 to toggle the breakpoint.

    print("PyTorch Version:", torch.__version__)
    print("Torchaudio Version:", torchaudio.__version__)
    print("Librosa Version:", librosa.__version__)
    print("Transformers Version:", transformers.__version__)
    print("Temd dir: ",tempfile.gettempdir())
    if torch.cuda.is_available():
        print("CUDA is available:",torch.cuda.is_available())
        num_gpus = torch.cuda.device_count()
        print("Number of GPUs:", num_gpus)
        for i in range(num_gpus):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("CUDA is not available.")
# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
