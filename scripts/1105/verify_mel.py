# Check a saved Mel file
mel = torch.load("path/to/mels/clean/example_0.pt")
print(f"Mel shape: {mel.shape}")  # Should be [80, 188]
print(f"Value range: {mel.min():.2f} to {mel.max():.2f}")  # Should be 0-1

# Visualize
import matplotlib.pyplot as plt
plt.imshow(mel[0], aspect='auto', origin='lower')
plt.colorbar()
plt.show()