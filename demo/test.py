import mne
import torch

from universal_brain import load_encoder, load_processor

path = mne.datasets.sample.data_path() / "MEG" / "sample" / "sample_audvis_raw.fif"
processor = load_processor("base", device="eeg")
encoder = load_encoder("base", device="eeg")

inputs = processor(path, starts=[0, 8, 16], duration=8)  # three 8-s windows
with torch.no_grad():
    tokens = encoder(**inputs)  # (3 windows, 60 channels x 16 patches, 768)

print("tokens shape:", tokens.shape)

