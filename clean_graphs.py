import torch
from torch_geometric.data import Data
import os

ggi_dir = "examples/data/histology_graphs"
mri_dir = "examples/data/mri_graphs"

def clean_file(path):
    d = torch.load(path)
    if isinstance(d, dict):
        # keep only tensor entries
        tensor_dict = {k: v for k, v in d.items() if isinstance(v, torch.Tensor)}
        data = Data(**tensor_dict)
        torch.save(data, path)
        print(f"Cleaned: {path}")
    else:
        print(f"Skipping {path}, not a dict")

for folder in [ggi_dir, mri_dir]:
    for fname in os.listdir(folder):
        if fname.endswith(".pt"):
            clean_file(os.path.join(folder, fname))
