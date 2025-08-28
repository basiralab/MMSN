import torch
import pandas as pd
from torch.utils.data import DataLoader

from mmsn.models.mmsn import SheafNew7
from mmsn.data.dataset import PairedGraphDataset, custom_collate_with_histology

# -----------------------------
# Paths
# -----------------------------
labels_csv = "examples/labels.csv"
ggi_dir = "examples/data/histology_graphs"
mri_dir = "examples/data/mri_graphs"

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv(labels_csv)
dataset = PairedGraphDataset(ggi_dir=ggi_dir, mri_dir=mri_dir, df=df)

# Take a small subset for testing
test_subset = torch.utils.data.Subset(dataset, range(min(2, len(dataset))))

# -----------------------------
# DataLoader
# -----------------------------
loader = DataLoader(
    test_subset,
    batch_size=2,
    collate_fn=custom_collate_with_histology
)

# -----------------------------
# Model
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SheafNew7(
    mri_in_channels=56,  # adjust if your node features are different
    histo_in_channels=512,
    sheaf_channels=32,
    out_channels=4,
    max_mri_regions=3,
    max_histo_regions=10
).to(device)

model.eval()  # disable dropout, etc.

# -----------------------------
# Forward pass
# -----------------------------
with torch.no_grad():
    for batch in loader:
        # 🔧 FIX: Unpack dictionary instead of tuple
        mri_data = batch['mri']
        histo_data = batch['histo']  # This is your histology data
        labels = batch['labels']
        outputs = model(mri_data, histo_data)
        print("Logits:", outputs['logits'])
        print("Sheaf Loss:", outputs['sheaf_loss'])
        print("Labels:", labels)
        break  # only one batch is enough for testing
