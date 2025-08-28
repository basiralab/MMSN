import os
import torch
import pandas as pd
from torch.utils.data import DataLoader

from mmsn.models.mmsn import SheafNew7
from mmsn.data.dataset import PairedGraphDataset, custom_collate_with_histology
from mmsn.training.trainer import train_sheaf
from mmsn.training.evaluation import evaluate_sheaf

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

sample = dataset[0]

# Add this after: sample = dataset[0]
print("=== DEBUGGING GGI DATA ===")
ggi_data = sample['ggi']
print("GGI keys:", list(ggi_data.keys()))  # Note the () to call the method
for key in ggi_data.keys():
    value = ggi_data[key]
    print(f"  {key}: {type(value)} - shape: {getattr(value, 'shape', 'no shape')}")

if hasattr(ggi_data, 'meta'):
    print("GGI meta:", ggi_data.meta)

print("\n=== DEBUGGING MRI DATA ===")
mri_data = sample['mri']
print("MRI keys:", list(mri_data.keys()))  # Note the () to call the method
for key in mri_data.keys():
    value = mri_data[key]
    print(f"  {key}: {type(value)} - shape: {getattr(value, 'shape', 'no shape')}")

if hasattr(mri_data, 'meta'):
    print("MRI meta:", mri_data.meta)

# Split dataset into train/test
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    collate_fn=custom_collate_with_histology
)

test_loader = DataLoader(
    test_dataset,
    batch_size=2,
    shuffle=False,
    collate_fn=custom_collate_with_histology
)

# -----------------------------
# Initialize model
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SheafNew7(
    mri_in_channels=56,       # adjust to your node features
    histo_in_channels=512,
    sheaf_channels=32,
    out_channels=4,           # number of classes
    max_mri_regions=3,
    max_histo_regions=10
).to(device)

# Optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# -----------------------------
# Training loop (1 epoch for demo)
# -----------------------------
print("=== Training ===")
avg_loss, acc, sens, spec, f1_macro_score, f1_micro_score = train_sheaf(
    model, train_loader, optimizer, num_classes=4, alpha=0.1
)
print(f"Train Loss: {avg_loss:.4f}, Acc: {acc:.4f}, F1 Macro: {f1_macro_score:.4f}")

# -----------------------------
# Evaluation
# -----------------------------
print("=== Evaluation ===")
avg_loss, acc, sens, spec, f1_macro_score, f1_micro_score, all_labels, all_preds, all_outputs = evaluate_sheaf(
    model, test_loader, num_classes=4, alpha=0.1, return_feats=True
)
print(f"Test Loss: {avg_loss:.4f}, Acc: {acc:.4f}, F1 Macro: {f1_macro_score:.4f}")
