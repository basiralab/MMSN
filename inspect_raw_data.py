import os
import torch
import pandas as pd

# Paths
labels_csv = "examples/labels.csv"
ggi_dir = "examples/data/histology_graphs"
mri_dir = "examples/data/mri_graphs"

# Load the labels to get donor IDs
df = pd.read_csv(labels_csv)
print(f"Available donors: {list(df['donor_prefix'])}")

# Pick the first few donors to inspect
donor_ids = df['donor_prefix'].head(3).tolist()

for donor_id in donor_ids:
    print(f"\n{'='*50}")
    print(f"INSPECTING DONOR: {donor_id}")
    print(f"{'='*50}")
    
    ggi_path = os.path.join(ggi_dir, f"{donor_id}_processed.pt")
    mri_path = os.path.join(mri_dir, f"{donor_id}_processed.pt")
    
    print(f"GGI path: {ggi_path}")
    print(f"MRI path: {mri_path}")
    print(f"GGI file exists: {os.path.exists(ggi_path)}")
    print(f"MRI file exists: {os.path.exists(mri_path)}")
    
    # Inspect GGI file
    if os.path.exists(ggi_path):
        print(f"\n--- RAW GGI DATA for {donor_id} ---")
        try:
            raw_ggi = torch.load(ggi_path, weights_only=False)
            print(f"Type: {type(raw_ggi)}")
            
            if isinstance(raw_ggi, dict):
                print(f"Keys: {list(raw_ggi.keys())}")
                for k, v in raw_ggi.items():
                    print(f"  {k}: {type(v)}")
                    if hasattr(v, 'shape'):
                        print(f"    Shape: {v.shape}")
                    elif isinstance(v, (list, tuple)):
                        print(f"    Length: {len(v)}")
                    elif isinstance(v, dict):
                        print(f"    Dict keys: {list(v.keys())}")
            else:
                print(f"Not a dict. Dir: {[attr for attr in dir(raw_ggi) if not attr.startswith('_')]}")
                
        except Exception as e:
            print(f"Error loading GGI: {e}")
    else:
        print(f"GGI file not found: {ggi_path}")
    
    # Inspect MRI file
    if os.path.exists(mri_path):
        print(f"\n--- RAW MRI DATA for {donor_id} ---")
        try:
            raw_mri = torch.load(mri_path, weights_only=False)
            print(f"Type: {type(raw_mri)}")
            
            if isinstance(raw_mri, dict):
                print(f"Keys: {list(raw_mri.keys())}")
                for k, v in raw_mri.items():
                    print(f"  {k}: {type(v)}")
                    if hasattr(v, 'shape'):
                        print(f"    Shape: {v.shape}")
                    elif isinstance(v, (list, tuple)):
                        print(f"    Length: {len(v)}")
                    elif isinstance(v, dict):
                        print(f"    Dict keys: {list(v.keys())}")
                        if len(v) < 10:  # Only show contents if small dict
                            for dk, dv in v.items():
                                print(f"      {dk}: {type(dv)}")
            else:
                print(f"Not a dict. Dir: {[attr for attr in dir(raw_mri) if not attr.startswith('_')]}")
                
        except Exception as e:
            print(f"Error loading MRI: {e}")
    else:
        print(f"MRI file not found: {mri_path}")

print(f"\n{'='*50}")
print("INSPECTION COMPLETE")
print(f"{'='*50}")