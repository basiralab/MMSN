from torch_geometric.data import Data, Batch
import torch
from torch.utils.data import Dataset
import os

class PairedGraphDataset(Dataset):
    def __init__(self, ggi_dir, mri_dir, df):
        self.ggi_dir = ggi_dir
        self.mri_dir = mri_dir
        self.df = df.set_index("donor_prefix")
        self.label_cols = ['Classical', 'Neural', 'Mesenchymal', 'Proneural']

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        donor_id = self.df.index[idx]

        ggi_path = os.path.join(self.ggi_dir, f"{donor_id}_processed.pt")
        mri_path = os.path.join(self.mri_dir, f"{donor_id}_processed.pt")

        # Load the data
        ggi_raw_data = torch.load(ggi_path, weights_only=False)
        mri_data = torch.load(mri_path, weights_only=False)
        
        print(f"Loaded GGI raw data for {donor_id}: {type(ggi_raw_data)}")
        
        # 🔧 FIX: Extract the actual histology graph from the dictionary
        if isinstance(ggi_raw_data, dict) and 'histology_graphs' in ggi_raw_data:
            histology_graphs_list = ggi_raw_data['histology_graphs']
            print(f"Found {len(histology_graphs_list)} histology graphs")
            
            # For now, take the first graph (you might want to combine them later)
            if len(histology_graphs_list) > 0:
                ggi_data = histology_graphs_list[0]
                print(f"Using first histology graph: {ggi_data}")
                
                # If there are multiple graphs, you might want to combine them
                # For now, we'll use just the first one
                if len(histology_graphs_list) > 1:
                    print(f"⚠️  Multiple histology graphs found ({len(histology_graphs_list)}), using only the first one")
            else:
                print("❌ No histology graphs found in the list")
                # Create empty dummy data
                ggi_data = Data(
                    x=torch.empty(0, 512),
                    edge_index=torch.empty(2, 0, dtype=torch.long),
                    edge_attr=torch.empty(0, 2),
                    y=torch.empty(0, dtype=torch.long),
                    pos=torch.empty(0, 2)
                )
        else:
            print(f"❌ Unexpected GGI data format: {type(ggi_raw_data)}")
            # Create empty dummy data
            ggi_data = Data(
                x=torch.empty(0, 512),
                edge_index=torch.empty(2, 0, dtype=torch.long),
                edge_attr=torch.empty(0, 2),
                y=torch.empty(0, dtype=torch.long),
                pos=torch.empty(0, 2)
            )

        # Clean up attributes for batching
        for data_obj in [ggi_data, mri_data]:
            if hasattr(data_obj, 'meta'):
                delattr(data_obj, 'meta')
            if hasattr(data_obj, 'donor_id'):
                delattr(data_obj, 'donor_id')

        # Global label
        global_label = self.df.loc[donor_id, self.label_cols].values.astype(float)
        global_label_tensor = torch.tensor(global_label, dtype=torch.float)

        return {
            'ggi': ggi_data,
            'mri': mri_data,
            'label': global_label_tensor,
            'pid': donor_id
        }


def custom_collate_with_histology(batch):
    ggi_graphs, mri_graphs, labels, pids = [], [], [], []

    for item in batch:
        ggi_data = item['ggi']
        mri_data = item['mri']
        
        # Debug individual items
        print(f"Collating item - GGI: {ggi_data}, MRI: {mri_data}")
        
        # Check if GGI data is valid
        if (hasattr(ggi_data, 'x') and 
            ggi_data.x is not None and 
            ggi_data.x.numel() > 0):
            ggi_graphs.append(ggi_data)
            print(f"✅ Added valid GGI graph with {ggi_data.x.shape[0]} nodes")
        else:
            # Create a minimal dummy graph for empty data
            dummy_ggi = Data(
                x=torch.zeros(1, 512),  # Single dummy node
                edge_index=torch.empty(2, 0, dtype=torch.long),
                edge_attr=torch.empty(0, 2),
                y=torch.zeros(1, dtype=torch.long),
                pos=torch.zeros(1, 2)
            )
            ggi_graphs.append(dummy_ggi)
            print("⚠️  Added dummy GGI graph (original was empty)")
        
        mri_graphs.append(mri_data)
        labels.append(item['label'].float())
        pids.append(item['pid'])

    # Create batches
    try:
        ggi_batch = Batch.from_data_list(ggi_graphs)
        mri_batch = Batch.from_data_list(mri_graphs)
        labels = torch.stack(labels)
        
        print(f"✅ Created batches - GGI: {ggi_batch}, MRI: {mri_batch}")
        
        return {
            'histo': ggi_batch,
            'mri': mri_batch, 
            'labels': labels,
            'pids': pids
        }
    
    except Exception as e:
        print(f"❌ Error creating batches: {e}")
        print(f"GGI graphs: {[g for g in ggi_graphs]}")
        print(f"MRI graphs: {[g for g in mri_graphs]}")
        raise


