import torch
from torch_geometric.loader import DataLoader
from torch.utils.data import Dataset
import random
from typing import Optional, List, Tuple, Dict, Any


class PairedMultiModalDataset(Dataset):
    """
    Dataset that pairs MRI and Histology data by donor ID.
    Handles missing modalities gracefully.
    """
    def __init__(self, mri_dataset, histo_dataset, pairing_strategy='donor_id'):
        self.mri_dataset = mri_dataset
        self.histo_dataset = histo_dataset
        self.pairing_strategy = pairing_strategy
        
        # Build pairing mapping
        self.pairs = self._build_pairs()
        print(f"Created {len(self.pairs)} paired samples")

    def _build_pairs(self):
        """Build pairs between MRI and histology data based on donor IDs"""
        pairs = []
        
        # Get donor IDs from MRI dataset
        mri_donors = {}
        for idx in range(len(self.mri_dataset)):
            try:
                mri_data = self.mri_dataset[idx]
                donor_id = mri_data.donor_id
                mri_donors[donor_id] = idx
            except Exception as e:
                print(f"Error getting MRI donor ID for index {idx}: {e}")
                continue

        # Get donor IDs from histology dataset
        histo_donors = {}
        for idx in range(len(self.histo_dataset)):
            try:
                histo_data = self.histo_dataset[idx]
                donor_id = histo_data['donor_id']
                histo_donors[donor_id] = idx
            except Exception as e:
                print(f"Error getting histology donor ID for index {idx}: {e}")
                continue

        # Create pairs
        all_donors = set(mri_donors.keys()) | set(histo_donors.keys())
        
        for donor_id in all_donors:
            mri_idx = mri_donors.get(donor_id, None)
            histo_idx = histo_donors.get(donor_id, None)
            
            pairs.append({
                'donor_id': donor_id,
                'mri_idx': mri_idx,
                'histo_idx': histo_idx
            })

        return pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        
        # Load MRI data
        mri_data = None
        if pair['mri_idx'] is not None:
            try:
                mri_data = self.mri_dataset[pair['mri_idx']]
            except Exception as e:
                print(f"Error loading MRI data for {pair['donor_id']}: {e}")

        # Load histology data
        histo_data = None
        original_histo_data = None
        if pair['histo_idx'] is not None:
            try:
                histo_result = self.histo_dataset[pair['histo_idx']]
                histo_graphs = histo_result['histology_graphs']
                if histo_graphs:
                    # Take the first graph for now
                    histo_data = histo_graphs[0]
                    original_histo_data = histo_data.clone()  # Keep original for reconstruction
            except Exception as e:
                print(f"Error loading histology data for {pair['donor_id']}: {e}")

        return {
            'donor_id': pair['donor_id'],
            'mri_data': mri_data,
            'histo_data': histo_data,
            'original_histo_data': original_histo_data,
            'has_mri': mri_data is not None,
            'has_histo': histo_data is not None
        }


def collate_multimodal_batch(batch):
    """
    Custom collate function for multi-modal batches.
    Handles cases where some samples may be missing one modality.
    """
    mri_batch = []
    histo_batch = []
    original_histo_batch = []
    donor_ids = []
    batch_info = []

    for item in batch:
        donor_ids.append(item['donor_id'])
        
        if item['mri_data'] is not None:
            mri_batch.append(item['mri_data'])
        
        if item['histo_data'] is not None:
            histo_batch.append(item['histo_data'])
            
        if item['original_histo_data'] is not None:
            original_histo_batch.append(item['original_histo_data'])
        
        batch_info.append({
            'donor_id': item['donor_id'],
            'has_mri': item['has_mri'],
            'has_histo': item['has_histo']
        })

    # Create PyG batches
    from torch_geometric.data import Batch
    
    mri_batched = Batch.from_data_list(mri_batch) if mri_batch else None
    histo_batched = Batch.from_data_list(histo_batch) if histo_batch else None
    original_histo_batched = Batch.from_data_list(original_histo_batch) if original_histo_batch else None

    return {
        'mri_data': mri_batched,
        'histo_data': histo_batched,
        'original_histo_data': original_histo_batched,
        'donor_ids': donor_ids,
        'batch_info': batch_info
    }


def create_data_loaders(mri_dataset, histo_dataset, batch_size=4, train_split=0.8, shuffle=True):
    """
    Create train/validation data loaders for multi-modal data.
    
    Args:
        mri_dataset: MRIDataset instance
        histo_dataset: HistologyGraphDataset instance  
        batch_size: Batch size for data loaders
        train_split: Fraction of data for training
        shuffle: Whether to shuffle the data
    
    Returns:
        train_loader, val_loader: DataLoader instances
    """
    # Create paired dataset
    paired_dataset = PairedMultiModalDataset(mri_dataset, histo_dataset)
    
    # Split into train/validation
    total_size = len(paired_dataset)
    train_size = int(train_split * total_size)
    val_size = total_size - train_size
    
    indices = list(range(total_size))
    if shuffle:
        random.shuffle(indices)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    # Create subset datasets
    train_dataset = torch.utils.data.Subset(paired_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(paired_dataset, val_indices)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_multimodal_batch,
        num_workers=0  # Set to 0 to avoid multiprocessing issues with PyG
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_multimodal_batch,
        num_workers=0
    )
    
    print(f"Created data loaders: {len(train_dataset)} train, {len(val_dataset)} val")
    
    return train_loader, val_loader


def get_paired_data_loader(mri_dataset, histo_dataset, batch_size=4, shuffle=True):
    """
    Simple function to get a single data loader for paired multi-modal data.
    
    Args:
        mri_dataset: MRIDataset instance
        histo_dataset: HistologyGraphDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle
    
    Returns:
        DataLoader instance
    """
    paired_dataset = PairedMultiModalDataset(mri_dataset, histo_dataset)
    
    return DataLoader(
        paired_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_multimodal_batch,
        num_workers=0
    )