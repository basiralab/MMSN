import os
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset
import torch
from torch_geometric.data import Data
from sklearn.neighbors import NearestNeighbors
from radiomics import featureextractor
import SimpleITK as sitk


class MRIDataset(Dataset):
    """
    Dataset for loading and processing MRI data with anatomical masks.
    Extracts 3D blocks from brain regions and computes radiomics features.
    """
    def __init__(self, mri_root_dir, mask_root_dir, transform=None,
                 max_blocks_per_graph=100, use_cache_MRI=True, 
                 cache_dir='./cache/mri',
                 block_size=3):
        
        self.extractor = featureextractor.RadiomicsFeatureExtractor()
        self.mri_root_dir = mri_root_dir
        self.mask_root_dir = mask_root_dir
        self.max_blocks_per_graph = max_blocks_per_graph
        self.block_size = block_size
        self.file_pairs = self.find_file_pairs(mri_root_dir, mask_root_dir)
        self.transform = transform
        self.use_cache_MRI = use_cache_MRI
        self.cache_dir = cache_dir
        
        # Create cache directory if it doesn't exist
        if self.use_cache_MRI:
            os.makedirs(self.cache_dir, exist_ok=True)
        
        print(f"Initialized MRIDataset with {len(self.file_pairs)} pairs")

    def find_file_pairs(self, mri_path, mask_path):
        """Find corresponding MRI and mask file pairs"""
        file_pairs = []
        
        if not os.path.exists(mri_path):
            print(f"Warning: MRI path does not exist: {mri_path}")
            return file_pairs
            
        if not os.path.exists(mask_path):
            print(f"Warning: Mask path does not exist: {mask_path}")
            return file_pairs
        
        for folder in os.listdir(mri_path):
            if folder.startswith('.'):  # Skip hidden files
                continue
                
            folder_path = os.path.join(mri_path, folder)
            if not os.path.isdir(folder_path):
                continue
            
            # Find T1 MRI file
            mri_file = None
            for file in os.listdir(folder_path):
                if "t1" in file.lower() and file.endswith(('.nii', '.nii.gz')):
                    mri_file = os.path.join(folder_path, file)
                    break

            # Find corresponding mask file
            mask_file = None
            mask_subject_path = os.path.join(mask_path, folder)
            if os.path.exists(mask_subject_path):
                for file in os.listdir(mask_subject_path):
                    if file.endswith("labels.nii.gz"):
                        mask_file = os.path.join(mask_subject_path, file)
                        break

            if mri_file and mask_file:
                file_pairs.append((mri_file, mask_file))
        
        print(f"Found {len(file_pairs)} MRI-mask pairs")
        return file_pairs

    def pad_to_same_shape(self, volume1, volume2):
        """Pad volumes to have the same shape"""
        shape1 = np.array(volume1.shape)
        shape2 = np.array(volume2.shape)
        target_shape = np.maximum(shape1, shape2)

        def pad_to_shape(vol, target):
            pad_width = [(0, t - s) for s, t in zip(vol.shape, target)]
            return np.pad(vol, pad_width, mode='constant', constant_values=0)

        padded1 = pad_to_shape(volume1, target_shape)
        padded2 = pad_to_shape(volume2, target_shape)
        return padded1, padded2

    def extract_blocks_and_shape_features(self, mri_volume, mask_volume, 
                                        block_extractor, shape_extractor,
                                        block_size=3, max_blocks_per_graph=100):
        """Extract 3D blocks and shape features from MRI volume"""
        half_block = block_size // 2
        shape = mri_volume.shape
        used_voxels = np.zeros(shape, dtype=bool)
        blocks = []

        unique_labels = sorted([l for l in np.unique(mask_volume) if l != 0])
        if not unique_labels:
            print("Warning: No valid labels found in mask")
            return {'blocks': [], 'shape_features': {}, 'label_mapping': {}}
            
        shape_features = {}
        label_voxel_counts = {label: np.sum(mask_volume == label) for label in unique_labels}
        total_voxels = sum(label_voxel_counts.values())

        if total_voxels == 0:
            print("Warning: No labeled voxels found")
            return {'blocks': [], 'shape_features': {}, 'label_mapping': {}}

        # Distribute blocks proportionally across regions
        blocks_per_label = {
            label: max(1, int(max_blocks_per_graph * (count / total_voxels)))
            for label, count in label_voxel_counts.items()
        }

        # Extract shape features for each region
        for label in unique_labels:
            binary_mask = (mask_volume == label).astype(np.uint8)
            mask_itk = sitk.GetImageFromArray(binary_mask)
            mri_itk = sitk.GetImageFromArray(mri_volume.astype(np.float32))

            try:
                shape_result = shape_extractor.execute(mri_itk, mask_itk, label=int(1))
                filtered_shape_features = {
                    k: (v.item() if isinstance(v, np.ndarray) and v.shape == () else float(v))
                    for k, v in shape_result.items()
                    if 'shape' in k.lower() and not k.startswith('diagnostics')
                    and not np.isnan(v if isinstance(v, (int, float)) else 0)
                }
                shape_features[label] = filtered_shape_features
            except Exception as e:
                print(f"Warning: Could not extract shape features for label {label}: {e}")
                shape_features[label] = {}

        # Extract block features
        for label in unique_labels:
            label_coords = np.argwhere(mask_volume == label)
            if len(label_coords) == 0:
                continue
                
            np.random.shuffle(label_coords)

            samples_collected = 0
            max_samples = blocks_per_label[label]

            for center in label_coords:
                if samples_collected >= max_samples:
                    break

                x, y, z = center
                x_min, x_max = x - half_block, x + half_block + 1
                y_min, y_max = y - half_block, y + half_block + 1
                z_min, z_max = z - half_block, z + half_block + 1

                # Check boundaries
                if (x_min < 0 or y_min < 0 or z_min < 0 or
                    x_max > shape[0] or y_max > shape[1] or z_max > shape[2]):
                    continue

                block_mask = mask_volume[x_min:x_max, y_min:y_max, z_min:z_max]
                if not np.all(block_mask == label):
                    continue

                if np.any(used_voxels[x_min:x_max, y_min:y_max, z_min:z_max]):
                    continue

                block = mri_volume[x_min:x_max, y_min:y_max, z_min:z_max]
                padded_block = np.pad(block, pad_width=1, mode='constant', constant_values=0)
                padded_mask = np.pad(block_mask, pad_width=1, mode='constant', constant_values=0)

                used_voxels[x_min:x_max, y_min:y_max, z_min:z_max] = True

                try:
                    block_itk = sitk.GetImageFromArray(padded_block.astype(np.float32))
                    mask_itk = sitk.GetImageFromArray(padded_mask.astype(np.uint8))
                    
                    block_features_dict = block_extractor.execute(block_itk, mask_itk, label=int(label))

                    feature_values = [
                        float(v.item()) if isinstance(v, np.ndarray) and v.shape == () else float(v)
                        for k, v in block_features_dict.items()
                        if not k.startswith('diagnostics') and (
                            '_firstorder_' in k or '_glcm_' in k or '_gldm_' in k
                        ) and (
                            isinstance(v, (int, float, np.generic)) or
                            (isinstance(v, np.ndarray) and v.shape == ())
                        ) and not np.isnan(float(v) if isinstance(v, (int, float, np.generic)) else 0)
                    ]
                    
                    if len(feature_values) > 0:
                        features = torch.tensor(feature_values, dtype=torch.float32)
                        blocks.append({
                            'label': label,
                            'center_coord': (x, y, z),
                            'features': features
                        })
                        samples_collected += 1
                except Exception as e:
                    print(f"Warning: Could not extract features for block at {center}: {e}")
                    continue

        # Reindex labels to be contiguous
        if not blocks:
            print("Warning: No blocks extracted")
            return {'blocks': [], 'shape_features': {}, 'label_mapping': {}}
            
        unique_block_labels = sorted(list(set([b['label'] for b in blocks])))
        label_to_index = {label: idx for idx, label in enumerate(unique_block_labels)}
        index_to_label = {idx: label for label, idx in label_to_index.items()}

        # Remap block labels
        for block in blocks:
            old_label = block['label']
            new_label = label_to_index[old_label]
            block['label'] = new_label

        # Remap shape features
        remapped_shape_features = {}
        for orig_label, feats in shape_features.items():
            if orig_label in label_to_index and feats:
                new_label = label_to_index[orig_label]
                feature_values = [float(v) for v in feats.values()]
                if feature_values:
                    remapped_shape_features[new_label] = torch.tensor(feature_values, dtype=torch.float32)

        return {
            'blocks': blocks,
            'shape_features': remapped_shape_features,
            'label_mapping': index_to_label
        }

    def build_3d_graph(self, blocks, k=5):
        """Build a 3D graph from extracted blocks"""
        if not blocks:
            raise ValueError("No blocks provided for graph construction")

        node_features = torch.stack([b['features'] for b in blocks])
        coords = np.array([b['center_coord'] for b in blocks])
        labels = np.array([b['label'] for b in blocks])

        edge_index = []
        edge_attr = []

        # Build k-NN graph based on spatial coordinates
        k_neighbors = min(k + 1, len(blocks))
        knn = NearestNeighbors(n_neighbors=k_neighbors).fit(coords)
        distances, neighbors = knn.kneighbors(coords)

        for i, nbrs in enumerate(neighbors):
            for j in range(1, len(nbrs)):  # Skip self-loop
                src = i
                dst = nbrs[j]
                distance = distances[i, j]
                same_label = int(labels[src] == labels[dst])

                edge_index.append([src, dst])
                edge_attr.append([distance, same_label])

        if not edge_index:
            # Create a simple chain if no edges found
            for i in range(len(blocks) - 1):
                edge_index.append([i, i + 1])
                edge_attr.append([1.0, int(labels[i] == labels[i + 1])])

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.long)

        return Data(
            x=node_features,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=labels_tensor,
            pos=torch.tensor(coords, dtype=torch.float32)
        )

    def __len__(self):
        return len(self.file_pairs)

    def __getitem__(self, idx):
        mri_path, mask_path = self.file_pairs[idx]
        donor_id = os.path.basename(os.path.dirname(mri_path))
        mri_cache_path = os.path.join(self.cache_dir, f"{donor_id}_processed.pt")
        
        # Try to load from cache
        if self.use_cache_MRI and os.path.exists(mri_cache_path):
            try:
                graph = torch.load(mri_cache_path, weights_only=False)
                graph.donor_id = donor_id  # Ensure donor_id is set
                return graph
            except Exception as e:
                print(f"Error loading cache for {donor_id}: {e}")
                print("Will reprocess this donor")

        print(f"Processing MRI data for donor {donor_id}...")

        try:
            # Load volumes
            mri_volume = nib.load(mri_path).get_fdata()
            mask_volume = nib.load(mask_path).get_fdata()
            mri_volume, mask_volume = self.pad_to_same_shape(mri_volume, mask_volume)

            # Extract blocks and features
            block_result = self.extract_blocks_and_shape_features(
                mri_volume, mask_volume,
                block_extractor=self.extractor,
                shape_extractor=self.extractor,
                block_size=self.block_size,
                max_blocks_per_graph=self.max_blocks_per_graph
            )
            
            blocks = block_result['blocks']
            shape_features = block_result['shape_features']
            label_mapping = block_result['label_mapping']

            if not blocks:
                print(f"Warning: No blocks extracted for donor {donor_id}")
                # Create a dummy graph
                dummy_features = torch.randn(1, 100)  # Assuming 100 features
                dummy_graph = Data(
                    x=dummy_features,
                    edge_index=torch.empty((2, 0), dtype=torch.long),
                    edge_attr=torch.empty((0, 2), dtype=torch.float),
                    y=torch.tensor([0], dtype=torch.long),
                    pos=torch.tensor([[0, 0, 0]], dtype=torch.float)
                )
                dummy_graph.meta = {'shape_features': {}, 'label_mapping': {}}
                dummy_graph.donor_id = donor_id
                return dummy_graph

            # Build graph
            graph = self.build_3d_graph(blocks, k=10)

            # Add metadata
            graph.meta = {
                'shape_features': shape_features,
                'label_mapping': label_mapping
            }
            graph.donor_id = donor_id

            # Save to cache
            if self.use_cache_MRI:
                try:
                    torch.save(graph, mri_cache_path)
                    print(f"✅ Saved cache for donor {donor_id}")
                except Exception as e:
                    print(f"Failed to save cache for {donor_id}: {e}")

        except Exception as e:
            print(f"Error processing donor {donor_id}: {e}")
            # Return a dummy graph in case of error
            dummy_features = torch.randn(1, 100)
            dummy_graph = Data(
                x=dummy_features,
                edge_index=torch.empty((2, 0), dtype=torch.long),
                edge_attr=torch.empty((0, 2), dtype=torch.float),
                y=torch.tensor([0], dtype=torch.long),
                pos=torch.tensor([[0, 0, 0]], dtype=torch.float)
            )
            dummy_graph.meta = {'shape_features': {}, 'label_mapping': {}}
            dummy_graph.donor_id = donor_id
            return dummy_graph

        return graph