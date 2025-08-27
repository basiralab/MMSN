import os
import random
import pandas as pd
from skimage.segmentation import slic
from skimage.util import img_as_float
from skimage.color import rgb2lab, lab2rgb
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial import KDTree
from skimage.segmentation import find_boundaries
from torch_geometric.data import Data
import torch
import torchvision.transforms as transforms
from torchvision.models import resnet18
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors
import yaml
import cv2

try:
    from open_dataset_tools.ivy_gap_utils import section_image_loader
    ALLEN_TOOLS_AVAILABLE = True
except ImportError:
    print("Warning: Allen Institute tools not available. Histology processing will be limited.")
    ALLEN_TOOLS_AVAILABLE = False


class HistologyGraphDataset(Dataset):
    """
    Dataset for loading and processing histopathology data with specific reference colors.
    """
    def __init__(self, df=None, reference_colors=None, use_cache_histo=True, 
                 histo_dir='./cache/histo', patch_size=512, num_patches=1000,
                 histology_config_path='configs/histology_config.yaml'):
        
        self.df = df
        self.use_cache_histo = use_cache_histo
        self.histo_dir = histo_dir
        self.patch_size = patch_size
        self.num_patches = num_patches
        
        # Load histology configuration
        self.config = self._load_histology_config(histology_config_path)
        
        # Set up reference colors
        if reference_colors is not None:
            self.reference_colors = reference_colors
        else:
            self.reference_colors = self.config['reference_colors']
        
        # Convert reference colors to numpy array for processing
        self.color_array, self.color_names, self.color_to_label = self._setup_color_mapping()
        
        # Create cache directory
        if self.use_cache_histo:
            os.makedirs(self.histo_dir, exist_ok=True)
        
        # Initialize ResNet feature extractor
        self.resnet = resnet18(weights='IMAGENET1K_V1')
        self.resnet.fc = torch.nn.Identity()
        self.resnet.eval()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Get donor IDs
        if df is not None:
            self.donor_ids = df['donor_prefix'].unique().tolist()
            print(f"Initialized HistologyGraphDataset with {len(self.donor_ids)} donors")
            print(f"Reference colors: {list(self.reference_colors.keys())}")
        else:
            self.donor_ids = []
            print("Warning: No dataframe provided. Dataset will be empty.")

    def _load_histology_config(self, config_path):
        """Load histology-specific configuration"""
        try:
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except FileNotFoundError:
            print(f"Warning: Config file {config_path} not found. Using defaults.")
            return self._get_default_config()

    def _get_default_config(self):
        """Default configuration if config file is not found"""
        return {
            'reference_colors': {
                'white': [255, 255, 255],
                'black': [0, 0, 0],
                'red': [255, 0, 0],
                'orange': [240, 108, 35],
                'purple': [128, 0, 128],
                'lightblue': [87, 202, 244],
                'darkblue': [0, 0, 139],
                'green': [95, 205, 61],
                'teal': [95, 205, 173],
                'cyan': [70, 142, 164]
            },
            'region_labels': {
                'white': 0, 'black': 1, 'red': 2, 'orange': 3, 'purple': 4,
                'lightblue': 5, 'darkblue': 6, 'green': 7, 'teal': 8, 'cyan': 9
            },
            'histology_processing': {
                'tile_size': 1024,
                'color_matching': {'tolerance': 30, 'use_lab_space': True},
                'quality_filters': {'min_patch_std': 5.0, 'max_bright_ratio': 0.95, 'max_dark_ratio': 0.95}
            }
        }

    def _setup_color_mapping(self):
        """Set up color mapping arrays and dictionaries"""
        color_names = list(self.reference_colors.keys())
        color_array = np.array([self.reference_colors[name] for name in color_names], dtype=np.uint8)
        
        # Create mapping from color name to label
        if 'region_labels' in self.config:
            color_to_label = self.config['region_labels']
        else:
            color_to_label = {name: idx for idx, name in enumerate(color_names)}
        
        return color_array, color_names, color_to_label

    def get_section_metadata_for_donor(self, donor_id):
        """Get section metadata for a specific donor from the dataframe"""
        if self.df is None:
            return pd.DataFrame()
        
        return self.df[self.df['donor_prefix'] == donor_id].copy()

    def __len__(self):
        return len(self.donor_ids)

    def __getitem__(self, idx):
        if idx >= len(self.donor_ids):
            raise IndexError(f"Index {idx} out of range for {len(self.donor_ids)} donors")
            
        donor_id = self.donor_ids[idx]
        histo_path = os.path.join(self.histo_dir, f"{donor_id}_processed.pt")
        
        # Try to load from cache
        if self.use_cache_histo and os.path.exists(histo_path):
            try:
                result = torch.load(histo_path, weights_only=False)
                print(f"✅ Loaded cached histology data for donor {donor_id}")
                return result
            except Exception as e:
                print(f"Error loading cache for {donor_id}: {e}")
                print("Will reprocess this donor")

        # Process from scratch
        print(f"Processing histology data for donor {donor_id}...")
        
        if not ALLEN_TOOLS_AVAILABLE:
            print(f"Warning: Cannot process {donor_id} - Allen Institute tools not available")
            return self._create_dummy_histo_result(donor_id)

        try:
            # Get section metadata for this donor
            donor_metadata = self.get_section_metadata_for_donor(donor_id)
            
            if donor_metadata.empty:
                print(f"Warning: No section metadata found for donor {donor_id}")
                return self._create_dummy_histo_result(donor_id)

            # Extract images and masks
            donor_image_mask = self._extract_image_and_mask_per_donor(donor_id, donor_metadata)
            if not donor_image_mask or donor_id not in donor_image_mask:
                print(f"Warning: No images found for donor {donor_id}")
                return self._create_dummy_histo_result(donor_id)

            # Extract patches using your reference colors
            patches_per_donor = self._extract_patches_per_image(donor_image_mask)
            if not patches_per_donor or donor_id not in patches_per_donor:
                print(f"Warning: No patches extracted for donor {donor_id}")
                return self._create_dummy_histo_result(donor_id)

            # Build graphs
            graph_per_donor = self._build_graph_from_patches(patches_per_donor)

            # Collect all graphs for this donor
            pyg_graphs = []
            if donor_id in graph_per_donor:
                for graph_list in graph_per_donor[donor_id]:
                    if isinstance(graph_list, list):
                        pyg_graphs.extend(graph_list)
                    else:
                        pyg_graphs.append(graph_list)

            if not pyg_graphs:
                print(f"Warning: No graphs created for donor {donor_id}")
                return self._create_dummy_histo_result(donor_id)

            result = {
                'donor_id': donor_id,
                'histology_graphs': pyg_graphs,
                'section_metadata': donor_metadata,
                'color_mapping': self.color_to_label
            }

            # Save to cache
            if self.use_cache_histo:
                try:
                    torch.save(result, histo_path)
                    print(f"✅ Saved cache for donor {donor_id}")
                except Exception as e:
                    print(f"Failed to save cache for {donor_id}: {e}")

            return result

        except Exception as e:
            print(f"Error processing histology data for donor {donor_id}: {e}")
            return self._create_dummy_histo_result(donor_id)

    def _create_dummy_histo_result(self, donor_id):
        """Create a dummy result when processing fails"""
        num_colors = len(self.color_array)
        dummy_features = torch.randn(10, 512)  # 10 nodes, 512 ResNet features
        dummy_coords = torch.randn(10, 2) * 100  # Random 2D coordinates
        dummy_labels = torch.randint(0, num_colors, (10,))
        
        # Simple chain connectivity
        edge_index = []
        edge_attr = []
        for i in range(9):
            edge_index.append([i, i + 1])
            edge_attr.append([1.0, 0])  # distance=1.0, different_label=0
        
        dummy_graph = Data(
            x=dummy_features,
            edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
            edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
            y=dummy_labels,
            pos=dummy_coords
        )
        
        return {
            'donor_id': donor_id,
            'histology_graphs': [dummy_graph],
            'section_metadata': pd.DataFrame(),
            'color_mapping': self.color_to_label
        }

    def _extract_image_and_mask_per_donor(self, donor_id, donor_metadata):
        """Extract images and masks using the provided dataframe"""
        donor_image_mask = {}
        
        try:
            # Use all sections for this donor (or you can filter specific ones)
            for _, row in donor_metadata.iterrows():
                section_id = row['section_data_set_id']
                
                try:
                    images_donor = section_image_loader(
                        section_meta_table=donor_metadata[donor_metadata['section_data_set_id'] == section_id],
                        section_data_set_id=section_id,
                        verbose=False
                    )

                    donor_images = []
                    # Process first few images to avoid memory issues
                    for i, img_row in images_donor.head(2).iterrows():  # Process up to 2 images per section
                        try:
                            img_promise = img_row["primary"]
                            pil_img = img_promise.load()
                            annotation_promise = img_row["annotation"]
                            annotation_mask = annotation_promise.load()
                            donor_images.append((pil_img, annotation_mask))
                        except Exception as e:
                            print(f"Error loading image {i} from section {section_id}: {e}")
                            continue

                    if donor_images:
                        if donor_id not in donor_image_mask:
                            donor_image_mask[donor_id] = []
                        donor_image_mask[donor_id].extend(donor_images)

                except Exception as e:
                    print(f"Error processing section {section_id} for donor {donor_id}: {e}")
                    continue

            if donor_id in donor_image_mask:
                print(f"Loaded {len(donor_image_mask[donor_id])} images for donor {donor_id}")
            else:
                print(f"No images successfully loaded for donor {donor_id}")

        except Exception as e:
            print(f"Error in _extract_image_and_mask_per_donor for donor {donor_id}: {e}")

        return donor_image_mask

    def _map_colors_to_reference(self, mask_rgb, tolerance=30, use_lab_space=True):
        """Map mask colors to your reference colors with improved matching"""
        H, W, _ = mask_rgb.shape
        mapped_mask = np.zeros_like(mask_rgb)
        label_map = np.zeros((H, W), dtype=np.int32)
        
        if use_lab_space:
            # Convert reference colors to LAB space for better perceptual matching
            ref_colors_lab = rgb2lab(self.color_array.reshape(1, -1, 3) / 255.0).reshape(-1, 3)
            mask_lab = rgb2lab(mask_rgb / 255.0).reshape(-1, 3)
            
            # Use cKDTree for efficient nearest neighbor search
            tree = cKDTree(ref_colors_lab)
            distances, indices = tree.query(mask_lab)
            
            # Apply tolerance threshold
            valid_mask = distances < (tolerance / 100.0)  # Adjust tolerance for LAB space
            indices[~valid_mask] = 0  # Default to first color (usually background)
            
        else:
            # RGB space matching
            mask_flat = mask_rgb.reshape(-1, 3)
            distances = np.sqrt(np.sum((mask_flat[:, None, :] - self.color_array[None, :, :]) ** 2, axis=2))
            indices = np.argmin(distances, axis=1)
            
            # Apply tolerance
            min_distances = np.min(distances, axis=1)
            valid_mask = min_distances < tolerance
            indices[~valid_mask] = 0

        # Map back to 2D
        indices = indices.reshape(H, W)
        
        # Create mapped mask
        for i, color in enumerate(self.color_array):
            mask_locations = (indices == i)
            mapped_mask[mask_locations] = color
            label_map[mask_locations] = i
        
        return mapped_mask, label_map

    def _collect_patches_with_reference_colors(self, image, mask_np, patch_size=512, 
                                             num_patches=1000, min_coverage=0.7):
        """Collect patches using your specific reference colors with NO OVERLAP"""
        h, w = mask_np.shape[:2]
        patches = []
        coords = []
        labels = []
        color_names_used = []

        # Calculate grid dimensions with NO OVERLAP
        patches_per_row = w // patch_size
        patches_per_col = h // patch_size
        
        # Skip edge patches if they would be incomplete
        skip_edges = self.config.get('histology_processing', {}).get('skip_edge_patches', True)
        if skip_edges:
            # Only use complete patches
            max_patches_available = patches_per_row * patches_per_col
        else:
            # Include edge patches (might be smaller)
            patches_per_row = (w + patch_size - 1) // patch_size  # Ceiling division
            patches_per_col = (h + patch_size - 1) // patch_size
            max_patches_available = patches_per_row * patches_per_col
        
        print(f"Image size: {w}x{h}, Patch size: {patch_size}")
        print(f"Grid: {patches_per_row}x{patches_per_col} = {max_patches_available} patches available")
        
        # Generate all possible patch coordinates (grid-based, no overlap)
        all_coords = []
        for row in range(patches_per_col):
            for col in range(patches_per_row):
                x = col * patch_size
                y = row * patch_size
                
                # Check if patch fits completely in image (if skip_edges is True)
                if skip_edges:
                    if x + patch_size <= w and y + patch_size <= h:
                        all_coords.append((x, y))
                else:
                    all_coords.append((x, y))
        
        print(f"Generated {len(all_coords)} patch coordinates")
        
        # Shuffle coordinates to get random selection
        random.shuffle(all_coords)
        
        # Limit to requested number of patches
        coords_to_process = all_coords[:min(num_patches, len(all_coords))]
        
        for x, y in coords_to_process:
            # Extract patch bounds
            x_end = min(x + patch_size, w)
            y_end = min(y + patch_size, h)
            
            # Skip if patch is too small (only relevant if skip_edges is False)
            actual_patch_w = x_end - x
            actual_patch_h = y_end - y
            
            if actual_patch_w < patch_size * 0.8 or actual_patch_h < patch_size * 0.8:
                continue  # Skip patches that are too small
            
            patch_mask = mask_np[y:y_end, x:x_end]
            
            # Flatten patch and find dominant color
            patch_flat = patch_mask.reshape(-1, 3)
            
            # Find the most frequent color in the patch
            unique_colors, counts = np.unique(patch_flat, axis=0, return_counts=True)
            
            if len(unique_colors) == 0:
                continue
                
            # Get the most dominant color
            dominant_idx = np.argmax(counts)
            dominant_color = unique_colors[dominant_idx]
            dominant_count = counts[dominant_idx]
            
            # Check if this color has sufficient coverage
            coverage = dominant_count / len(patch_flat)
            if coverage < min_coverage:
                continue
            
            # Find which reference color this matches
            distances = np.sqrt(np.sum((self.color_array - dominant_color) ** 2, axis=1))
            closest_ref_idx = np.argmin(distances)
            
            # Check if it's close enough to a reference color
            tolerance = self.config.get('histology_processing', {}).get('color_matching', {}).get('tolerance', 30)
            if distances[closest_ref_idx] <= tolerance:
                color_name = self.color_names[closest_ref_idx]
                label = self.color_to_label[color_name]
                
                # Extract image patch
                patch_img = image.crop((x, y, x_end, y_end))
                
                # Resize if patch is not exactly patch_size (for edge cases)
                if patch_img.size != (patch_size, patch_size):
                    patch_img = patch_img.resize((patch_size, patch_size), Image.Resampling.LANCZOS)
                
                # Quality check
                if self._is_patch_good_quality(patch_img):
                    patches.append(patch_img)
                    coords.append((x, y))
                    labels.append(label)
                    color_names_used.append(color_name)

        color_counts = {color: color_names_used.count(color) for color in set(color_names_used)}
        print(f"Extracted {len(patches)} patches with NO OVERLAP")
        print(f"Color distribution: {color_counts}")
        
        return patches, coords, labels

    def _is_patch_good_quality(self, patch_img):
        """Check if a patch meets quality criteria"""
        try:
            patch_array = np.array(patch_img)
            
            # Check standard deviation (avoid blank patches)
            min_std = self.config.get('histology_processing', {}).get('quality_filters', {}).get('min_patch_std', 5.0)
            if np.std(patch_array) < min_std:
                return False
            
            # Check for too many bright pixels
            max_bright = self.config.get('histology_processing', {}).get('quality_filters', {}).get('max_bright_ratio', 0.95)
            bright_ratio = np.mean(patch_array > 240)
            if bright_ratio > max_bright:
                return False
            
            # Check for too many dark pixels
            max_dark = self.config.get('histology_processing', {}).get('quality_filters', {}).get('max_dark_ratio', 0.95)
            dark_ratio = np.mean(patch_array < 15)
            if dark_dark > max_dark:
                return False
            
            return True
            
        except Exception as e:
            print(f"Quality check failed: {e}")
            return False

    def _extract_features(self, patches, labels):
        """Extract ResNet features from patches"""
        features = []
        valid_labels = []

        for patch, label in zip(patches, labels):
            try:
                input_tensor = self.transform(patch).unsqueeze(0)
                with torch.no_grad():
                    vec = self.resnet(input_tensor).squeeze().numpy()
                
                features.append(vec)
                valid_labels.append(label)
            except Exception as e:
                print(f"Warning: Could not extract features from patch: {e}")
                continue

        return np.array(features), np.array(valid_labels)

    def _extract_patches_per_image(self, all_donor_images):
        """Extract patches using reference color mapping"""
        patches_per_donor = {}
        
        for donor_id, donor_images in all_donor_images.items():
            patches_per_donor[donor_id] = []

            for img_idx, (pil_img, annotation_mask) in enumerate(donor_images):
                try:
                    print(f"Processing image {img_idx+1}/{len(donor_images)} for donor {donor_id}")
                    
                    annotation_mask = np.array(annotation_mask)

                    # Map to reference colors
                    tolerance = self.config.get('histology_processing', {}).get('color_matching', {}).get('tolerance', 30)
                    use_lab = self.config.get('histology_processing', {}).get('color_matching', {}).get('use_lab_space', True)
                    
                    mapped_mask, label_map = self._map_colors_to_reference(
                        annotation_mask, tolerance=tolerance, use_lab_space=use_lab
                    )

                    # Extract patches with reference colors
                    min_coverage = 0.7  # 70% of patch must be single color
                    patches, coords, labels = self._collect_patches_with_reference_colors(
                        pil_img, mapped_mask,
                        patch_size=self.patch_size,
                        num_patches=self.num_patches,
                        min_coverage=min_coverage
                    )

                    if not patches:
                        print(f"Warning: No valid patches extracted from image {img_idx} for donor {donor_id}")
                        continue

                    # Extract ResNet features
                    features, valid_labels = self._extract_features(patches, labels)
                    
                    if len(features) == 0:
                        print(f"Warning: No features extracted from image {img_idx} for donor {donor_id}")
                        continue

                    patches_per_donor[donor_id].append({
                        'patches': patches,
                        'coords': coords,
                        'labels': valid_labels,
                        'features': features,
                        'image_idx': img_idx
                    })

                    print(f"✅ Extracted {len(features)} features from image {img_idx}")

                except Exception as e:
                    print(f"Error processing image {img_idx} for donor {donor_id}: {e}")
                    continue

        return patches_per_donor

    def _build_graph_from_patches(self, patches_per_donor, k=5):
        """Build graphs from extracted patches"""
        graph_per_donor = {}

        for donor_id, image_patches in patches_per_donor.items():
            graph_per_donor[donor_id] = []

            for patch_dict in image_patches:
                try:
                    features = patch_dict['features']
                    coords = patch_dict['coords']
                    labels = patch_dict['labels']

                    if len(features) == 0:
                        continue

                    x = torch.tensor(features, dtype=torch.float)
                    pos = torch.tensor(coords, dtype=torch.float)

                    # Build k-NN graph
                    k_neighbors = min(k + 1, len(coords))
                    if k_neighbors <= 1:
                        edge_index = torch.empty((2, 0), dtype=torch.long)
                        edge_attr = torch.empty((0, 2), dtype=torch.float)
                    else:
                        nbrs = NearestNeighbors(n_neighbors=k_neighbors).fit(coords)
                        distances, indices = nbrs.kneighbors(coords)

                        edge_index = []
                        edge_attr = []
                        
                        for i, neighbors in enumerate(indices):
                            for j in neighbors[1:]:  # Skip self
                                dist = np.linalg.norm(np.array(coords[i]) - np.array(coords[j]))
                                label_sim = int(labels[i] == labels[j])
                                edge_index.append([i, j])
                                edge_attr.append([dist, label_sim])

                        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
                        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

                    graph = Data(
                        x=x, 
                        pos=pos, 
                        edge_index=edge_index, 
                        edge_attr=edge_attr, 
                        y=torch.tensor(labels, dtype=torch.long)
                    )
                    
                    # Add metadata
                    graph.color_mapping = self.color_to_label
                    graph.image_idx = patch_dict.get('image_idx', 0)
                    
                    graph_per_donor[donor_id].append(graph)

                except Exception as e:
                    print(f"Error building graph for donor {donor_id}: {e}")
                    continue

            if donor_id in graph_per_donor:
                print(f"Built {len(graph_per_donor[donor_id])} graphs for donor {donor_id}")

        return graph_per_donor


def create_histology_dataset_from_dataframe(df, reference_colors=None, 
                                           cache_dir='./cache/histo',
                                           config_path='configs/histology_config.yaml'):
    """
    Create HistologyGraphDataset from your dataframe with specific reference colors.
    
    Args:
        df: DataFrame with section metadata for AWS downloading
        reference_colors: Dict of color_name -> [R, G, B] values
        cache_dir: Directory for caching
        config_path: Path to histology configuration file
    
    Returns:
        HistologyGraphDataset instance
    """
    if reference_colors is None:
        reference_colors = {
            'white':   [255, 255, 255],
            'black':   [0, 0, 0],
            'red':     [255, 0, 0],
            'orange':  [240, 108, 35],
            'purple':  [128, 0, 128],
            'lightblue': [87, 202, 244],
            'darkblue':  [0, 0, 139],
            'green':   [95, 205, 61],
            'teal':    [95, 205, 173],
            'cyan':    [70, 142, 164]
        }
    
    print(f"Creating histology dataset with {len(df)} section entries")
    print(f"Donors in dataset: {df['donor_prefix'].unique().tolist()}")
    
    return HistologyGraphDataset(
        df=df,
        reference_colors=reference_colors,
        use_cache_histo=True,
        histo_dir=cache_dir,
        histology_config_path=config_path
    )