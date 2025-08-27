import numpy as np
import torch
import nibabel as nib
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from PIL import Image
import cv2


def preprocess_mri_data(mri_volume, mask_volume=None, normalize_method='z_score', 
                       clip_percentiles=(1, 99)):
    """
    Preprocess MRI volume data.
    
    Args:
        mri_volume: 3D numpy array of MRI data
        mask_volume: 3D numpy array of mask data (optional)
        normalize_method: 'z_score', 'min_max', or 'percentile'
        clip_percentiles: Tuple of (low, high) percentiles for clipping
    
    Returns:
        Preprocessed MRI volume
    """
    # Copy to avoid modifying original
    volume = mri_volume.copy().astype(np.float32)
    
    # Apply mask if provided
    if mask_volume is not None:
        volume = volume * (mask_volume > 0)
    
    # Clip outliers
    low_perc, high_perc = clip_percentiles
    low_val = np.percentile(volume[volume > 0], low_perc)
    high_val = np.percentile(volume[volume > 0], high_perc)
    volume = np.clip(volume, low_val, high_val)
    
    # Normalize
    if normalize_method == 'z_score':
        mean = np.mean(volume[volume > 0])
        std = np.std(volume[volume > 0])
        volume = (volume - mean) / (std + 1e-8)
    elif normalize_method == 'min_max':
        min_val = np.min(volume[volume > 0])
        max_val = np.max(volume[volume > 0])
        volume = (volume - min_val) / (max_val - min_val + 1e-8)
    elif normalize_method == 'percentile':
        p1 = np.percentile(volume[volume > 0], 1)
        p99 = np.percentile(volume[volume > 0], 99)
        volume = (volume - p1) / (p99 - p1 + 1e-8)
    
    return volume


def preprocess_histo_data(image, target_size=(512, 512), enhance_contrast=True):
    """
    Preprocess histopathology image data.
    
    Args:
        image: PIL Image or numpy array
        target_size: Tuple of (width, height) for resizing
        enhance_contrast: Whether to apply contrast enhancement
    
    Returns:
        Preprocessed image as PIL Image
    """
    # Convert to PIL if numpy array
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Resize
    image = image.resize(target_size, Image.Resampling.LANCZOS)
    
    if enhance_contrast:
        # Convert to numpy for processing
        img_array = np.array(image)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        if len(img_array.shape) == 3:  # Color image
            # Convert to LAB color space
            lab = cv2.cvtColor(img_array, cv2.COLOR_RGB2LAB)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            
            # Convert back to RGB
            img_array = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            # Grayscale image
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img_array = clahe.apply(img_array)
        
        image = Image.fromarray(img_array)
    
    return image


def normalize_node_features(features, method='z_score'):
    """
    Normalize node features for graph neural networks.
    
    Args:
        features: Tensor of shape [num_nodes, num_features]
        method: 'z_score', 'min_max', or 'robust'
    
    Returns:
        Normalized features tensor
    """
    if method == 'z_score':
        mean = features.mean(dim=0, keepdim=True)
        std = features.std(dim=0, keepdim=True)
        return (features - mean) / (std + 1e-8)
    
    elif method == 'min_max':
        min_val = features.min(dim=0, keepdim=True)[0]
        max_val = features.max(dim=0, keepdim=True)[0]
        return (features - min_val) / (max_val - min_val + 1e-8)
    
    elif method == 'robust':
        # Use median and IQR for robust normalization
        median = features.median(dim=0, keepdim=True)[0]
        q75 = features.quantile(0.75, dim=0, keepdim=True)
        q25 = features.quantile(0.25, dim=0, keepdim=True)
        iqr = q75 - q25
        return (features - median) / (iqr + 1e-8)
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def augment_mri_block(block, augmentation_prob=0.5):
    """
    Apply data augmentation to MRI blocks.
    
    Args:
        block: 3D numpy array representing MRI block
        augmentation_prob: Probability of applying each augmentation
    
    Returns:
        Augmented block
    """
    augmented = block.copy()
    
    # Random noise
    if np.random.random() < augmentation_prob:
        noise_std = 0.01 * np.std(augmented)
        noise = np.random.normal(0, noise_std, augmented.shape)
        augmented = augmented + noise
    
    # Random intensity scaling
    if np.random.random() < augmentation_prob:
        scale_factor = np.random.uniform(0.9, 1.1)
        augmented = augmented * scale_factor
    
    # Random rotation (around one axis)
    if np.random.random() < augmentation_prob:
        axis = np.random.choice([0, 1, 2])
        k = np.random.choice([1, 2, 3])  # 90, 180, or 270 degrees
        augmented = np.rot90(augmented, k=k, axes=(axis, (axis + 1) % 3))
    
    return augmented


def create_dominant_color_palette(num_colors=10):
    """
    Create a diverse color palette for histology region annotation.
    
    Args:
        num_colors: Number of colors to generate
    
    Returns:
        numpy array of RGB colors
    """
    # Use HSV color space to generate well-distributed colors
    colors = []
    for i in range(num_colors):
        hue = i / num_colors  # Distribute hues evenly
        saturation = 0.8 + 0.2 * np.random.random()  # High saturation
        value = 0.8 + 0.2 * np.random.random()  # High brightness
        
        # Convert HSV to RGB
        hsv_color = np.array([[[hue * 180, saturation * 255, value * 255]]], dtype=np.uint8)
        rgb_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2RGB)[0, 0]
        colors.append(rgb_color)
    
    return np.array(colors, dtype=np.uint8)


def validate_data_quality(mri_data=None, histo_data=None, min_nodes=5):
    """
    Validate the quality of processed data.
    
    Args:
        mri_data: PyTorch Geometric Data object for MRI
        histo_data: PyTorch Geometric Data object for histology
        min_nodes: Minimum number of nodes required
    
    Returns:
        dict with validation results
    """
    results = {
        'mri_valid': True,
        'histo_valid': True,
        'mri_issues': [],
        'histo_issues': []
    }
    
    if mri_data is not None:
        # Check MRI data quality
        if mri_data.x.size(0) < min_nodes:
            results['mri_valid'] = False
            results['mri_issues'].append(f"Too few nodes: {mri_data.x.size(0)} < {min_nodes}")
        
        if torch.isnan(mri_data.x).any():
            results['mri_valid'] = False
            results['mri_issues'].append("Contains NaN values in node features")
        
        if mri_data.edge_index.size(1) == 0:
            results['mri_valid'] = False
            results['mri_issues'].append("No edges in graph")
        
        if len(torch.unique(mri_data.y)) < 2:
            results['mri_issues'].append("Only one region type found")
    
    if histo_data is not None:
        # Check histology data quality
        if histo_data.x.size(0) < min_nodes:
            results['histo_valid'] = False
            results['histo_issues'].append(f"Too few nodes: {histo_data.x.size(0)} < {min_nodes}")
        
        if torch.isnan(histo_data.x).any():
            results['histo_valid'] = False
            results['histo_issues'].append("Contains NaN values in node features")
        
        if histo_data.edge_index.size(1) == 0:
            results['histo_valid'] = False
            results['histo_issues'].append("No edges in graph")
    
    return results


def prepare_data_for_training(datasets, validation_split=0.2, random_seed=42):
    """
    Prepare datasets for training by splitting and validating.
    
    Args:
        datasets: Dict containing 'mri' and 'histo' datasets
        validation_split: Fraction of data for validation
        random_seed: Random seed for reproducibility
    
    Returns:
        Dict with train/val splits and statistics
    """
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    
    results = {
        'train_data': {},
        'val_data': {},
        'stats': {}
    }
    
    for modality, dataset in datasets.items():
        if dataset is None:
            continue
            
        # Get dataset size
        total_size = len(dataset)
        val_size = int(validation_split * total_size)
        train_size = total_size - val_size
        
        # Create random split
        indices = np.random.permutation(total_size)
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
        
        results['train_data'][modality] = torch.utils.data.Subset(dataset, train_indices)
        results['val_data'][modality] = torch.utils.data.Subset(dataset, val_indices)
        
        results['stats'][modality] = {
            'total_size': total_size,
            'train_size': train_size,
            'val_size': val_size
        }
    
    return results