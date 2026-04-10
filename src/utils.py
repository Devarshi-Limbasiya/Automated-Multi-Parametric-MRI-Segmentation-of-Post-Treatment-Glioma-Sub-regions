"""
Utility functions for data loading, logging, and common operations
"""

import logging
import os
import numpy as np
from pathlib import Path
import nibabel as nib
from typing import Tuple, List, Dict, Optional
import yaml

from config import LOGGING_CONFIG, RANDOM_SEED, DATASET_CONFIG


def setup_logging(log_file=None):
    """Configure logging for the project"""
    if log_file is None:
        log_file = LOGGING_CONFIG.get("log_file", "segmentation.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format=LOGGING_CONFIG.get("format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"),
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


logger = setup_logging()


def set_random_seed(seed: int = RANDOM_SEED):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    import random
    random.seed(seed)
    logger.info(f"Random seed set to {seed}")


def load_nifti_volume(file_path: str) -> Tuple[np.ndarray, Dict]:
    """
    Load a NIfTI volume file
    
    Args:
        file_path: Path to .nii.gz file
        
    Returns:
        Tuple of (volume array, affine matrix)
    """
    try:
        img = nib.load(file_path)
        data = img.get_fdata()
        affine = img.affine
        logger.debug(f"Loaded volume from {file_path}, shape: {data.shape}")
        return data, affine
    except Exception as e:
        logger.error(f"Error loading NIfTI file {file_path}: {e}")
        raise


def save_nifti_volume(data: np.ndarray, file_path: str, affine: np.ndarray):
    """
    Save array as NIfTI volume
    
    Args:
        data: Volume array
        file_path: Output path
        affine: Affine transformation matrix
    """
    try:
        img = nib.Nifti1Image(data, affine)
        nib.save(img, file_path)
        logger.info(f"Saved volume to {file_path}")
    except Exception as e:
        logger.error(f"Error saving NIfTI file {file_path}: {e}")
        raise


def load_multimodal_mri(subject_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load multimodal MRI volumes for a subject
    
    Args:
        subject_dir: Directory containing modality files
        
    Returns:
        Tuple of (modality_volumes[4, H, W, D], segmentation_mask[H, W, D], affine)
    """
    modalities = DATASET_CONFIG["modalities"]
    modality_data = []
    affine = None
    
    for mod in modalities:
        # Expected file naming: t1.nii.gz, t1gd.nii.gz, t2.nii.gz, flair.nii.gz
        mod_file = os.path.join(subject_dir, f"{mod}.nii.gz")
        data, affine = load_nifti_volume(mod_file)
        modality_data.append(data)
    
    # Stack modalities along first axis
    modality_volumes = np.stack(modality_data, axis=0)  # [4, H, W, D]
    
    # Load segmentation mask
    seg_file = os.path.join(subject_dir, "seg.nii.gz")
    segmentation_mask, _ = load_nifti_volume(seg_file)
    
    logger.debug(f"Loaded multimodal MRI: modalities {modality_volumes.shape}, seg {segmentation_mask.shape}")
    return modality_volumes, segmentation_mask, affine


def get_subject_list(data_dir: str) -> List[str]:
    """
    Get list of subject directories
    
    Args:
        data_dir: Base data directory
        
    Returns:
        List of subject directory paths
    """
    subjects = []
    for subject_id in sorted(os.listdir(data_dir)):
        subject_path = os.path.join(data_dir, subject_id)
        if os.path.isdir(subject_path):
            subjects.append(subject_path)
    
    logger.info(f"Found {len(subjects)} subjects in {data_dir}")
    return subjects


def create_brain_mask(volume: np.ndarray, threshold: float = 50) -> np.ndarray:
    """
    Create a brain mask using intensity thresholding
    
    Args:
        volume: Input volume
        threshold: Intensity threshold
        
    Returns:
        Binary brain mask
    """
    mask = volume > threshold
    logger.debug(f"Created brain mask with threshold {threshold}")
    return mask


def get_class_distribution(labels: np.ndarray) -> Dict[int, int]:
    """
    Calculate class distribution in labels
    
    Args:
        labels: Label array
        
    Returns:
        Dictionary of class counts
    """
    unique, counts = np.unique(labels, return_counts=True)
    distribution = dict(zip(unique, counts))
    
    logger.info(f"Class distribution: {distribution}")
    return distribution


def normalize_volume(volume: np.ndarray, method: str = "z-score", 
                    mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Normalize volume using specified method
    
    Args:
        volume: Input volume
        method: "z-score" or "min-max"
        mask: Optional mask for in-brain normalization
        
    Returns:
        Normalized volume
    """
    if mask is not None:
        valid_voxels = volume[mask]
    else:
        valid_voxels = volume.flatten()
    
    if method == "z-score":
        mean = np.mean(valid_voxels)
        std = np.std(valid_voxels)
        normalized = (volume - mean) / (std + 1e-8)
    elif method == "min-max":
        min_val = np.min(valid_voxels)
        max_val = np.max(valid_voxels)
        normalized = (volume - min_val) / (max_val - min_val + 1e-8)
    else:
        logger.warning(f"Unknown normalization method {method}, returning original")
        normalized = volume
    
    return normalized


def extract_roi_voxels(volume: np.ndarray, mask: np.ndarray, 
                       positive_labels: List[int]) -> np.ndarray:
    """
    Extract voxel coordinates for positive labels
    
    Args:
        volume: Input volume
        mask: Segmentation mask
        positive_labels: List of label values to extract
        
    Returns:
        Array of [num_voxels, 3] coordinates
    """
    roi_mask = np.isin(mask, positive_labels)
    roi_voxels = np.argwhere(roi_mask)
    logger.debug(f"Extracted {len(roi_voxels)} ROI voxels")
    return roi_voxels


def connected_component_filter(mask: np.ndarray, min_size: int = 50) -> np.ndarray:
    """
    Remove small connected components from binary mask
    
    Args:
        mask: Binary mask
        min_size: Minimum component size to keep
        
    Returns:
        Filtered mask
    """
    from scipy import ndimage
    
    labeled, num_features = ndimage.label(mask)
    filtered_mask = np.zeros_like(mask)
    
    for component_id in range(1, num_features + 1):
        component = (labeled == component_id)
        if np.sum(component) >= min_size:
            filtered_mask[component] = 1
    
    logger.debug(f"Filtered connected components, kept {np.sum(filtered_mask)} voxels from {mask.sum()}")
    return filtered_mask


def save_config_yaml(config: Dict, output_path: str):
    """Save configuration as YAML file"""
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    logger.info(f"Saved configuration to {output_path}")


def create_3d_patch(volume: np.ndarray, center: Tuple[int, int, int], 
                    patch_size: int = 3) -> np.ndarray:
    """
    Extract 3D patch around center voxel
    
    Args:
        volume: Input volume
        center: Center coordinates (x, y, z)
        patch_size: Patch radius (total size = 2*patch_size+1)
        
    Returns:
        3D patch array
    """
    x, y, z = center
    half = patch_size // 2
    
    x_start = max(0, x - half)
    x_end = min(volume.shape[0], x + half + 1)
    y_start = max(0, y - half)
    y_end = min(volume.shape[1], y + half + 1)
    z_start = max(0, z - half)
    z_end = min(volume.shape[2], z + half + 1)
    
    patch = volume[x_start:x_end, y_start:y_end, z_start:z_end]
    
    # Pad if necessary
    if patch.shape != (2*half+1, 2*half+1, 2*half+1):
        padded_patch = np.zeros((2*half+1, 2*half+1, 2*half+1))
        padded_patch[:patch.shape[0], :patch.shape[1], :patch.shape[2]] = patch
        patch = padded_patch
    
    return patch


def voxel_wise_to_volume(predictions: np.ndarray, voxel_coords: np.ndarray, 
                         volume_shape: Tuple[int, int, int]) -> np.ndarray:
    """
    Convert voxel-wise predictions back to volume form
    
    Args:
        predictions: Prediction array [num_voxels]
        voxel_coords: Voxel coordinates [num_voxels, 3]
        volume_shape: Output volume shape
        
    Returns:
        Prediction volume
    """
    volume = np.zeros(volume_shape, dtype=np.uint8)
    for i, (x, y, z) in enumerate(voxel_coords):
        volume[x, y, z] = predictions[i]
    return volume
