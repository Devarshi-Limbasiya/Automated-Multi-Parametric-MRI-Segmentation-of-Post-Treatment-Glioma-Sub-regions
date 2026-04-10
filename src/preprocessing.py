"""
Data preprocessing module for MRI volume preparation
"""

import numpy as np
from typing import Tuple, Optional
import logging
from scipy import ndimage

from config import PREPROCESSING_CONFIG, DATASET_CONFIG
from utils import normalize_volume, create_brain_mask, logger

# Get logger
log = logging.getLogger(__name__)


class MRIPreprocessor:
    """Handle preprocessing of multimodal MRI volumes"""
    
    def __init__(self, config: dict = None):
        """
        Initialize preprocessor
        
        Args:
            config: Preprocessing configuration dict
        """
        self.config = config or PREPROCESSING_CONFIG
        self.brain_mask = None
        self.normalization_params = {}
    
    def preprocess(self, modality_volumes: np.ndarray, 
                   segmentation_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply preprocessing pipeline to multimodal volumes
        
        Args:
            modality_volumes: Array of shape [4, H, W, D]
            segmentation_mask: Optional mask for training
            
        Returns:
            Tuple of (preprocessed_volumes, brain_mask)
        """
        log.info(f"Starting preprocessing pipeline on volume shape {modality_volumes.shape}")
        
        # Step 1: Create brain mask from first modality
        if self.config.get("apply_brain_mask", True):
            self.brain_mask = self._create_brain_mask(modality_volumes[0])
        else:
            self.brain_mask = np.ones_like(modality_volumes[0], dtype=bool)
        
        # Step 2: Normalize each modality independently
        preprocessed_volumes = np.zeros_like(modality_volumes, dtype=np.float32)
        for i, modality in enumerate(DATASET_CONFIG["modalities"]):
            preprocessed_volumes[i] = self._normalize_modality(
                modality_volumes[i], 
                modality=modality
            )
        
        # Step 3: Clip outliers if configured
        if self.config.get("clip_outliers", True):
            percentile_range = self.config.get("outlier_percentile", (0.5, 99.5))
            preprocessed_volumes = self._clip_outliers(preprocessed_volumes, percentile_range)
        
        log.info(f"Preprocessing complete. Output shape: {preprocessed_volumes.shape}")
        return preprocessed_volumes, self.brain_mask
    
    def _create_brain_mask(self, modality: np.ndarray) -> np.ndarray:
        """
        Create binary brain mask
        
        Args:
            modality: Single modality volume
            
        Returns:
            Binary brain mask
        """
        # Use adaptive thresholding
        threshold = 0.1 * np.max(modality)
        mask = modality > threshold
        
        # Apply morphological operations to clean up mask
        from scipy.ndimage import binary_closing, binary_opening
        mask = binary_opening(mask, structure=np.ones((3, 3, 3)))
        mask = binary_closing(mask, structure=np.ones((3, 3, 3)))
        
        brain_voxels = np.sum(mask)
        log.debug(f"Created brain mask with {brain_voxels} voxels")
        return mask
    
    def _normalize_modality(self, modality: np.ndarray, modality: str = None) -> np.ndarray:
        """
        Normalize single modality using z-score
        
        Args:
            modality: Input volume
            modality: Modality name for logging
            
        Returns:
            Normalized volume
        """
        # Use brain mask for normalization if available
        if self.brain_mask is not None:
            valid_voxels = modality[self.brain_mask]
        else:
            valid_voxels = modality[modality > 0]
        
        mean = np.mean(valid_voxels)
        std = np.std(valid_voxels)
        
        # Z-score normalization
        normalized = (modality - mean) / (std + 1e-8)
        
        # Store parameters
        if modality:
            self.normalization_params[modality] = {"mean": mean, "std": std}
        
        return normalized
    
    def _clip_outliers(self, volumes: np.ndarray, percentile_range: Tuple[float, float]) -> np.ndarray:
        """
        Clip intensity outliers using percentile thresholding
        
        Args:
            volumes: Input volumes [C, H, W, D]
            percentile_range: Tuple of (lower, upper) percentile
            
        Returns:
            Clipped volumes
        """
        clipped = np.zeros_like(volumes)
        
        for c in range(volumes.shape[0]):
            vol = volumes[c].flatten()
            valid_vol = vol[vol != 0]
            
            if len(valid_vol) > 0:
                lower = np.percentile(valid_vol, percentile_range[0])
                upper = np.percentile(valid_vol, percentile_range[1])
                clipped[c] = np.clip(volumes[c], lower, upper)
            else:
                clipped[c] = volumes[c]
        
        log.debug(f"Clipped outliers using percentiles {percentile_range}")
        return clipped


def prepare_voxel_dataset(preprocessed_volumes: np.ndarray, 
                          segmentation_mask: np.ndarray,
                          brain_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare voxel-wise training data from preprocessed volumes
    
    Args:
        preprocessed_volumes: Shape [C, H, W, D]
        segmentation_mask: Shape [H, W, D]
        brain_mask: Binary mask for brain region
        
    Returns:
        Tuple of (voxel_coordinates, intensities, labels)
    """
    h, w, d = segmentation_mask.shape
    
    # Get all voxels inside brain mask
    brain_voxels = np.argwhere(brain_mask)
    
    # Extract intensities for these voxels
    intensities = preprocessed_volumes[:, brain_voxels[:, 0], brain_voxels[:, 1], brain_voxels[:, 2]].T
    
    # Extract labels
    labels = segmentation_mask[brain_voxels[:, 0], brain_voxels[:, 1], brain_voxels[:, 2]]
    
    log.info(f"Prepared voxel dataset: {brain_voxels.shape[0]} voxels")
    
    return brain_voxels, intensities, labels


def apply_morphological_postprocessing(prediction_mask: np.ndarray, 
                                       kernel_size: int = 3,
                                       operation: str = "closing") -> np.ndarray:
    """
    Apply morphological operations for post-processing
    
    Args:
        prediction_mask: Binary prediction mask
        kernel_size: Size of morphological kernel
        operation: "opening" or "closing"
        
    Returns:
        Post-processed mask
    """
    kernel = np.ones((kernel_size, kernel_size, kernel_size))
    
    if operation == "opening":
        processed = ndimage.binary_opening(prediction_mask, structure=kernel)
    elif operation == "closing":
        processed = ndimage.binary_closing(prediction_mask, structure=kernel)
    else:
        log.warning(f"Unknown operation {operation}, returning original")
        processed = prediction_mask
    
    log.debug(f"Applied {operation} post-processing")
    return processed
