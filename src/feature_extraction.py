"""
Feature extraction module for computing handcrafted voxel descriptors
"""

import numpy as np
from typing import Tuple, List, Optional
import logging
from scipy import ndimage
from skimage.feature import greycomatrix, greycoprops

from config import FEATURE_EXTRACTION_CONFIG, DATASET_CONFIG
from utils import create_3d_patch, logger

log = logging.getLogger(__name__)


class FeatureExtractor:
    """Extract handcrafted voxel-wise features"""
    
    def __init__(self, config: dict = None):
        """
        Initialize feature extractor
        
        Args:
            config: Feature extraction configuration
        """
        self.config = config or FEATURE_EXTRACTION_CONFIG
        self.feature_names = []
    
    def extract_all_features(self, preprocessed_volumes: np.ndarray,
                            voxel_coords: np.ndarray,
                            brain_mask: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """
        Extract all features for specified voxels
        
        Args:
            preprocessed_volumes: Shape [C, H, W, D]
            voxel_coords: Shape [N, 3] voxel coordinates
            brain_mask: Brain mask volume
            
        Returns:
            Tuple of (features [N, features], feature_names)
        """
        log.info(f"Extracting features for {len(voxel_coords)} voxels")
        
        num_voxels = len(voxel_coords)
        feature_list = []
        feature_names = []
        
        # 1. Intensity features (4 channels x 4 modalities = 4 features)
        if self.config.get("extract_intensity_features", True):
            int_features = self._extract_intensity_features(preprocessed_volumes, voxel_coords)
            feature_list.append(int_features)
            feature_names.extend([f"intensity_modality_{i}" for i in range(4)])
        
        # 2. Gradient features (4 modalities = 4 features)
        if self.config.get("extract_gradient_features", True):
            grad_features = self._extract_gradient_features(preprocessed_volumes, voxel_coords)
            feature_list.append(grad_features)
            feature_names.extend([f"gradient_modality_{i}" for i in range(4)])
        
        # 3. Texture features (GLCM: 4 modalities * 4 texture props = 16 features)
        if self.config.get("extract_texture_features", True):
            texture_features = self._extract_texture_features(preprocessed_volumes, voxel_coords)
            feature_list.append(texture_features)
            num_texture_props = texture_features.shape[1] // 4
            for mod in range(4):
                for prop in range(num_texture_props):
                    feature_names.append(f"texture_modality_{mod}_prop_{prop}")
        
        # 4. Spatial features (coordinates + radial distance = 4 features)
        if self.config.get("extract_spatial_features", True):
            spatial_features = self._extract_spatial_features(preprocessed_volumes, voxel_coords, brain_mask)
            feature_list.append(spatial_features)
            feature_names.extend(["spatial_x", "spatial_y", "spatial_z", "radial_distance"])
        
        # 5. Neighborhood patch features (flattened 3D neighborhood)
        if self.config.get("extract_patch_features", True):
            patch_features = self._extract_patch_features(preprocessed_volumes, voxel_coords)
            feature_list.append(patch_features)
            patch_size = self.config.get("patch_window_size", 5)
            num_patch_features = (patch_size ** 3) * 4
            feature_names.extend([f"patch_{i}" for i in range(num_patch_features)])
        
        # Concatenate all features
        if feature_list:
            features = np.hstack(feature_list).astype(np.float32)
        else:
            features = np.zeros((num_voxels, 1), dtype=np.float32)
        
        log.info(f"Extracted {features.shape[1]} features total")
        self.feature_names = feature_names
        
        return features, feature_names
    
    def _extract_intensity_features(self, volumes: np.ndarray, voxel_coords: np.ndarray) -> np.ndarray:
        """Extract raw intensity at each voxel (4 features)"""
        intensities = np.zeros((len(voxel_coords), 4), dtype=np.float32)
        
        for i, (x, y, z) in enumerate(voxel_coords):
            for c in range(4):
                intensities[i, c] = volumes[c, x, y, z]
        
        return intensities
    
    def _extract_gradient_features(self, volumes: np.ndarray, voxel_coords: np.ndarray) -> np.ndarray:
        """Extract gradient magnitude at each voxel (4 features)"""
        gradients = np.zeros((len(voxel_coords), 4), dtype=np.float32)
        
        # Compute gradients for each modality
        for c in range(4):
            gx, gy, gz = np.gradient(volumes[c])
            grad_mag = np.sqrt(gx**2 + gy**2 + gz**2)
            
            for i, (x, y, z) in enumerate(voxel_coords):
                gradients[i, c] = grad_mag[x, y, z]
        
        return gradients
    
    def _extract_texture_features(self, volumes: np.ndarray, voxel_coords: np.ndarray) -> np.ndarray:
        """Extract GLCM texture features (4 modalities * 4 properties = 16 features)"""
        texture_window = self.config.get("texture_window_size", 3)
        half_window = texture_window // 2
        
        # Properties to compute: contrast, correlation, energy, homogeneity
        properties = ['contrast', 'correlation', 'energy', 'homogeneity']
        num_props = len(properties)
        
        texture_features = np.zeros((len(voxel_coords), 4 * num_props), dtype=np.float32)
        
        for i, (x, y, z) in enumerate(voxel_coords):
            for c in range(4):
                # Extract neighborhood patch
                x_start = max(0, x - half_window)
                x_end = min(volumes.shape[1], x + half_window + 1)
                y_start = max(0, y - half_window)
                y_end = min(volumes.shape[2], y + half_window + 1)
                z_start = max(0, z - half_window)
                z_end = min(volumes.shape[3], z + half_window + 1)
                
                patch = volumes[c, x_start:x_end, y_start:y_end, z_start:z_end]
                
                if patch.size > 0:
                    # Compute GLCM for 2D slices at z
                    try:
                        glcm = greycomatrix(
                            (patch[:, :, patch.shape[2]//2] * 255).astype(np.uint8),
                            distances=[1],
                            angles=[0, np.pi/4, np.pi/2, 3*np.pi/4]
                        )
                        
                        for prop_idx, prop in enumerate(properties):
                            glcm_prop = greycoprops(glcm, prop)
                            texture_features[i, c * num_props + prop_idx] = np.mean(glcm_prop)
                    except:
                        # Default values if GLCM fails
                        texture_features[i, c * num_props:c * num_props + num_props] = 0.0
        
        return texture_features
    
    def _extract_spatial_features(self, volumes: np.ndarray, voxel_coords: np.ndarray, 
                                  brain_mask: np.ndarray) -> np.ndarray:
        """
        Extract spatial features: normalized coordinates and distance from brain center (4 features)
        """
        spatial_features = np.zeros((len(voxel_coords), 4), dtype=np.float32)
        
        # Get brain center
        brain_voxels = np.argwhere(brain_mask > 0)
        brain_center = np.mean(brain_voxels, axis=0)
        
        for i, (x, y, z) in enumerate(voxel_coords):
            # Normalized spatial coordinates
            spatial_features[i, 0] = x / volumes.shape[1]
            spatial_features[i, 1] = y / volumes.shape[2]
            spatial_features[i, 2] = z / volumes.shape[3]
            
            # Radial distance from brain center
            distance = np.sqrt((x - brain_center[0])**2 + 
                             (y - brain_center[1])**2 + 
                             (z - brain_center[2])**2)
            spatial_features[i, 3] = distance
        
        return spatial_features
    
    def _extract_patch_features(self, volumes: np.ndarray, voxel_coords: np.ndarray) -> np.ndarray:
        """
        Extract neighborhood patch features (flattened 3D neighborhood)
        """
        patch_size = self.config.get("patch_window_size", 5)
        half_patch = patch_size // 2
        num_patches = patch_size ** 3 * 4
        
        patch_features = np.zeros((len(voxel_coords), num_patches), dtype=np.float32)
        
        for i, (x, y, z) in enumerate(voxel_coords):
            x_start = max(0, x - half_patch)
            x_end = min(volumes.shape[1], x + half_patch + 1)
            y_start = max(0, y - half_patch)
            y_end = min(volumes.shape[2], y + half_patch + 1)
            z_start = max(0, z - half_patch)
            z_end = min(volumes.shape[3], z + half_patch + 1)
            
            patch = volumes[:, x_start:x_end, y_start:y_end, z_start:z_end]
            
            # Resize patch to standard size if needed
            if patch.shape != (4, patch_size, patch_size, patch_size):
                resized_patch = np.zeros((4, patch_size, patch_size, patch_size), dtype=np.float32)
                resized_patch[:, :patch.shape[1], :patch.shape[2], :patch.shape[3]] = patch
                patch = resized_patch
            
            # Flatten and store
            patch_flat = patch.flatten()
            patch_features[i, :len(patch_flat)] = patch_flat
        
        return patch_features


def compute_feature_importance(model, feature_names: List[str]) -> dict:
    """
    Extract feature importance from trained model
    
    Args:
        model: Trained scikit-learn model
        feature_names: List of feature names
        
    Returns:
        Dictionary mapping feature names to importance scores
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_importance = dict(zip(feature_names, importances))
        
        # Sort by importance
        sorted_importance = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        
        log.info(f"Top 10 important features:")
        for name, imp in sorted_importance[:10]:
            log.info(f"  {name}: {imp:.4f}")
        
        return feature_importance
    else:
        log.warning("Model does not have feature_importances_ attribute")
        return {}
