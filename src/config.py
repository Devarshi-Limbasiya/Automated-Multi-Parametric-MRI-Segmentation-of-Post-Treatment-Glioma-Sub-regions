"""
Configuration settings for Glioma MRI Segmentation Pipeline
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "results" / "models"
LOGS_DIR = PROJECT_ROOT / "results" / "logs"

# Create directories if they don't exist
for dir_path in [DATA_DIR, RESULTS_DIR, MODELS_DIR, LOGS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Dataset Configuration
DATASET_CONFIG = {
    "name": "BraTS 2024 Adult Glioma",
    "modalities": ["t1", "t1gd", "t2", "flair"],
    "label_names": {
        0: "Background",
        1: "Necrotic/Non-enhancing core",
        2: "Edema",
        3: "Enhancing Tumor"
    },
    "volume_shape": (182, 218, 182),
}

# Preprocessing Configuration
PREPROCESSING_CONFIG = {
    "normalization_method": "z-score",  # z-score or min-max
    "normalize_per_modality": True,
    "apply_brain_mask": True,
    "clip_outliers": True,
    "outlier_percentile": (0.5, 99.5),
    "patch_size": 3,  # For 3D neighborhood extraction
}

# Feature Extraction Configuration
FEATURE_EXTRACTION_CONFIG = {
    "extract_intensity_features": True,
    "extract_gradient_features": True,
    "extract_texture_features": True,
    "extract_spatial_features": True,
    "extract_patch_features": True,
    "texture_window_size": 3,
    "patch_window_size": 5,
    "num_features": 142,  # Total planned features
}

# Model Configuration
MODEL_CONFIG = {
    "model_type": "cascade_random_forest",  # cascade_random_forest or single_rf
    "stage1": {
        "n_estimators": 100,
        "max_depth": 20,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "n_jobs": -1,
        "random_state": 42,
    },
    "stage2": {
        "n_estimators": 150,
        "max_depth": 25,
        "min_samples_split": 3,
        "min_samples_leaf": 1,
        "n_jobs": -1,
        "random_state": 42,
    },
    "class_weights": {
        0: 0.1,      # Background (lower weight)
        1: 2.0,      # Necrotic/Non-enhancing core
        2: 1.5,      # Edema
        3: 2.0,      # Enhancing Tumor
    },
}

# Training Configuration
TRAINING_CONFIG = {
    "train_test_split": 0.8,
    "validation_split": 0.1,
    "batch_size": 5000,  # For voxel-wise training
    "epoch_size": 50000,  # Voxels per epoch
    "class_balancing": True,
    "random_state": 42,
}

# Post-processing Configuration
POSTPROCESSING_CONFIG = {
    "apply_morphological_ops": True,
    "binary_closing_kernel_size": 3,
    "binary_opening_kernel_size": 3,
    "remove_small_components": True,
    "min_component_size": 50,
    "apply_active_contours": True,
    "active_contour_iterations": 100,
}

# Evaluation Configuration
EVALUATION_CONFIG = {
    "metrics": ["dice", "hausdorff", "sensitivity", "specificity"],
    "save_predictions": True,
    "save_visualizations": True,
}

# Logging Configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": str(LOGS_DIR / "segmentation.log"),
}

# Active Contour Configuration (Snake)
ACTIVE_CONTOUR_CONFIG = {
    "alpha": 0.015,      # Snake elasticity
    "beta": 10.0,        # Snake rigidity
    "gamma": 0.001,      # Explicit time stepping
    "w_line": 0.04,      # External force weight for edges
    "w_edge": -2.0,      # Edge detection weight
    "convergence": 2.0,  # Convergence threshold
}

# Data augmentation (if needed)
DATA_AUGMENTATION_CONFIG = {
    "apply_augmentation": False,
    "rotation_range": 15,
    "zoom_range": 0.1,
    "flip_probability": 0.5,
}

# GPU Configuration
GPU_CONFIG = {
    "use_gpu": False,  # Classical ML typically uses CPU
    "device_id": 0,
}

# Random seed for reproducibility
RANDOM_SEED = 42

# Segmentation label values
LABEL_BACKGROUND = 0
LABEL_NECROTIC = 1
LABEL_EDEMA = 2
LABEL_ENHANCING = 3

# Modality indices
MODALITY_T1 = 0
MODALITY_T1GD = 1
MODALITY_T2 = 2
MODALITY_FLAIR = 3

# Output configuration
OUTPUT_CONFIG = {
    "save_prediction_masks": True,
    "save_probability_maps": True,
    "save_visualization_images": True,
    "image_format": "nii.gz",
    "visualization_format": "png",
}
