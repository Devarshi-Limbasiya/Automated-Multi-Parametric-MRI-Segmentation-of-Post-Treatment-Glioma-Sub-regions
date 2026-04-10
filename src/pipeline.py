"""
Main segmentation pipeline orchestrating all components
"""

import numpy as np
import logging
import os
from typing import Dict, Tuple, Optional
from pathlib import Path

from config import *
from utils import (
    load_multimodal_mri, save_nifti_volume, logger, 
    connected_component_filter, voxel_wise_to_volume
)
from preprocessing import MRIPreprocessor, prepare_voxel_dataset, apply_morphological_postprocessing
from feature_extraction import FeatureExtractor, compute_feature_importance
from models import CascadeRandomForest
from evaluation import SegmentationMetrics, VisualizationUtils

log = logging.getLogger(__name__)


class SegmentationPipeline:
    """Complete segmentation pipeline"""
    
    def __init__(self, config: dict = None, use_cascade: bool = True):
        """
        Initialize pipeline
        
        Args:
            config: Configuration dictionary
            use_cascade: Whether to use cascade or single RF model
        """
        self.config = config or {}
        self.use_cascade = use_cascade
        
        # Initialize components
        self.preprocessor = MRIPreprocessor(PREPROCESSING_CONFIG)
        self.feature_extractor = FeatureExtractor(FEATURE_EXTRACTION_CONFIG)
        
        if use_cascade:
            self.model = CascadeRandomForest(MODEL_CONFIG)
        else:
            from models import SimpleRandomForest
            self.model = SimpleRandomForest(MODEL_CONFIG)
        
        self.feature_names = []
        self.training_metrics = {}
        self.voxel_coords_train = None
        
        log.info("Segmentation pipeline initialized")
    
    def train(self, subject_dirs: list, num_samples: int = None) -> Dict:
        """
        Train segmentation model on dataset
        
        Args:
            subject_dirs: List of subject directories
            num_samples: Maximum number of subjects to use for training
            
        Returns:
            Training metrics dictionary
        """
        log.info(f"Starting training on {len(subject_dirs)} subjects")
        
        all_features = []
        all_labels = []
        all_voxel_coords = []
        
        # Collect training data
        num_to_process = min(num_samples or len(subject_dirs), len(subject_dirs))
        
        for idx, subject_dir in enumerate(subject_dirs[:num_to_process]):
            log.info(f"Processing subject {idx+1}/{num_to_process}: {subject_dir}")
            
            try:
                # Load data
                modalities, seg_mask, affine = load_multimodal_mri(subject_dir)
                
                # Preprocess
                preprocessed_vol, brain_mask = self.preprocessor.preprocess(modalities, seg_mask)
                
                # Prepare voxel dataset
                voxel_coords, intensities, labels = prepare_voxel_dataset(
                    preprocessed_vol, seg_mask, brain_mask
                )
                
                # Extract features
                features, self.feature_names = self.feature_extractor.extract_all_features(
                    preprocessed_vol, voxel_coords, brain_mask
                )
                
                all_features.append(features)
                all_labels.append(labels)
                all_voxel_coords.append(voxel_coords)
                
                log.info(f"Subject {idx+1}: Extracted {features.shape[0]} voxels, {features.shape[1]} features")
                
            except Exception as e:
                log.error(f"Error processing subject {subject_dir}: {e}")
                continue
        
        # Concatenate all data
        if all_features:
            X_train = np.vstack(all_features)
            y_train = np.hstack(all_labels)
            
            log.info(f"Total training data: {X_train.shape[0]} voxels, {X_train.shape[1]} features")
            
            # Train model
            self.training_metrics = self.model.train(X_train, y_train)
            
            log.info("Training complete")
            return self.training_metrics
        else:
            log.error("No training data collected")
            return {}
    
    def segment(self, subject_dir: str, save_output: bool = True) -> Tuple[np.ndarray, Dict]:
        """
        Segment a single subject
        
        Args:
            subject_dir: Subject directory
            save_output: Whether to save output files
            
        Returns:
            Tuple of (prediction_volume, metrics_dict)
        """
        log.info(f"Segmenting subject: {subject_dir}")
        
        # Load data
        modalities, gt_mask, affine = load_multimodal_mri(subject_dir)
        original_shape = modalities.shape[1:]
        
        # Preprocess
        preprocessed_vol, brain_mask = self.preprocessor.preprocess(modalities, gt_mask)
        
        # Prepare voxels for prediction
        voxel_coords = np.argwhere(brain_mask > 0)
        
        # Extract features
        features, _ = self.feature_extractor.extract_all_features(
            preprocessed_vol, voxel_coords, brain_mask
        )
        
        # Predict
        log.info(f"Making predictions for {len(voxel_coords)} voxels")
        predictions = self.model.predict(features)
        
        # Convert back to volume
        pred_volume = voxel_wise_to_volume(predictions, voxel_coords, original_shape)
        
        # Post-processing
        log.info("Applying post-processing")
        pred_volume = self._apply_postprocessing(pred_volume)
        
        # Evaluation
        metrics = SegmentationMetrics.compute_all_metrics(pred_volume, gt_mask)
        
        # Save outputs
        if save_output:
            self._save_results(subject_dir, pred_volume, affine, metrics)
            self._visualize_results(modalities, pred_volume, gt_mask, subject_dir)
        
        log.info(f"Segmentation complete. Dice (WT): {metrics.get('dice_whole_tumor', 0):.4f}")
        
        return pred_volume, metrics
    
    def _apply_postprocessing(self, prediction_mask: np.ndarray) -> np.ndarray:
        """Apply post-processing to predictions"""
        postproc_config = POSTPROCESSING_CONFIG
        
        # Apply morphological operations
        if postproc_config.get("apply_morphological_ops", True):
            # Binary closing
            if postproc_config.get("binary_closing_kernel_size", 0) > 0:
                kernel_size = postproc_config.get("binary_closing_kernel_size", 3)
                prediction_mask = apply_morphological_postprocessing(
                    prediction_mask > 0, kernel_size=kernel_size, operation="closing"
                ).astype(np.uint8)
            
            # Binary opening
            if postproc_config.get("binary_opening_kernel_size", 0) > 0:
                kernel_size = postproc_config.get("binary_opening_kernel_size", 3)
                prediction_mask = apply_morphological_postprocessing(
                    prediction_mask > 0, kernel_size=kernel_size, operation="opening"
                ).astype(np.uint8)
        
        # Remove small components
        if postproc_config.get("remove_small_components", True):
            min_size = postproc_config.get("min_component_size", 50)
            binary_mask = (prediction_mask > 0).astype(np.uint8)
            binary_mask = connected_component_filter(binary_mask, min_size=min_size)
            prediction_mask = binary_mask * prediction_mask.max()
        
        return prediction_mask
    
    def _save_results(self, subject_dir: str, prediction: np.ndarray, 
                     affine: np.ndarray, metrics: Dict):
        """Save segmentation results"""
        subject_name = os.path.basename(subject_dir)
        output_dir = RESULTS_DIR / subject_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save prediction mask
        pred_path = output_dir / "prediction.nii.gz"
        save_nifti_volume(prediction, str(pred_path), affine)
        
        # Save metrics
        metrics_path = output_dir / "metrics.txt"
        with open(metrics_path, 'w') as f:
            for key, value in metrics.items():
                f.write(f"{key}: {value}\n")
        
        log.info(f"Saved results to {output_dir}")
    
    def _visualize_results(self, modalities: np.ndarray, prediction: np.ndarray,
                          ground_truth: np.ndarray, subject_dir: str):
        """Visualize segmentation results"""
        subject_name = os.path.basename(subject_dir)
        output_dir = RESULTS_DIR / subject_name
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Plot axial slices
        viz_path = output_dir / "segmentation_visualization.png"
        VisualizationUtils.plot_axial_slices(
            modalities, prediction, ground_truth, save_path=str(viz_path)
        )
        
        log.info(f"Saved visualization to {viz_path}")
    
    def evaluate_on_dataset(self, subject_dirs: list) -> Dict:
        """
        Evaluate model on multiple subjects
        
        Args:
            subject_dirs: List of subject directories
            
        Returns:
            Aggregated evaluation metrics
        """
        log.info(f"Evaluating on {len(subject_dirs)} subjects")
        
        all_metrics = {}
        dice_scores = []
        
        for subject_dir in subject_dirs:
            try:
                _, metrics = self.segment(subject_dir, save_output=True)
                
                dice = metrics.get('dice_whole_tumor', 0)
                dice_scores.append(dice)
                
                # Store all metrics
                for key, value in metrics.items():
                    if key not in all_metrics:
                        all_metrics[key] = []
                    try:
                        all_metrics[key].append(float(value))
                    except:
                        pass
                
            except Exception as e:
                log.error(f"Error evaluating subject {subject_dir}: {e}")
                continue
        
        # Aggregate metrics
        aggregated = {}
        for key, values in all_metrics.items():
            if values:
                aggregated[f"{key}_mean"] = np.mean(values)
                aggregated[f"{key}_std"] = np.std(values)
                aggregated[f"{key}_median"] = np.median(values)
        
        # Plot Dice distribution
        if dice_scores:
            viz_path = RESULTS_DIR / "dice_distribution.png"
            VisualizationUtils.plot_dice_distribution(dice_scores, save_path=str(viz_path))
            
            log.info(f"Mean Dice: {np.mean(dice_scores):.4f}")
            log.info(f"Median Dice: {np.median(dice_scores):.4f}")
            log.info(f"Std Dice: {np.std(dice_scores):.4f}")
        
        return aggregated
    
    def get_feature_importance(self) -> Dict:
        """Get feature importance from trained model"""
        if hasattr(self.model, 'stage1_model') and self.model.stage1_model:
            importance = compute_feature_importance(
                self.model.stage1_model, 
                self.feature_names
            )
            return importance
        elif hasattr(self.model, 'model') and self.model.model:
            importance = compute_feature_importance(
                self.model.model,
                self.feature_names
            )
            return importance
        else:
            log.warning("No model available for feature importance")
            return {}
    
    def save_model(self, filepath: str):
        """Save trained model"""
        self.model.save(filepath)
        log.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        self.model.load(filepath)
        log.info(f"Model loaded from {filepath}")
