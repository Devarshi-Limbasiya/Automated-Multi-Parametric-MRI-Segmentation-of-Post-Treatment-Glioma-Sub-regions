"""
Evaluation metrics and visualization for segmentation results
"""

import numpy as np
import logging
from typing import Dict, Tuple, Optional
from scipy.spatial.distance import directed_hausdorff
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from config import LABEL_BACKGROUND, LABEL_NECROTIC, LABEL_EDEMA, LABEL_ENHANCING, DATASET_CONFIG
from utils import logger

log = logging.getLogger(__name__)


class SegmentationMetrics:
    """Compute segmentation evaluation metrics"""
    
    @staticmethod
    def dice_score(predicted: np.ndarray, ground_truth: np.ndarray, label: int = None) -> float:
        """
        Compute Dice Similarity Coefficient
        
        Args:
            predicted: Predicted mask
            ground_truth: Ground truth mask
            label: Specific label to compute, None for all labels
            
        Returns:
            Dice score (0-1)
        """
        if label is not None:
            pred_binary = (predicted == label).astype(np.int32)
            gt_binary = (ground_truth == label).astype(np.int32)
        else:
            pred_binary = (predicted > 0).astype(np.int32)
            gt_binary = (ground_truth > 0).astype(np.int32)
        
        intersection = np.sum(pred_binary * gt_binary)
        union = np.sum(pred_binary) + np.sum(gt_binary)
        
        if union == 0:
            return 1.0 if intersection == 0 else 0.0
        
        dice = 2.0 * intersection / union
        return float(dice)
    
    @staticmethod
    def hausdorff_distance(predicted: np.ndarray, ground_truth: np.ndarray, label: int = None) -> float:
        """
        Compute Hausdorff distance between surfaces
        
        Args:
            predicted: Predicted mask
            ground_truth: Ground truth mask
            label: Specific label to compute
            
        Returns:
            Hausdorff distance in voxels
        """
        if label is not None:
            pred_coords = np.argwhere((predicted == label).astype(np.uint8))
            gt_coords = np.argwhere((ground_truth == label).astype(np.uint8))
        else:
            pred_coords = np.argwhere((predicted > 0).astype(np.uint8))
            gt_coords = np.argwhere((ground_truth > 0).astype(np.uint8))
        
        if len(pred_coords) == 0 or len(gt_coords) == 0:
            return float('inf')
        
        try:
            distance = max(
                directed_hausdorff(pred_coords, gt_coords)[0],
                directed_hausdorff(gt_coords, pred_coords)[0]
            )
            return float(distance)
        except:
            return float('inf')
    
    @staticmethod
    def sensitivity(predicted: np.ndarray, ground_truth: np.ndarray, label: int = None) -> float:
        """
        Compute sensitivity (True Positive Rate / Recall)
        
        Args:
            predicted: Predicted mask
            ground_truth: Ground truth mask
            label: Specific label to compute
            
        Returns:
            Sensitivity (0-1)
        """
        if label is not None:
            pred_binary = (predicted == label).astype(np.int32)
            gt_binary = (ground_truth == label).astype(np.int32)
        else:
            pred_binary = (predicted > 0).astype(np.int32)
            gt_binary = (ground_truth > 0).astype(np.int32)
        
        tp = np.sum(pred_binary * gt_binary)
        p = np.sum(gt_binary)
        
        if p == 0:
            return 0.0
        
        return float(tp / p)
    
    @staticmethod
    def specificity(predicted: np.ndarray, ground_truth: np.ndarray, label: int = None) -> float:
        """
        Compute specificity (True Negative Rate)
        
        Args:
            predicted: Predicted mask
            ground_truth: Ground truth mask
            label: Specific label to compute
            
        Returns:
            Specificity (0-1)
        """
        if label is not None:
            pred_binary = (predicted == label).astype(np.int32)
            gt_binary = (ground_truth == label).astype(np.int32)
        else:
            pred_binary = (predicted > 0).astype(np.int32)
            gt_binary = (ground_truth > 0).astype(np.int32)
        
        tn = np.sum((1 - pred_binary) * (1 - gt_binary))
        n = np.sum(1 - gt_binary)
        
        if n == 0:
            return 0.0
        
        return float(tn / n)
    
    @staticmethod
    def compute_all_metrics(predicted: np.ndarray, ground_truth: np.ndarray) -> Dict:
        """
        Compute all metrics for all labels
        
        Args:
            predicted: Predicted segmentation
            ground_truth: Ground truth segmentation
            
        Returns:
            Dictionary of all metrics
        """
        metrics = {}
        
        # Compute metrics for each label
        for label in np.unique(ground_truth):
            label_name = DATASET_CONFIG['label_names'].get(label, f"Label_{label}")
            
            metrics[f'dice_{label_name}'] = SegmentationMetrics.dice_score(
                predicted, ground_truth, label=label
            )
            metrics[f'hausdorff_{label_name}'] = SegmentationMetrics.hausdorff_distance(
                predicted, ground_truth, label=label
            )
            metrics[f'sensitivity_{label_name}'] = SegmentationMetrics.sensitivity(
                predicted, ground_truth, label=label
            )
            metrics[f'specificity_{label_name}'] = SegmentationMetrics.specificity(
                predicted, ground_truth, label=label
            )
        
        # Overall metrics for whole tumor (all non-background)
        metrics['dice_whole_tumor'] = SegmentationMetrics.dice_score(
            predicted, ground_truth, label=None
        )
        metrics['hausdorff_whole_tumor'] = SegmentationMetrics.hausdorff_distance(
            predicted, ground_truth, label=None
        )
        metrics['sensitivity_whole_tumor'] = SegmentationMetrics.sensitivity(
            predicted, ground_truth, label=None
        )
        metrics['specificity_whole_tumor'] = SegmentationMetrics.specificity(
            predicted, ground_truth, label=None
        )
        
        return metrics


class VisualizationUtils:
    """Utilities for visualizing segmentation results"""
    
    @staticmethod
    def plot_axial_slices(modalities: np.ndarray, predicted: np.ndarray, 
                         ground_truth: np.ndarray, slice_idx: int = None, 
                         save_path: str = None):
        """
        Plot axial slices with segmentation overlay
        
        Args:
            modalities: Multimodal volume [4, H, W, D]
            predicted: Predicted segmentation
            ground_truth: Ground truth segmentation
            slice_idx: Which slice to visualize (default: middle)
            save_path: Path to save figure
        """
        if slice_idx is None:
            slice_idx = modalities.shape[3] // 2
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        modality_names = DATASET_CONFIG['modalities']
        
        # Row 1: Modalities with ground truth overlay
        for i in range(4):
            ax = axes[0, i]
            slice_data = modalities[i, :, :, slice_idx]
            gt_slice = ground_truth[:, :, slice_idx]
            
            ax.imshow(slice_data, cmap='gray')
            mask = gt_slice > 0
            ax.contour(mask, colors='green', linewidths=1)
            ax.set_title(f'{modality_names[i].upper()}\n(GT)')
            ax.axis('off')
        
        # Row 2: Modalities with predicted overlay
        for i in range(4):
            ax = axes[1, i]
            slice_data = modalities[i, :, :, slice_idx]
            pred_slice = predicted[:, :, slice_idx]
            
            ax.imshow(slice_data, cmap='gray')
            mask = pred_slice > 0
            ax.contour(mask, colors='red', linewidths=1)
            ax.set_title(f'{modality_names[i].upper()}\n(Pred)')
            ax.axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            log.info(f"Saved visualization to {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_dice_distribution(dice_scores: list, save_path: str = None):
        """
        Plot distribution of Dice scores
        
        Args:
            dice_scores: List of Dice scores
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.hist(dice_scores, bins=30, edgecolor='black', alpha=0.7)
        ax.axvline(np.mean(dice_scores), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(dice_scores):.3f}')
        ax.axvline(np.median(dice_scores), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(dice_scores):.3f}')
        
        ax.set_xlabel('Dice Similarity Coefficient')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Dice Scores')
        ax.legend()
        ax.grid(alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            log.info(f"Saved Dice distribution plot to {save_path}")
        
        plt.close()
    
    @staticmethod
    def plot_metrics_comparison(metrics_dict: Dict, save_path: str = None):
        """
        Plot comparison of different metrics
        
        Args:
            metrics_dict: Dictionary of metrics
            save_path: Path to save figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        metric_names = list(metrics_dict.keys())
        metric_values = list(metrics_dict.values())
        
        # Filter numeric values
        metric_names_filtered = []
        metric_values_filtered = []
        for name, value in zip(metric_names, metric_values):
            try:
                val = float(value)
                if val != float('inf'):
                    metric_names_filtered.append(name)
                    metric_values_filtered.append(val)
            except:
                pass
        
        ax.barh(metric_names_filtered, metric_values_filtered)
        ax.set_xlabel('Score')
        ax.set_title('Segmentation Metrics')
        ax.set_xlim([0, 1])
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            log.info(f"Saved metrics comparison plot to {save_path}")
        
        plt.close()
