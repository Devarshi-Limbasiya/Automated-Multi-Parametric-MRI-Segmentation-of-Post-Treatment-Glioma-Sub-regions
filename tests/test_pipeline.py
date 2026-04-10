"""
Unit tests for segmentation pipeline components
"""

import unittest
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config import DATASET_CONFIG, MODEL_CONFIG
from utils import create_brain_mask, normalize_volume, get_class_distribution
from preprocessing import apply_morphological_postprocessing
from evaluation import SegmentationMetrics


class TestUtilities(unittest.TestCase):
    """Test utility functions"""
    
    def test_brain_mask_creation(self):
        """Test brain mask creation"""
        volume = np.random.rand(100, 100, 100) * 100
        mask = create_brain_mask(volume, threshold=50)
        
        self.assertEqual(mask.shape, volume.shape)
        self.assertTrue(np.all((mask == 0) | (mask == 1)))
    
    def test_volume_normalization(self):
        """Test volume normalization"""
        volume = np.random.rand(50, 50, 50) * 100 + 50
        
        # Z-score normalization
        normalized = normalize_volume(volume, method="z-score")
        self.assertAlmostEqual(np.mean(normalized), 0, places=5)
        self.assertAlmostEqual(np.std(normalized), 1, places=5)
        
        # Min-max normalization
        normalized_mm = normalize_volume(volume, method="min-max")
        self.assertGreaterEqual(np.min(normalized_mm), 0)
        self.assertLessEqual(np.max(normalized_mm), 1)
    
    def test_class_distribution(self):
        """Test class distribution calculation"""
        labels = np.array([0, 0, 1, 2, 2, 2, 3])
        dist = get_class_distribution(labels)
        
        self.assertEqual(dist[0], 2)
        self.assertEqual(dist[1], 1)
        self.assertEqual(dist[2], 3)
        self.assertEqual(dist[3], 1)


class TestPreprocessing(unittest.TestCase):
    """Test preprocessing functions"""
    
    def test_morphological_operations(self):
        """Test morphological post-processing"""
        # Create test mask
        mask = np.zeros((50, 50, 50), dtype=np.uint8)
        mask[20:30, 20:30, 20:30] = 1
        
        # Apply closing
        closed = apply_morphological_postprocessing(mask, kernel_size=3, operation="closing")
        
        self.assertEqual(closed.shape, mask.shape)
        self.assertTrue(np.all((closed == 0) | (closed == 1)))


class TestEvaluation(unittest.TestCase):
    """Test evaluation metrics"""
    
    def test_dice_score_perfect(self):
        """Test Dice score for perfect predictions"""
        volume = np.ones((50, 50, 50))
        dice = SegmentationMetrics.dice_score(volume, volume)
        self.assertAlmostEqual(dice, 1.0, places=5)
    
    def test_dice_score_zero(self):
        """Test Dice score for completely wrong predictions"""
        pred = np.ones((50, 50, 50))
        gt = np.zeros((50, 50, 50))
        dice = SegmentationMetrics.dice_score(pred, gt)
        self.assertAlmostEqual(dice, 0.0, places=5)
    
    def test_sensitivity(self):
        """Test sensitivity metric"""
        pred = np.ones((50, 50, 50))
        gt = np.ones((50, 50, 50))
        sens = SegmentationMetrics.sensitivity(pred, gt)
        self.assertAlmostEqual(sens, 1.0, places=5)
    
    def test_specificity(self):
        """Test specificity metric"""
        pred = np.zeros((50, 50, 50))
        gt = np.zeros((50, 50, 50))
        spec = SegmentationMetrics.specificity(pred, gt)
        self.assertAlmostEqual(spec, 1.0, places=5)


class TestConfiguration(unittest.TestCase):
    """Test configuration values"""
    
    def test_dataset_config(self):
        """Test dataset configuration"""
        self.assertIn('modalities', DATASET_CONFIG)
        self.assertEqual(len(DATASET_CONFIG['modalities']), 4)
        self.assertIn('label_names', DATASET_CONFIG)
    
    def test_model_config(self):
        """Test model configuration"""
        self.assertIn('stage1', MODEL_CONFIG)
        self.assertIn('stage2', MODEL_CONFIG)
        self.assertIn('n_estimators', MODEL_CONFIG['stage1'])
        self.assertIn('max_depth', MODEL_CONFIG['stage1'])


if __name__ == '__main__':
    unittest.main()
