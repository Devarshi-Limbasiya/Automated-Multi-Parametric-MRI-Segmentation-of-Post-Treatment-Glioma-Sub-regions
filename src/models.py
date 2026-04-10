"""
Machine learning models for tumor segmentation
"""

import numpy as np
import logging
from typing import Tuple, Optional, Dict
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import joblib

from config import MODEL_CONFIG, TRAINING_CONFIG, LABEL_BACKGROUND, LABEL_NECROTIC, LABEL_EDEMA, LABEL_ENHANCING
from utils import logger

log = logging.getLogger(__name__)


class CascadeRandomForest:
    """Two-stage cascade Random Forest for tumor segmentation"""
    
    def __init__(self, config: dict = None):
        """
        Initialize cascade classifier
        
        Args:
            config: Model configuration dict
        """
        self.config = config or MODEL_CONFIG
        self.stage1_model = None
        self.stage2_model = None
        self.scaler_stage1 = StandardScaler()
        self.scaler_stage2 = StandardScaler()
        self.class_weights = self.config.get("class_weights", {})
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              validation_data: Optional[Tuple] = None) -> Dict:
        """
        Train cascade classifier
        
        Args:
            X_train: Training features [N, features]
            y_train: Training labels [N]
            validation_data: Optional (X_val, y_val) tuple
            
        Returns:
            Dictionary with training metrics
        """
        log.info("Starting cascade classifier training")
        metrics = {}
        
        # Stage 1: Train coarse detector
        log.info("Training Stage 1 (Coarse Detector)")
        stage1_metrics = self._train_stage1(X_train, y_train)
        metrics['stage1'] = stage1_metrics
        
        # Stage 2: Train boundary refiner
        log.info("Training Stage 2 (Boundary Refiner)")
        # Get Stage 1 predictions on training set
        stage1_predictions = self.stage1_model.predict(X_train)
        
        # Use Stage 1 predictions to select candidate voxels for Stage 2
        candidate_mask = stage1_predictions > 0  # Non-background
        
        if np.sum(candidate_mask) > 0:
            X_stage2 = X_train[candidate_mask]
            y_stage2 = y_train[candidate_mask]
            
            stage2_metrics = self._train_stage2(X_stage2, y_stage2)
            metrics['stage2'] = stage2_metrics
        else:
            log.warning("No candidates from Stage 1, using random subset for Stage 2")
            mask = np.random.choice(len(X_train), size=int(0.5 * len(X_train)), replace=False)
            stage2_metrics = self._train_stage2(X_train[mask], y_train[mask])
            metrics['stage2'] = stage2_metrics
        
        log.info("Cascade classifier training complete")
        return metrics
    
    def _train_stage1(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Train Stage 1 coarse detector"""
        # Scale features
        X_scaled = self.scaler_stage1.fit_transform(X)
        
        # Create balanced dataset (focus on tumor vs background)
        background_mask = y == LABEL_BACKGROUND
        tumor_mask = y > LABEL_BACKGROUND
        
        # Sample balanced subset
        num_background = min(np.sum(background_mask), 50000)
        num_tumor = min(np.sum(tumor_mask), 50000)
        
        bg_indices = np.where(background_mask)[0]
        tumor_indices = np.where(tumor_mask)[0]
        
        selected_bg = np.random.choice(bg_indices, size=num_background, replace=False)
        selected_tumor = np.random.choice(tumor_indices, size=num_tumor, replace=False)
        selected_indices = np.concatenate([selected_bg, selected_tumor])
        
        X_balanced = X_scaled[selected_indices]
        y_balanced = y[selected_indices]
        
        # Compute class weights
        classes = np.unique(y_balanced)
        class_weights_computed = compute_class_weight(
            'balanced',
            classes=classes,
            y=y_balanced
        )
        sample_weights = class_weights_computed[y_balanced]
        
        # Train stage 1
        self.stage1_model = RandomForestClassifier(
            n_estimators=self.config['stage1']['n_estimators'],
            max_depth=self.config['stage1']['max_depth'],
            min_samples_split=self.config['stage1']['min_samples_split'],
            min_samples_leaf=self.config['stage1']['min_samples_leaf'],
            n_jobs=self.config['stage1']['n_jobs'],
            random_state=self.config['stage1']['random_state'],
            verbose=1
        )
        
        self.stage1_model.fit(X_balanced, y_balanced, sample_weight=sample_weights)
        
        # Evaluate on training set
        train_accuracy = self.stage1_model.score(X_scaled, y)
        
        metrics = {
            'train_accuracy': train_accuracy,
            'num_samples': len(X_balanced),
            'class_distribution': dict(zip(*np.unique(y_balanced, return_counts=True)))
        }
        
        log.info(f"Stage 1 training accuracy: {train_accuracy:.4f}")
        return metrics
    
    def _train_stage2(self, X: np.ndarray, y: np.ndarray) -> Dict:
        """Train Stage 2 boundary refiner"""
        # Scale features
        X_scaled = self.scaler_stage2.fit_transform(X)
        
        # Compute balanced class weights
        classes = np.unique(y)
        class_weights_computed = compute_class_weight(
            'balanced',
            classes=classes,
            y=y
        )
        sample_weights = class_weights_computed[y]
        
        # Train stage 2
        self.stage2_model = RandomForestClassifier(
            n_estimators=self.config['stage2']['n_estimators'],
            max_depth=self.config['stage2']['max_depth'],
            min_samples_split=self.config['stage2']['min_samples_split'],
            min_samples_leaf=self.config['stage2']['min_samples_leaf'],
            n_jobs=self.config['stage2']['n_jobs'],
            random_state=self.config['stage2']['random_state'],
            verbose=1
        )
        
        self.stage2_model.fit(X_scaled, y, sample_weight=sample_weights)
        
        # Evaluate on training set
        train_accuracy = self.stage2_model.score(X_scaled, y)
        
        metrics = {
            'train_accuracy': train_accuracy,
            'num_samples': len(X),
            'class_distribution': dict(zip(*np.unique(y, return_counts=True)))
        }
        
        log.info(f"Stage 2 training accuracy: {train_accuracy:.4f}")
        return metrics
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using cascade classifier
        
        Args:
            X: Feature array [N, features]
            
        Returns:
            Predictions [N]
        """
        if self.stage1_model is None or self.stage2_model is None:
            raise ValueError("Model not trained yet")
        
        # Stage 1: Coarse detection
        X_scaled1 = self.scaler_stage1.transform(X)
        stage1_pred = self.stage1_model.predict(X_scaled1)
        
        # Stage 2: Boundary refinement for candidates
        predictions = stage1_pred.copy()
        candidate_mask = stage1_pred > LABEL_BACKGROUND
        
        if np.sum(candidate_mask) > 0:
            X_candidates = X[candidate_mask]
            X_scaled2 = self.scaler_stage2.transform(X_candidates)
            stage2_pred = self.stage2_model.predict(X_scaled2)
            predictions[candidate_mask] = stage2_pred
        
        return predictions
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities
        
        Args:
            X: Feature array [N, features]
            
        Returns:
            Probabilistic predictions [N, num_classes]
        """
        if self.stage1_model is None:
            raise ValueError("Model not trained yet")
        
        X_scaled1 = self.scaler_stage1.transform(X)
        
        if self.stage2_model is None:
            return self.stage1_model.predict_proba(X_scaled1)
        
        # Use stage 2 for full probability estimation
        candidate_mask = self.stage1_model.predict(X_scaled1) > LABEL_BACKGROUND
        
        num_classes = len(self.stage1_model.classes_)
        proba = np.zeros((len(X), num_classes))
        
        # Background predictions from stage 1
        proba[~candidate_mask] = self.stage1_model.predict_proba(X_scaled1[~candidate_mask])
        
        # Candidate predictions from stage 2
        if np.sum(candidate_mask) > 0:
            X_candidates = X[candidate_mask]
            X_scaled2 = self.scaler_stage2.transform(X_candidates)
            proba[candidate_mask] = self.stage2_model.predict_proba(X_scaled2)
        
        return proba
    
    def save(self, filepath: str):
        """Save trained models"""
        data = {
            'stage1_model': self.stage1_model,
            'stage2_model': self.stage2_model,
            'scaler_stage1': self.scaler_stage1,
            'scaler_stage2': self.scaler_stage2,
            'config': self.config
        }
        joblib.dump(data, filepath)
        log.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load trained models"""
        data = joblib.load(filepath)
        self.stage1_model = data['stage1_model']
        self.stage2_model = data['stage2_model']
        self.scaler_stage1 = data['scaler_stage1']
        self.scaler_stage2 = data['scaler_stage2']
        self.config = data['config']
        log.info(f"Model loaded from {filepath}")


class SimpleRandomForest:
    """Single Random Forest classifier for baseline comparison"""
    
    def __init__(self, config: dict = None):
        """Initialize single RF model"""
        self.config = config or MODEL_CONFIG
        self.model = None
        self.scaler = StandardScaler()
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict:
        """Train Random Forest"""
        log.info("Training Simple Random Forest")
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_train)
        
        # Compute class weights
        classes = np.unique(y_train)
        class_weights_computed = compute_class_weight(
            'balanced',
            classes=classes,
            y=y_train
        )
        sample_weights = class_weights_computed[y_train]
        
        # Train model
        self.model = RandomForestClassifier(
            n_estimators=150,
            max_depth=25,
            min_samples_split=3,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=42,
            verbose=1
        )
        
        self.model.fit(X_scaled, y_train, sample_weight=sample_weights)
        
        train_accuracy = self.model.score(X_scaled, y_train)
        log.info(f"Training accuracy: {train_accuracy:.4f}")
        
        return {'train_accuracy': train_accuracy}
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
