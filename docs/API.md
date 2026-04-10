# API Documentation

## Module Overview

### `config.py`

Configuration management for the entire pipeline.

**Key Classes/Functions:**
- `PROJECT_ROOT`: Base project directory
- `MODEL_CONFIG`: Cascade Random Forest configuration
- `FEATURE_EXTRACTION_CONFIG`: Feature computation settings
- `PREPROCESSING_CONFIG`: Data preprocessing parameters

**Example:**
```python
from src.config import MODEL_CONFIG, PREPROCESSING_CONFIG

# Modify configuration
MODEL_CONFIG['stage1']['n_estimators'] = 200
PREPROCESSING_CONFIG['clip_outliers'] = False
```

---

### `utils.py`

Utility functions for data I/O, logging, and common operations.

**Key Functions:**

#### `load_nifti_volume(file_path: str) -> Tuple[np.ndarray, Dict]`
Load NIfTI file (.nii.gz format).

```python
data, affine = load_nifti_volume("volume.nii.gz")
```

#### `load_multimodal_mri(subject_dir: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]`
Load all 4 modalities and segmentation mask for a subject.

```python
modalities, seg_mask, affine = load_multimodal_mri("data/subject_001/")
# modalities shape: [4, 182, 218, 182]  (T1, T1Gd, T2, FLAIR)
# seg_mask shape: [182, 218, 182]
```

#### `save_nifti_volume(data: np.ndarray, file_path: str, affine: np.ndarray)`
Save volume as NIfTI file.

```python
save_nifti_volume(prediction, "output.nii.gz", affine)
```

#### `get_subject_list(data_dir: str) -> List[str]`
Get list of all subject directories.

```python
subjects = get_subject_list("data/")
```

---

### `preprocessing.py`

Data preprocessing pipeline.

**Key Classes:**

#### `MRIPreprocessor`

```python
from src.preprocessing import MRIPreprocessor

preprocessor = MRIPreprocessor()

# Preprocess volumes
preprocessed_vol, brain_mask = preprocessor.preprocess(
    modality_volumes=modalities,
    segmentation_mask=seg_mask
)
```

**Methods:**
- `preprocess()`: Apply full preprocessing pipeline
- `_create_brain_mask()`: Generate binary brain mask
- `_normalize_modality()`: Z-score normalization per modality
- `_clip_outliers()`: Clip intensity outliers

#### `prepare_voxel_dataset()`

Convert volumetric data to voxel-wise format for classification.

```python
voxel_coords, intensities, labels = prepare_voxel_dataset(
    preprocessed_vol, seg_mask, brain_mask
)
# voxel_coords shape: [N, 3]  - voxel coordinates
# intensities shape: [N, 4]   - intensity values
# labels shape: [N]           - class labels
```

---

### `feature_extraction.py`

Handcrafted feature computation.

**Key Classes:**

#### `FeatureExtractor`

```python
from src.feature_extraction import FeatureExtractor

extractor = FeatureExtractor()

features, feature_names = extractor.extract_all_features(
    preprocessed_volumes=modalities,
    voxel_coords=voxel_coords,
    brain_mask=brain_mask
)
# features shape: [N, 142]  - 142 features per voxel
# feature_names: list of 142 feature names
```

**Methods:**
- `extract_all_features()`: Extract all 142 features
- `_extract_intensity_features()`: Raw intensity values (4 features)
- `_extract_gradient_features()`: Gradient magnitude (4 features)
- `_extract_texture_features()`: GLCM texture (16 features)
- `_extract_spatial_features()`: Coordinates and distance (4 features)
- `_extract_patch_features()`: Neighborhood patches (110+ features)

**Feature Types:**

| Category | Count | Details |
|----------|-------|---------|
| Intensity | 4 | T1, T1Gd, T2, FLAIR |
| Gradient | 4 | ∇ magnitude per modality |
| Texture | 16 | GLCM: contrast, correlation, energy, homogeneity |
| Spatial | 4 | x, y, z normalized + distance from center |
| Patches | 110+ | 5×5×5 neighborhood × 4 modalities |

---

### `models.py`

Machine learning models for segmentation.

**Key Classes:**

#### `CascadeRandomForest`

Two-stage cascade classifier for tumor segmentation.

```python
from src.models import CascadeRandomForest

model = CascadeRandomForest()

# Train
metrics = model.train(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Probabilities
proba = model.predict_proba(X_test)

# Save/Load
model.save("model.pkl")
model.load("model.pkl")
```

**Architecture:**
- **Stage 1**: Coarse detection (high sensitivity)
  - 100 trees, max_depth=20
  - Rapid tumor localization
  
- **Stage 2**: Boundary refinement (high precision)
  - 150 trees, max_depth=25
  - Fine-grained classification on candidates

#### `SimpleRandomForest`

Single-stage Random Forest for baseline comparison.

```python
from src.models import SimpleRandomForest

model = SimpleRandomForest()
metrics = model.train(X_train, y_train)
predictions = model.predict(X_test)
```

---

### `evaluation.py`

Segmentation metrics and visualization.

**Key Classes:**

#### `SegmentationMetrics`

Static methods for computing segmentation quality metrics.

```python
from src.evaluation import SegmentationMetrics

# Dice Similarity Coefficient
dice = SegmentationMetrics.dice_score(predicted, ground_truth)

# Hausdorff Distance
hausdorff = SegmentationMetrics.hausdorff_distance(predicted, ground_truth)

# Sensitivity
sens = SegmentationMetrics.sensitivity(predicted, ground_truth)

# Specificity
spec = SegmentationMetrics.specificity(predicted, ground_truth)

# All metrics
all_metrics = SegmentationMetrics.compute_all_metrics(predicted, ground_truth)
```

**Formulas:**

Dice Similarity Coefficient:
```
DSC = 2|P ∩ G| / (|P| + |G|)
```

Hausdorff Distance:
```
H(P, G) = max(h(P, G), h(G, P))
where h(A, B) = max_a min_b ||a - b||
```

Sensitivity:
```
Sensitivity = TP / (TP + FN)
```

#### `VisualizationUtils`

Visualization methods.

```python
from src.evaluation import VisualizationUtils

# Plot axial slices with overlay
VisualizationUtils.plot_axial_slices(
    modalities, predicted, ground_truth,
    slice_idx=91, save_path="overlay.png"
)

# Plot Dice distribution
VisualizationUtils.plot_dice_distribution(
    dice_scores, save_path="dice_dist.png"
)

# Plot metrics comparison
VisualizationUtils.plot_metrics_comparison(
    metrics_dict, save_path="metrics.png"
)
```

---

### `pipeline.py`

Main segmentation pipeline orchestrating all components.

**Key Classes:**

#### `SegmentationPipeline`

```python
from src.pipeline import SegmentationPipeline

# Initialize
pipeline = SegmentationPipeline(use_cascade=True)

# Train
training_metrics = pipeline.train(
    subject_dirs=["data/s1", "data/s2", ...],
    num_samples=100
)

# Segment individual subject
prediction, metrics = pipeline.segment(
    subject_dir="data/subject_test/",
    save_output=True
)

# Evaluate on dataset
agg_metrics = pipeline.evaluate_on_dataset(subjects)

# Feature importance
importance = pipeline.get_feature_importance()

# Save/Load models
pipeline.save_model("model.pkl")
pipeline.load_model("model.pkl")
```

**Methods:**

| Method | Purpose |
|--------|---------|
| `train()` | Train model on subjects |
| `segment()` | Segment single subject |
| `evaluate_on_dataset()` | Evaluate on multiple subjects |
| `get_feature_importance()` | Extract feature importance scores |
| `save_model()` | Persist trained model |
| `load_model()` | Load trained model |

---

## Usage Patterns

### Pattern 1: Train from Scratch

```python
from src.pipeline import SegmentationPipeline
from src.utils import get_subject_list

# Get subjects
subjects = get_subject_list("data/training/")

# Create pipeline
pipeline = SegmentationPipeline(use_cascade=True)

# Train
metrics = pipeline.train(subjects, num_samples=100)

# Save
pipeline.save_model("results/models/mymodel.pkl")
```

### Pattern 2: Segment with Pre-trained Model

```python
from src.pipeline import SegmentationPipeline

# Load model
pipeline = SegmentationPipeline()
pipeline.load_model("results/models/mymodel.pkl")

# Segment
prediction, metrics = pipeline.segment("data/patient_new/")

print(f"Dice Score: {metrics['dice_whole_tumor']:.4f}")
```

### Pattern 3: Batch Evaluation

```python
from src.pipeline import SegmentationPipeline
from src.utils import get_subject_list

pipeline = SegmentationPipeline()
pipeline.load_model("model.pkl")

test_subjects = get_subject_list("data/test/")
agg_metrics = pipeline.evaluate_on_dataset(test_subjects)

for metric, value in agg_metrics.items():
    print(f"{metric}: {value}")
```

---

## Advanced Configuration

### Custom Model Parameters

```python
from src.config import MODEL_CONFIG
from src.models import CascadeRandomForest

# Modify config
MODEL_CONFIG['stage1']['n_estimators'] = 200
MODEL_CONFIG['stage2']['max_depth'] = 30

# Create model with custom config
model = CascadeRandomForest(config=MODEL_CONFIG)
```

### Custom Preprocessing

```python
from src.config import PREPROCESSING_CONFIG
from src.preprocessing import MRIPreprocessor

# Modify config
PREPROCESSING_CONFIG['normalization_method'] = 'min-max'
PREPROCESSING_CONFIG['clip_outliers'] = False

# Create preprocessor
preprocessor = MRIPreprocessor(config=PREPROCESSING_CONFIG)
```

### Custom Features

```python
from src.config import FEATURE_EXTRACTION_CONFIG
from src.feature_extraction import FeatureExtractor

# Disable certain features
FEATURE_EXTRACTION_CONFIG['extract_patch_features'] = False
FEATURE_EXTRACTION_CONFIG['patch_window_size'] = 3

# Create extractor
extractor = FeatureExtractor(config=FEATURE_EXTRACTION_CONFIG)
```

---

## Error Handling

```python
from src.pipeline import SegmentationPipeline

try:
    pipeline = SegmentationPipeline()
    prediction, metrics = pipeline.segment("data/subject/")
    
except FileNotFoundError as e:
    print(f"Data not found: {e}")
    
except ValueError as e:
    print(f"Model not trained or invalid input: {e}")
    
except Exception as e:
    print(f"Unexpected error: {e}")
```

---

## Performance Considerations

### Memory Usage
- Training: ~4-8 GB (depends on batch size)
- Inference: ~500 MB - 1 GB per subject

### Computation Time
- Preprocessing: ~5-10 sec per subject
- Feature extraction: ~10-20 sec per subject
- Training Stage 1: ~30 min for 100 subjects
- Training Stage 2: ~20 min for 100 subjects
- Inference: ~30-60 sec per subject

### Optimization Tips
1. Use `num_samples` to limit training data
2. Reduce `patch_window_size` for faster feature extraction
3. Use `n_jobs=-1` in model config for parallel tree building
4. Pre-cache features if processing same data multiple times

---

## Logging

Access detailed logs:

```python
import logging

# Get logger
logger = logging.getLogger('src.pipeline')

# Set level
logger.setLevel(logging.DEBUG)

# Logs are written to results/logs/segmentation.log
```

---

## Next Steps

- See `README.md` for full project documentation
- Check `notebooks/` for interactive examples
- Review `tests/` for unit test examples
