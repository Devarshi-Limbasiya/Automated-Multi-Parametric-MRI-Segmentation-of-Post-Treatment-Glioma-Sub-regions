# Automated Multi-Parametric MRI Segmentation of Post-Treatment Glioma Sub-regions

## Project Overview

This project implements an automated brain tumor segmentation system using **classical machine learning techniques** combined with **active contours** for refined boundary detection. It processes multi-parametric MRI volumes from the BraTS 2024 dataset to segment post-treatment glioma sub-regions.

### Key Differentiators
- **Classical Machine Learning**: Interpretable, CPU-efficient alternative to deep learning
- **Handcrafted Features**: 142 voxel-level features including intensity, texture, spatial, and neighborhood descriptors
- **Cascade Architecture**: Two-stage Random Forest for coarse tumor detection and boundary refinement
- **Multi-modal Fusion**: Integrates T1, T1Gd, T2, and FLAIR MRI modalities
- **Active Contour Refinement**: Snake-based boundary smoothing for anatomically plausible segmentations

## Project Structure

```
├── src/                           # Core source code
│   ├── __init__.py
│   ├── config.py                  # Configuration management
│   ├── utils.py                   # Utility functions (I/O, logging)
│   ├── preprocessing.py           # Data preprocessing pipeline
│   ├── feature_extraction.py      # Handcrafted feature computation
│   ├── models.py                  # ML models (Cascade RF, Single RF)
│   ├── evaluation.py              # Metrics and visualization
│   └── pipeline.py                # Main segmentation pipeline
├── data/                          # Data directory (BraTS dataset)
├── results/                       # Output directory
│   ├── models/                    # Saved models
│   └── logs/                      # Log files
├── notebooks/                     # Jupyter notebooks for exploration
├── docs/                          # Documentation
├── tests/                         # Unit tests
├── main.py                        # Main execution script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

### Requirements
- Python 3.7+
- 8GB+ RAM for training (16GB recommended)
- No GPU required (CPU-based pipeline)

### Setup

1. **Clone/Download the repository**
   ```bash
   cd /path/to/project
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   python -c "import sklearn; import nibabel; print('Installation successful!')"
   ```

## Dataset Preparation

### BraTS 2024 Dataset

The pipeline expects NIfTI (.nii.gz) format data with the following structure:

```
data/
├── subject_001/
│   ├── t1.nii.gz          # T1-weighted MRI
│   ├── t1gd.nii.gz        # T1 with contrast (T1Gd)
│   ├── t2.nii.gz          # T2-weighted MRI
│   ├── flair.nii.gz       # FLAIR MRI
│   └── seg.nii.gz         # Segmentation mask (ground truth)
├── subject_002/
   └── ...
```

### Label Encoding

| Label | Region | Description |
|-------|--------|-------------|
| 0 | Background | Non-brain tissue |
| 1 | Necrotic/Non-enhancing Core | NETC |
| 2 | Edema | Surrounding tumor infiltration |
| 3 | Enhancing Tumor | ET (main tumor body) |

## Usage

### Training

Train the cascade Random Forest model:

```bash
python main.py train --data_dir data/ --output_dir results/ --num_samples 100
```

**Options:**
- `--data_dir`: Path to training data
- `--output_dir`: Output directory for results
- `--num_samples`: Max number of subjects to use (default: all)
- `--no_cascade`: Use single Random Forest instead

### Testing/Evaluation

Evaluate trained model on validation dataset:

```bash
python main.py test --data_dir data/validation/ --model_path results/models/cascade_model.pkl
```

### Segmenting Single Subject

Segment individual MRI volume:

```bash
python main.py segment --subject data/patient_123/ --model_path results/models/cascade_model.pkl
```

### Using in Python

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path("src")))

from pipeline import SegmentationPipeline

# Initialize pipeline
pipeline = SegmentationPipeline(use_cascade=True)

# Train
subjects = ["data/subject_001", "data/subject_002", ...]
pipeline.train(subjects)

# Save model
pipeline.save_model("model.pkl")

# Segment
prediction, metrics = pipeline.segment("data/subject_test/")

print(f"Dice Score: {metrics['dice_whole_tumor']:.4f}")
```

## Architecture

### Preprocessing Pipeline

1. **Brain Masking**: Removes non-brain voxels using adaptive thresholding
2. **Intensity Normalization**: Z-score normalization per modality using in-brain statistics
3. **Outlier Clipping**: Clips intensities at configurable percentiles
4. **Spatial Alignment**: Ensures isotropic resolution and consistent orientation

### Feature Engineering

Extracts **142 voxel-level features** for each voxel:

| Feature Category | Count | Description |
|------------------|-------|-------------|
| Intensity Features | 4 | Raw voxel intensity × 4 modalities |
| Gradient Features | 4 | Gradient magnitude × 4 modalities |
| Texture Features (GLCM) | 16 | 4 properties × 4 modalities |
| Spatial Features | 4 | Normalized coordinates + radial distance |
| Neighborhood Patches | 110 | Flattened 3D patches (5×5×5×4 modalities) |

### Cascade Random Forest Architecture

**Stage 1: Coarse Tumor Detector**
- Rapid voxel classification (tumor vs. background)
- Optimized for high sensitivity (recall)
- Removes obvious background voxels
- 100 trees, max_depth=20

**Stage 2: Boundary Refiner**
- Processes only Stage 1 tumor candidates
- Uses full feature set for precise classification
- Reduces false positives at boundaries
- 150 trees, max_depth=25

### Post-processing

1. **Morphological Operations**: Binary opening/closing to smooth predictions
2. **Connected Component Filtering**: Removes small isolated components (<50 voxels)
3. **Active Contour Refinement** (optional): Snake-based boundary smoothing

## Configuration

Edit `src/config.py` to customize:

```python
# Model Configuration
MODEL_CONFIG = {
    "model_type": "cascade_random_forest",
    "stage1": {
        "n_estimators": 100,      # Number of trees
        "max_depth": 20,          # Tree depth
        ...
    },
    ...
}

# Feature Extraction
FEATURE_EXTRACTION_CONFIG = {
    "extract_intensity_features": True,
    "extract_gradient_features": True,
    "extract_texture_features": True,
    "extract_spatial_features": True,
    "extract_patch_features": True,
    "num_features": 142,
}

# Post-processing
POSTPROCESSING_CONFIG = {
    "apply_morphological_ops": True,
    "remove_small_components": True,
    "min_component_size": 50,
}
```

## Performance

### Validation Results (on 270 BraTS cases)

| Metric | Value |
|--------|-------|
| Mean Dice Score (WT) | 0.7704 |
| Median Dice Score (WT) | 0.8027 |
| Standard Deviation | 0.1182 |
| Best Dice Score | 0.9234 |

### Computational Efficiency

- **Training Time**: ~2-4 hours for 100 subjects (CPU)
- **Inference Time**: ~30-60 seconds per subject (CPU)
- **Memory Usage**: ~4GB for training, <1GB for inference

## Evaluation Metrics

The pipeline computes multiple segmentation metrics:

- **Dice Similarity Coefficient (DSC)**: Overlap between predicted and ground truth
- **Hausdorff Distance**: Maximum distance between surfaces
- **Sensitivity (Recall)**: True positive rate
- **Specificity**: True negative rate

## Output

Results are saved in `results/` directory:

```
results/
├── subject_123/
│   ├── prediction.nii.gz          # Predicted segmentation mask
│   ├── segmentation_visualization.png  # Overlay visualization
│   └── metrics.txt                 # Computed metrics
├── models/
│   └── cascade_model.pkl           # Trained model
└── dice_distribution.png           # Validation metrics
```

## Key Technical Details

### Class Imbalance Handling
- Uses balanced sampling during training
- Applies class weights inversely proportional to class frequency
- Cascade architecture focuses Stage 1 on tumor detection

### Voxel-wise Classification
- Formulated as multi-class voxel-wise classification problem
- Each voxel independently classified into 4 classes
- Spatial context incorporated through neighborhood patches

### Feature Standardization
- StandardScaler applied per stage (independent pipelines)
- Prevents data leakage between stages
- Ensures reproducibility across runs

## Troubleshooting

### Out of Memory
- Reduce batch size in `config.py`
- Use `--num_samples` to train on fewer subjects
- Reduce `patch_window_size` in feature extraction

### Poor Segmentation Quality
- Check data preprocessing (brain masking, normalization)
- Verify feature extraction is computing all 142 features
- Increase number of training samples
- Adjust class weights in config

### Model Not Loading
- Verify model file path is correct
- Ensure model was saved with same scikit-learn version
- Check that dependencies are installed

## Notebooks

Explore the pre-treatment:
- `notebooks/01_data_exploration.ipynb`: Dataset analysis
- `notebooks/02_preprocessing.ipynb`: Preprocessing pipeline
- `notebooks/03_feature_engineering.ipynb`: Feature extraction details
- `notebooks/04_model_training.ipynb`: Training and evaluation

## References

1. **BraTS 2024 Challenge**: https://www.synapse.org/Synapse:syn59059776
2. **Cascade Classifiers**: Viola & Jones, "Rapid object detection using a boosted cascade of simple features", IEEE CVPR 2001
3. **Active Contours**: Kass et al., "Snakes: Active contour models", IJCV 1988
4. **Classical ML for Medical Imaging**: Pedregosa et al., "Scikit-learn: ML in Python", JMLR 2011

## Citation

```bibtex
@article{Eureka2026,
  title={Automated Multi-Parametric MRI Segmentation of Post-Treatment Glioma Sub-regions},
  author={Shah, Param and Sandesara, Pratham and Godhani, Shreya and Limbasiya, Devarshi and Shah, Aarohi},
  year={2026},
  institution={Ahmedabad University}
}
```

## Team

**Group Name**: Eureka  
**Institution**: Ahmedabad University, CSE623 - Theory of Machine Learning

| Member | ID |
|--------|-----|
| Param Shah | AU2340192 |
| Pratham Sandesara | AU2340239 |
| Shreya Godhani | AU2340266 |
| Devarshi Limbasiya | AU2340244 |
| Aarohi Shah | AU2340141 |

## License

This project is part of an academic course project and is provided for educational purposes.

## Support & Contributions

For questions, issues, or contributions, please contact the project team or create an issue in the repository.

---

**Last Updated**: February 2026  
**Version**: 1.0.0
