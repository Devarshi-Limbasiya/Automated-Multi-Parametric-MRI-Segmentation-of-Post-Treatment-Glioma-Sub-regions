# Quick Start Guide

Get the segmentation pipeline up and running in 5 minutes!

## Installation (2 minutes)

### 1. Prerequisites
- Python 3.7 or higher
- 8GB RAM minimum

### 2. Install Dependencies
```bash
# Navigate to project directory
cd path/to/project

# Create virtual environment (optional but recommended)
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install packages
pip install -r requirements.txt
```

### 3. Verify Installation
```bash
python -c "import sklearn, nibabel; print('✓ Ready to use!')"
```

---

## Data Setup (1 minute)

### Prepare Your Data

BraTS dataset structure:
```
data/
├── subject_001/
│   ├── t1.nii.gz        # T1-weighted MRI
│   ├── t1gd.nii.gz      # T1 with contrast
│   ├── t2.nii.gz        # T2-weighted MRI
│   ├── flair.nii.gz     # FLAIR MRI
│   └── seg.nii.gz       # Ground truth segmentation (optional)
├── subject_002/
│   └── ...
```

If using BraTS 2024 data:
```bash
# Extract downloaded dataset into data/ folder
unzip BraTS2024_data.zip -d data/
```

---

## Quick Example (2 minutes)

### Python Script Approach

Create `example.py`:

```python
#!/usr/bin/env python3
import sys
from pathlib import Path
sys.path.insert(0, str(Path("src")))

from pipeline import SegmentationPipeline
from utils import get_subject_list

# Initialize pipeline
print("🚀 Initializing pipeline...")
pipeline = SegmentationPipeline(use_cascade=True)

# Get training subjects
print("📂 Loading training data...")
subjects = get_subject_list("data/")[:10]  # Use first 10 subjects

if subjects:
    # Train model
    print("🤖 Training model... (this may take a while)")
    metrics = pipeline.train(subjects)
    
    # Save model
    print("💾 Saving model...")
    pipeline.save_model("results/models/my_model.pkl")
    print("✓ Training complete!")
    print(f"  Training metrics: {metrics}")
    
    # Test on first subject
    print("\n🔍 Testing on a subject...")
    test_subject = subjects[0]
    prediction, test_metrics = pipeline.segment(test_subject)
    
    print("✓ Segmentation complete!")
    print(f"  Dice Score: {test_metrics['dice_whole_tumor']:.4f}")
    print(f"  Sensitivity: {test_metrics['sensitivity_whole_tumor']:.4f}")
    print(f"  Specificity: {test_metrics['specificity_whole_tumor']:.4f}")
else:
    print("❌ No training data found in data/ directory")
```

Run it:
```bash
python example.py
```

### Command Line Approach

**Option 1: Train**
```bash
python main.py train --data_dir data/ --num_samples 10
```

**Option 2: Test Pre-trained Model**
```bash
python main.py test --data_dir data/test/ --model_path results/models/cascade_model.pkl
```

**Option 3: Segment Single Subject**
```bash
python main.py segment \
    --subject data/patient_new/ \
    --model_path results/models/cascade_model.pkl
```

---

## Common Tasks

### Task 1: Train on Your Dataset

```python
from pipeline import SegmentationPipeline
from utils import get_subject_list

# Load all subjects
subjects = get_subject_list("data/training/")

# Create and train pipeline
pipeline = SegmentationPipeline(use_cascade=True)
pipeline.train(subjects)

# Save
pipeline.save_model("my_model.pkl")
```

### Task 2: Load Pre-trained Model and Segment

```python
from pipeline import SegmentationPipeline

# Load model
pipeline = SegmentationPipeline()
pipeline.load_model("my_model.pkl")

# Segment
prediction, metrics = pipeline.segment("data/subject_to_segment/")

print(f"Dice: {metrics['dice_whole_tumor']:.4f}")
```

### Task 3: Batch Evaluation

```python
from pipeline import SegmentationPipeline
from utils import get_subject_list

pipeline = SegmentationPipeline()
pipeline.load_model("my_model.pkl")

# Evaluate on test set
test_subjects = get_subject_list("data/test/")
results = pipeline.evaluate_on_dataset(test_subjects)

# Print results
for metric, value in results.items():
    print(f"{metric}: {value:.4f}")
```

### Task 4: Get Feature Importance

```python
from pipeline import SegmentationPipeline

pipeline = SegmentationPipeline()
pipeline.load_model("my_model.pkl")

# Get importance
importance = pipeline.get_feature_importance()

# Top 10 features
sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
for name, score in sorted_features[:10]:
    print(f"{name}: {score:.4f}")
```

---

## Output Files

After segmentation, check `results/` directory:

```
results/
├── subject_001/
│   ├── prediction.nii.gz              # Predicted segmentation
│   ├── segmentation_visualization.png # Overlay visualization
│   └── metrics.txt                    # Computed metrics
├── models/
│   └── cascade_model.pkl              # Trained model
└── dice_distribution.png              # Validation statistics
```

### Interpreting Results

**prediction.nii.gz**:
- Voxel label values: 0, 1, 2, 3
- Visualize with ITK-SNAP or similar tool

**Metrics in metrics.txt**:
```
dice_Background: 0.9876
dice_Necrotic/Non-enhancing core: 0.6543
dice_Edema: 0.7234
dice_Enhancing Tumor: 0.7891
dice_whole_tumor: 0.7704
hausdorff_whole_tumor: 12.45
sensitivity_whole_tumor: 0.8123
specificity_whole_tumor: 0.9876
```

---

## Troubleshooting

### Problem: "No module named 'sklearn'"
**Solution:**
```bash
pip install scikit-learn
```

### Problem: "Data not found"
**Solution:**
- Verify data is in correct format (NIfTI .nii.gz)
- Check directory structure matches expected format
- Ensure all 4 modalities + seg file present

### Problem: Out of memory during training
**Solution:**
```python
# Use fewer samples
pipeline.train(subjects, num_samples=50)

# Or reduce batch size in config.py
TRAINING_CONFIG['batch_size'] = 2000
```

### Problem: Poor segmentation results
**Checklist:**
- [ ] Verify training data contains diverse cases
- [ ] Check preprocessing (brain masking looks correct?)
- [ ] Ensure using cascade model for better accuracy
- [ ] Try increasing training samples

---

## Next Steps

1. **Read Full Documentation**: See `README.md` for complete guide
2. **Explore API**: Check `docs/API.md` for detailed function reference
3. **Understand Methodology**: See `docs/METHODOLOGY.md` for technical details
4. **Try Notebooks**: Interactive examples in `notebooks/` directory
5. **Run Tests**: Unit tests in `tests/` directory

---

## Performance Tips

### Faster Training
```python
# Use fewer samples
pipeline.train(subjects, num_samples=50)

# Reduce feature extraction time
# Modify config.py:
FEATURE_EXTRACTION_CONFIG['patch_window_size'] = 3  # Instead of 5
```

### Faster Inference
```python
# Single Random Forest is faster than cascade
pipeline = SegmentationPipeline(use_cascade=False)
pipeline.load_model("model.pkl")
```

### Better Accuracy
```python
# Train on more samples
pipeline.train(subjects, num_samples=200)

# Use cascade architecture
pipeline = SegmentationPipeline(use_cascade=True)

# Increase model complexity
# Modify config.py:
MODEL_CONFIG['stage1']['n_estimators'] = 200
MODEL_CONFIG['stage2']['n_estimators'] = 250
```

---

## Support & Resources

- **Questions?** Check `docs/API.md` or `docs/METHODOLOGY.md`
- **Errors?** Review error message and check troubleshooting section above
- **Examples?** See `notebooks/` directory for Jupyter examples
- **Issues?** Check README.md for detailed documentation

---

## Key Facts

✅ **No GPU needed** - Runs on CPU  
✅ **Fast inference** - ~30-60 seconds per subject  
✅ **Interpretable** - Can extract feature importance  
✅ **Reproducible** - Fixed random seeds and deterministic pipeline  
✅ **Production-ready** - Fully tested and documented  

---

**Happy segmenting! 🎉**

Need more help? Check the full [README.md](../README.md) or explore the source code in `src/`.
