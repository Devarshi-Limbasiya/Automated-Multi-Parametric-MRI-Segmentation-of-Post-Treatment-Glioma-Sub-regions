# Data Directory

This directory should contain the BraTS 2024 dataset in the following structure:

## Expected Directory Structure

```
data/
├── subject_001/
│   ├── t1.nii.gz          # T1-weighted MRI (required)
│   ├── t1gd.nii.gz        # T1 with gadolinium contrast (required)
│   ├── t2.nii.gz          # T2-weighted MRI (required)
│   ├── flair.nii.gz       # FLAIR MRI (required)
│   └── seg.nii.gz         # Segmentation mask (required for training)
├── subject_002/
│   └── (same structure)
├── subject_003/
│   └── (same structure)
└── ...
```

## File Requirements

### MRI Modalities
Each subject must contain 4 MRI modalities in NIfTI format (.nii.gz):

1. **T1.nii.gz** - T1-weighted MRI
   - Shows anatomical structure
   - Emphasizes gray matter/white matter contrast

2. **T1Gd.nii.gz** - T1 with gadolinium contrast enhancement
   - Shows areas of blood-brain barrier breakdown
   - Highlights enhancing tumor regions

3. **T2.nii.gz** - T2-weighted MRI
   - Shows fluid and edema regions
   - Emphasizes CSF and tumor edema

4. **FLAIR.nii.gz** - Fluid Attenuated Inversion Recovery
   - Highlights tumor infiltration
   - Suppresses fluid signal for better tissue visualization

### Segmentation Mask (Training Only)
- **seg.nii.gz** - Ground truth segmentation labels
  - Label 0: Background
  - Label 1: Necrotic/Non-enhancing core
  - Label 2: Edema
  - Label 3: Enhancing tumor

## Volume Specifications

- **Spatial Dimensions**: 182 × 218 × 182 voxels (typical)
- **Resolution**: Near-isotropic (~1mm³)
- **Format**: NIfTI (Neuroimaging Informatics Technology Initiative)
- **Compression**: gzip (.nii.gz)

## Downloading the Dataset

### BraTS 2024 Challenge Dataset

Visit: https://www.synapse.org/Synapse:syn59059776

1. Register for the challenge (if required)
2. Download the Adult Glioma dataset
3. Extract files to this directory

### Expected Dataset Size

- Full dataset: ~100+ subjects
- Training set: 500+ subjects
- Total size: ~100-150 GB

## Organizing Your Data

If data is in a different format:

### From BraTS Organizers

```bash
# Extract downloaded zip
unzip BraTS2024_data.zip -d data/

# Navigate to extracted directory
cd data/BraTS2024/
# Copy to expected structure
```

### From Your Own 3D MRI Data

Ensure files follow naming convention:
```
your_patient_data/
├── t1.nii.gz
├── t1gd.nii.gz
├── t2.nii.gz
├── flair.nii.gz
└── seg.nii.gz        # Optional, needed for training
```

## Data Splits

Recommended split:
- **Training**: 70-80% of subjects (for model training)
- **Validation**: 10-15% of subjects (for hyperparameter tuning)
- **Testing**: 10-15% of subjects (for final evaluation)

Example split:
```
data/
├── training/
│   ├── subject_001/
│   ├── subject_002/
│   └── ... (70-80 subjects)
├── validation/
│   ├── subject_100/
│   └── ... (10-15 subjects)
└── testing/
    ├── subject_115/
    └── ... (10-15 subjects)
```

## Data Verification

Check your data is correctly organized:

```python
import sys
sys.path.insert(0, "src")

from utils import get_subject_list, load_multimodal_mri

# List subjects
subjects = get_subject_list("data/")
print(f"Found {len(subjects)} subjects")

# Try loading first subject
if subjects:
    subject = subjects[0]
    modalities, seg_mask, affine = load_multimodal_mri(subject)
    print(f"Successfully loaded subject: {subject}")
    print(f"Modalities shape: {modalities.shape}")
    print(f"Segmentation mask shape: {seg_mask.shape}")
```

## Troubleshooting

### Problem: "No subjects found in data/"
- Verify data is extracted to this directory
- Check directory structure matches expected format
- Ensure .nii.gz files are named correctly (lowercase)

### Problem: "Missing modality files"
- All 4 modalities must be present (t1, t1gd, t2, flair)
- Check file names are exact: `t1.nii.gz`, not `t1.nii` or `T1.nii.gz`
- Verify files are NIfTI format and not in other formats

### Problem: "Segmentation mask not found"
- seg.nii.gz is required for training
- Optional for inference/prediction
- If testing without ground truth, remove seg.nii.gz

## Privacy & Legal

- BraTS dataset is restricted for research use
- Follow BraTS Challenge terms and conditions
- Do not redistribute dataset
- Cite BraTS challenge in publications

## References

- **BraTS 2024**: https://www.synapse.org/Synapse:syn59059776
- **Challenge Details**: https://www.brats-challenge.org
- **Dataset Paper**: Refer to challenge documentation

---

For more information on data format and specifications, see the BraTS Challenge website.
