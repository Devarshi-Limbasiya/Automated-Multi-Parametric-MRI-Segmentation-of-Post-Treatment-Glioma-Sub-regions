# Methodology Documentation

## Overview

This document describes the technical methodology behind the cascaded Random Forest approach for glioma segmentation.

## Problem Formulation

### Segmentation Task
Glioma segmentation is formulated as a **voxel-wise multi-class classification problem**:

For each voxel $v_i$ in the 3D MRI volume:
- Input: Feature vector $\mathbf{x}_i \in \mathbb{R}^{F}$ (142 features)
- Output: Class label $y_i \in \{0, 1, 2, 3\}$

Classes:
- 0: Background
- 1: Necrotic/Non-enhancing core (NETC)
- 2: Edema
- 3: Enhancing tumor (ET)

### Pipeline Architecture

```
Multi-parametric MRI
        ↓
   Preprocessing
   - Brain masking
   - Intensity normalization
   - Outlier clipping
        ↓
  Feature Extraction (142 features)
   - Intensity (4)
   - Gradient (4)
   - Texture/GLCM (16)
   - Spatial (4)
   - Neighborhood patches (110+)
        ↓
 Cascade Random Forest
   - Stage 1: Coarse detection
   - Stage 2: Boundary refinement
        ↓
   Post-processing
   - Morphological operations
   - Connected component filtering
   - Active contour refinement
        ↓
  Segmentation Mask
```

## Preprocessing

### 1. Brain Masking

**Objective**: Remove non-brain voxels to reduce class imbalance

**Method**:
```
Threshold: τ = 0.1 × max(intensity)
Mask = Intensity > τ
```

**Refinement**:
- Binary opening with 3×3×3 kernel
- Binary closing with 3×3×3 kernel
- Removes isolated noise and fills small holes

### 2. Intensity Normalization

**Objective**: Handle inter-patient intensity variation

**Method**: Z-score normalization per modality

For modality $M$:
$$I_{norm} = \frac{I - \mu}{\sigma + \epsilon}$$

Where:
- $\mu$ = mean of voxels with $M > 0$
- $\sigma$ = standard deviation
- $\epsilon$ = small constant (1e-8) to prevent division by zero

**Applied independently** to each of the 4 modalities (T1, T1Gd, T2, FLAIR)

### 3. Outlier Clipping

**Method**: Percentile-based clipping

```
lower = percentile(I, 0.5%)
upper = percentile(I, 99.5%)
I_clipped = clip(I, lower, upper)
```

Prevents extreme values from skewing features.

## Feature Engineering

### Feature Categories and Count

| Category | Count | Formula/Method |
|----------|-------|----------------|
| **Intensity Features** | 4 | Raw voxel values from 4 modalities |
| **Gradient Features** | 4 | ∇I magnitude per modality |
| **Texture Features** | 16 | GLCM properties (4 per modality) |
| **Spatial Features** | 4 | Normalized coordinates + radial distance |
| **Patch Features** | 110+ | Flattened 3D patches |
| **Total** | **142** | |

### 1. Intensity Features (4)

Directly extracted raw intensities:
$$\mathbf{f}_{intensity} = [I_{T1}, I_{T1Gd}, I_{T2}, I_{FLAIR}]$$

### 2. Gradient Features (4)

Compute gradient magnitude for each modality:
$$G_m = \sqrt{(\frac{\partial I_m}{\partial x})^2 + (\frac{\partial I_m}{\partial y})^2 + (\frac{\partial I_m}{\partial z})^2}$$

Features: $\mathbf{f}_{gradient} = [G_{T1}, G_{T1Gd}, G_{T2}, G_{FLAIR}]$

**Rationale**: Captures intensity transitions at tissue boundaries

### 3. Texture Features (16)

Gray Level Co-occurrence Matrix (GLCM) for each modality:

**For each modality**:
1. Extract 3×3×3 neighborhood patch
2. Compute GLCM at 4 angular directions (0°, 45°, 90°, 135°)
3. Compute 4 texture properties from GLCM:
   - Contrast: $\sum_{n=0}^{N} n^2 \cdot p(n)$
   - Correlation: Measures linear dependence
   - Energy: $\sum_{i,j} P[i,j]^2$
   - Homogeneity: $\sum_{i,j} \frac{P[i,j]}{1 + |i-j|}$

**Rationale**: Captures local tissue texture patterns

### 4. Spatial Features (4)

Spatial context helps exploit anatomical priors:

$$\mathbf{f}_{spatial} = [x_{norm}, y_{norm}, z_{norm}, d_{radial}]$$

Where:
- $x_{norm} = x / x_{max}$ (normalized to [0,1])
- $y_{norm} = y / y_{max}$
- $z_{norm} = z / z_{max}$
- $d_{radial} = ||(\mathbf{v} - \mathbf{c})||_2$ (distance from brain center)

Brain center computed as: $\mathbf{c} = \text{mean}(\text{brain voxels})$

**Rationale**: Tumors often occur in specific brain regions

### 5. Patch Features (110+)

Extract and flatten 3D neighborhood:

**Extraction**:
```
For voxel at (x, y, z):
  Patch = Volume[x-2:x+3, y-2:y+3, z-2:z+3, :]  # 5×5×5×4
  Features = flatten(Patch)  # 500 values
  Selected subset: ~110 most informative patches
```

**Rationale**: Captures complex spatial patterns that individual features miss

## Cascade Random Forest Architecture

### Overall Strategy

```
Input: Feature vector x₁, x₂, ..., x₁₄₂

        ↓ [Stage 1: Coarse Detector]
Is tumor? → [No] → Output: Background (class 0)
        ↓ [Yes]
        ↓ [Stage 2: Boundary Refiner]
Which class? → [1, 2, or 3] → Output: Specific tumor class

Benefit: Reduces Stage 2 computation to ~10-20% of all voxels
```

### Stage 1: Coarse Detector

**Objective**: Rapid identification of tumor candidates

**Configuration**:
```
n_estimators: 100
max_depth: 20
min_samples_split: 5
min_samples_leaf: 2
class_weight: 'balanced'
```

**Training**:
1. Balanced sampling: Equal tumor and background voxels
2. Sample weights inversely proportional to class frequency
3. Optimized for high **sensitivity** (minimize false negatives)

**Output**: Binary classification (tumor=1, background=0)

### Stage 2: Boundary Refiner

**Objective**: Precise multi-class classification of tumor candidates

**Configuration**:
```
n_estimators: 150
max_depth: 25
min_samples_split: 3
min_samples_leaf: 1
class_weight: 'balanced'
```

**Training**:
1. Uses only voxels identified as tumor by Stage 1
2. Performs multi-class classification (1, 2, or 3)
3. Balanced class weights applied
4. Uses full feature set (same 142 features)

### Why Cascade Works

1. **Efficiency**: Stage 1 filters out ~80% of background voxels before expensive refinement
2. **Accuracy**: Stage 2 focuses computational budget where needed (tumor boundary)
3. **Precision**: Two models can specialize—Stage 1 for recall, Stage 2 for precision
4. **Interpretability**: Can analyze each stage's decision boundaries separately

### Training Algorithm

```python
ALGORITHM CascadeRandomForestTraining(X_train, y_train)

# Stage 1 Training
background_mask ← y_train == 0
tumor_mask ← y_train != 0

# Balance classes
n_bg ← min(count(background_mask), 50000)
n_tumor ← min(count(tumor_mask), 50000)

bg_indices ← sample(background_mask, n_bg)
tumor_indices ← sample(tumor_mask, n_tumor)
indices ← concat(bg_indices, tumor_indices)

X_stage1 ← X_train[indices]
y_stage1 ← (y_train[indices] > 0)  # Binary

RandomForest_1.fit(X_stage1, y_stage1, sample_weight=compute_class_weight())

# Stage 2 Training
stage1_pred ← RandomForest_1.predict(X_train)
candidate_mask ← stage1_pred > 0

X_candidates ← X_train[candidate_mask]
y_candidates ← y_train[candidate_mask]

RandomForest_2.fit(X_candidates, y_candidates, sample_weight=compute_class_weight())

RETURN (RandomForest_1, RandomForest_2)
```

### Inference Algorithm

```python
ALGORITHM CascadeRandomForestPrediction(X_test)

# Stage 1 Coarse Detection
pred_stage1 ← RandomForest_1.predict(X_test)

# Stage 2 Boundary Refinement
predictions ← pred_stage1
candidate_mask ← pred_stage1 > 0

IF count(candidate_mask) > 0:
  X_candidates ← X_test[candidate_mask]
  pred_stage2 ← RandomForest_2.predict(X_candidates)
  predictions[candidate_mask] ← pred_stage2

END IF

RETURN predictions
```

## Post-processing

### Morphological Operations

**Purpose**: Smooth prediction boundaries and fill small holes

**Operations**:

1. **Binary Closing** (Fill holes):
   ```
   Closed = Dilation(Erosion(Mask))
   Kernel: 3×3×3
   ```

2. **Binary Opening** (Remove noise):
   ```
   Opened = Erosion(Dilation(Mask))
   Kernel: 3×3×3
   ```

### Connected Component Filtering

**Purpose**: Remove small isolated tumor fragments

**Method**:
```
1. Label connected components
2. Keep only components with size ≥ min_threshold (50 voxels)
3. Remove isolated noise
```

### Active Contour Refinement (Optional)

**Method**: Snake-based boundary smoothing

Minimize energy:
$$E = E_{internal} + E_{external}$$

Where:
- $E_{internal}$: Smoothness constraint
- $E_{external}$: Image gradient attraction

**Parameters**:
- alpha = 0.015 (elasticity)
- beta = 10.0 (rigidity)

## Evaluation Metrics

### Dice Similarity Coefficient (DSC)

$$\text{DSC} = \frac{2|P \cap G|}{|P| + |G|}$$

- Range: [0, 1]
- 1.0 = perfect overlap
- 0.7+ = clinically acceptable

### Hausdorff Distance

$$H(P, G) = \max\left(\max_p \min_g d(p, g), \max_g \min_p d(p, g)\right)$$

- Measures maximum surface distance
- Lower is better
- In millimeters (or voxels)

### Sensitivity (True Positive Rate)

$$\text{Sensitivity} = \frac{TP}{TP + FN}$$

- Measures recall/hit rate
- Important for not missing tumors

### Specificity (True Negative Rate)

$$\text{Specificity} = \frac{TN}{TN + FP}$$

- Measures false positive rate
- Important for avoiding false alarms

## Class Distribution Handling

### Problem: Severe Imbalance

Background voxels: ~99%  
Tumor voxels: ~1%

### Solutions Implemented

1. **Class-balanced Sampling**
   - Sample equal numbers of background and tumor voxels
   - Prevents model from learning trivial "predict background" rule

2. **Sample Weights**
   - $w_i = \frac{1}{n_c}$ where $n_c$ = frequency of class
   - Inverse frequency weighting

3. **Cascade Architecture**
   - Stage 1 focuses on tumor detection with balanced training
   - Stage 2 handles multi-class refinement

## Hyperparameter Tuning Rationale

### Random Forest Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| n_estimators | 100-150 | Balance accuracy vs. time |
| max_depth | 20-25 | Prevent overfitting while allowing complex patterns |
| min_samples_split | 3-5 | Require enough samples for splits |
| min_samples_leaf | 1-2 | Allow fine-grained decision boundaries |

### Feature Engineering Choices

1. **142 Features**: Balance between information and computational cost
2. **5×5×5 Patches**: Capture local context (clinical radius ~10-15mm)
3. **GLCM Texture**: Proven effective for medical image analysis

---

## References

1. Breiman, L. (2001). "Random Forests". Machine Learning, 45(1), 5-32.
2. Viola, P., & Jones, M. (2001). "Rapid object detection using a boosted cascade of simple features". CVPR.
3. Kass, M., Witkin, A., & Terzopoulos, D. (1988). "Snakes: Active contour models". IJCV.
4. Haralick, R., Shanmugam, K., & Dinstein, I. (1973). "Textural Features for Image Classification". SMC.
5. BraTS Challenge. https://www.synapse.org/Synapse:syn59059776
