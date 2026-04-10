"""
Example 1: Data Exploration and Preprocessing
Demonstrates loading and visualizing MRI data
"""

import sys
sys.path.insert(0, "src")

import numpy as np
import matplotlib.pyplot as plt
from utils import load_multimodal_mri, get_subject_list
from preprocessing import MRIPreprocessor
from config import DATASET_CONFIG

def main():
    """Run data exploration example"""
    
    print("=" * 60)
    print("Example 1: Data Exploration and Preprocessing")
    print("=" * 60)
    
    # Load a subject
    print("\n1. Loading subject data...")
    subjects = get_subject_list("data/")
    
    if not subjects:
        print("❌ No subjects found. Please download BraTS dataset to data/")
        return
    
    subject = subjects[0]
    print(f"   Loading: {subject}")
    
    # Load multimodal MRI
    modalities, seg_mask, affine = load_multimodal_mri(subject)
    print(f"   ✓ Modalities shape: {modalities.shape}")
    print(f"   ✓ Segmentation mask shape: {seg_mask.shape}")
    
    # Analyze modalities
    print("\n2. Analyzing MRI modalities...")
    modality_names = DATASET_CONFIG['modalities']
    
    for i, name in enumerate(modality_names):
        data = modalities[i]
        print(f"\n   {name.upper()}:")
        print(f"     - Min: {np.min(data):.2f}, Max: {np.max(data):.2f}")
        print(f"     - Mean: {np.mean(data):.2f}, Std: {np.std(data):.2f}")
        print(f"     - Non-zero voxels: {np.sum(data > 0)}")
    
    # Analyze segmentation
    print("\n3. Analyzing segmentation mask...")
    unique_labels, counts = np.unique(seg_mask, return_counts=True)
    
    for label, count in zip(unique_labels, counts):
        label_name = DATASET_CONFIG['label_names'].get(label, f"Label_{label}")
        percentage = 100 * count / seg_mask.size
        print(f"   {label_name}: {count:,} voxels ({percentage:.2f}%)")
    
    # Preprocessing
    print("\n4. Applying preprocessing...")
    preprocessor = MRIPreprocessor()
    preprocessed, brain_mask = preprocessor.preprocess(modalities, seg_mask)
    
    brain_voxels = np.sum(brain_mask)
    print(f"   ✓ Brain mask created: {brain_voxels:,} voxels")
    print(f"   ✓ Modalities normalized")
    
    # Visualize
    print("\n5. Visualizing results...")
    viz_path = "results/example1_visualization.png"
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle("Data Exploration: MRI Modalities and Preprocessing", fontsize=14)
    
    slice_idx = modalities.shape[3] // 2  # Middle slice
    
    # Before preprocessing
    for i in range(4):
        ax = axes[0, i]
        ax.imshow(modalities[i, :, :, slice_idx], cmap='gray')
        ax.set_title(f'{modality_names[i].upper()}\n(Original)')
        ax.axis('off')
    
    # After preprocessing
    for i in range(4):
        ax = axes[1, i]
        ax.imshow(preprocessed[i, :, :, slice_idx], cmap='gray')
        ax.set_title(f'{modality_names[i].upper()}\n(Normalized)')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    print(f"   ✓ Saved visualization to {viz_path}")
    plt.close()
    
    print("\n" + "=" * 60)
    print("✓ Example 1 complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
