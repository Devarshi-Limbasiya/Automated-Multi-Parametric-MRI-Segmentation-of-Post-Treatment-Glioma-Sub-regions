"""
Example 2: Feature Engineering
Demonstrates extraction of 142 handcrafted features
"""

import sys
sys.path.insert(0, "src")

import numpy as np
import matplotlib.pyplot as plt
from utils import load_multimodal_mri, get_subject_list
from preprocessing import MRIPreprocessor, prepare_voxel_dataset
from feature_extraction import FeatureExtractor

def main():
    """Run feature engineering example"""
    
    print("=" * 60)
    print("Example 2: Feature Engineering")
    print("=" * 60)
    
    # Load and preprocess data
    print("\n1. Loading and preprocessing subject...")
    subjects = get_subject_list("data/")
    
    if not subjects:
        print("❌ No subjects found")
        return
    
    subject = subjects[0]
    modalities, seg_mask, affine = load_multimodal_mri(subject)
    
    preprocessor = MRIPreprocessor()
    preprocessed, brain_mask = preprocessor.preprocess(modalities, seg_mask)
    print("   ✓ Data preprocessed")
    
    # Prepare voxel dataset
    print("\n2. Preparing voxel dataset...")
    voxel_coords, intensities, labels = prepare_voxel_dataset(
        preprocessed, seg_mask, brain_mask
    )
    print(f"   ✓ Extracted {len(voxel_coords):,} voxels")
    print(f"   ✓ Label distribution: {dict(zip(*np.unique(labels, return_counts=True)))}")
    
    # Extract features
    print("\n3. Extracting features (142 features per voxel)...")
    extractor = FeatureExtractor()
    features, feature_names = extractor.extract_all_features(
        preprocessed, voxel_coords, brain_mask
    )
    
    print(f"   ✓ Features shape: {features.shape}")
    print(f"   ✓ Total features: {features.shape[1]}")
    
    # Analyze feature statistics
    print("\n4. Feature statistics:")
    print(f"   Feature Name             | Min      | Max      | Mean     | Std")
    print("   " + "-" * 60)
    
    for i in range(min(10, len(feature_names))):
        feat_min = np.min(features[:, i])
        feat_max = np.max(features[:, i])
        feat_mean = np.mean(features[:, i])
        feat_std = np.std(features[:, i])
        print(f"   {feature_names[i]:<20} | {feat_min:8.3f} | {feat_max:8.3f} | {feat_mean:8.3f} | {feat_std:8.3f}")
    
    print(f"   ... and {len(feature_names) - 10} more features")
    
    # Feature importance simulation (would be meaningful after training)
    print("\n5. Feature categories breakdown:")
    
    intensity_count = 4
    gradient_count = 4
    texture_count = 16
    spatial_count = 4
    patch_count = len(feature_names) - (intensity_count + gradient_count + texture_count + spatial_count)
    
    print(f"   - Intensity features:    {intensity_count:3d}")
    print(f"   - Gradient features:     {gradient_count:3d}")
    print(f"   - Texture features:      {texture_count:3d}")
    print(f"   - Spatial features:      {spatial_count:3d}")
    print(f"   - Patch features:        {patch_count:3d}")
    print(f"   {'─' * 35}")
    print(f"   - Total:                 {len(feature_names):3d}")
    
    # Visualize feature distributions
    print("\n6. Visualizing feature distributions...")
    viz_path = "results/example2_feature_distributions.png"
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Feature Engineering: Distribution of First 12 Features", fontsize=14)
    
    for idx in range(6):
        ax = axes[idx // 3, idx % 3]
        ax.hist(features[:, idx], bins=50, edgecolor='black', alpha=0.7)
        ax.set_title(feature_names[idx])
        ax.set_xlabel('Value')
        ax.set_ylabel('Count')
    
    plt.tight_layout()
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    print(f"   ✓ Saved to {viz_path}")
    plt.close()
    
    print("\n" + "=" * 60)
    print("✓ Example 2 complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
