"""
Example 3: Model Training and Evaluation
Demonstrates training cascade Random Forest and evaluating on test set
"""

import sys
sys.path.insert(0, "src")

import numpy as np
from utils import get_subject_list
from pipeline import SegmentationPipeline

def main():
    """Run model training example"""
    
    print("=" * 60)
    print("Example 3: Model Training and Evaluation")
    print("=" * 60)
    
    # Get subjects
    print("\n1. Loading dataset...")
    all_subjects = get_subject_list("data/")
    
    if not all_subjects:
        print("❌ No subjects found in data/")
        return
    
    # Split into train and test (80/20)
    np.random.seed(42)
    np.random.shuffle(all_subjects)
    num_train = int(0.8 * len(all_subjects))
    
    train_subjects = all_subjects[:num_train]
    test_subjects = all_subjects[num_train:]
    
    print(f"   ✓ Total subjects: {len(all_subjects)}")
    print(f"   ✓ Training subjects: {len(train_subjects)}")
    print(f"   ✓ Test subjects: {len(test_subjects)}")
    
    if len(train_subjects) == 0:
        print("❌ Not enough subjects for training")
        return
    
    # Initialize pipeline
    print("\n2. Initializing cascade Random Forest pipeline...")
    pipeline = SegmentationPipeline(use_cascade=True)
    print("   ✓ Pipeline ready")
    
    # Train
    print("\n3. Training model...")
    print(f"   (processing {min(5, len(train_subjects))} subjects for demonstration)")
    
    train_metrics = pipeline.train(
        train_subjects,
        num_samples=min(5, len(train_subjects))  # Use fewer samples for demo
    )
    
    print("   ✓ Training complete!")
    print(f"\n   Training stage metrics:")
    for key, value in train_metrics.items():
        if isinstance(value, dict):
            print(f"     - {key}:")
            for k, v in value.items():
                print(f"       • {k}: {v}")
        else:
            print(f"     - {key}: {value}")
    
    # Save model
    print("\n4. Saving trained model...")
    model_path = "results/models/example_cascade_model.pkl"
    pipeline.save_model(model_path)
    print(f"   ✓ Model saved to {model_path}")
    
    # Evaluate on test set
    print("\n5. Evaluating on test set...")
    print(f"   (evaluating {min(3, len(test_subjects))} subjects for demonstration)\n")
    
    if len(test_subjects) > 0:
        test_metrics = pipeline.evaluate_on_dataset(test_subjects[:min(3, len(test_subjects))])
        
        print("\n   Evaluation results:")
        for key, value in sorted(test_metrics.items()):
            if isinstance(value, float):
                print(f"     - {key}: {value:.4f}")
            else:
                print(f"     - {key}: {value}")
    else:
        print("   No test subjects available")
    
    # Feature importance
    print("\n6. Extracting feature importance (Stage 1)...")
    importance = pipeline.get_feature_importance()
    
    if importance:
        sorted_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        print("\n   Top 10 important features:")
        for i, (name, score) in enumerate(sorted_features[:10], 1):
            print(f"     {i:2d}. {name:<30} ({score:.4f})")
    else:
        print("   No feature importance available")
    
    print("\n" + "=" * 60)
    print("✓ Example 3 complete!")
    print("=" * 60)
    print("\nNext steps:")
    print("- Check results/models/ for saved model")
    print("- Check results/[subject]/ for segmentation outputs")
    print("- See README.md for more details")

if __name__ == "__main__":
    main()
