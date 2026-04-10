#!/usr/bin/env python3
"""
Main script for running the segmentation pipeline
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from pipeline import SegmentationPipeline
from utils import set_random_seed, get_subject_list, setup_logging
from config import DATA_DIR, RESULTS_DIR, MODELS_DIR


def main():
    parser = argparse.ArgumentParser(
        description="Glioma MRI Segmentation Pipeline"
    )
    
    parser.add_argument(
        "mode",
        choices=["train", "test", "segment"],
        help="Pipeline mode: train, test, or segment"
    )
    
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(DATA_DIR),
        help="Base data directory"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(RESULTS_DIR),
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(MODELS_DIR / "cascade_model.pkl"),
        help="Path to save/load model"
    )
    
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of training samples to use"
    )
    
    parser.add_argument(
        "--subject",
        type=str,
        default=None,
        help="Specific subject for testing/segmentation"
    )
    
    parser.add_argument(
        "--use_cascade",
        action="store_true",
        default=True,
        help="Use cascade random forest (default: True)"
    )
    
    parser.add_argument(
        "--no_cascade",
        action="store_true",
        help="Use single random forest instead of cascade"
    )
    
    args = parser.parse_args()
    
    # Setup
    set_random_seed()
    setup_logging()
    logger = logging.getLogger(__name__)
    
    use_cascade = not args.no_cascade
    
    # Initialize pipeline
    logger.info(f"Initializing pipeline (cascade={use_cascade})")
    pipeline = SegmentationPipeline(use_cascade=use_cascade)
    
    # Train mode
    if args.mode == "train":
        logger.info(f"Training mode - data_dir: {args.data_dir}")
        
        # Get training subjects
        if os.path.exists(args.data_dir):
            subjects = get_subject_list(args.data_dir)
            
            if subjects:
                # Train model
                metrics = pipeline.train(subjects, num_samples=args.num_samples)
                
                # Save model
                logger.info(f"Saving model to {args.model_path}")
                os.makedirs(os.path.dirname(args.model_path), exist_ok=True)
                pipeline.save_model(args.model_path)
                
                # Print metrics
                logger.info("Training complete!")
                for key, value in metrics.items():
                    logger.info(f"  {key}: {value}")
            else:
                logger.error(f"No subjects found in {args.data_dir}")
                sys.exit(1)
        else:
            logger.error(f"Data directory not found: {args.data_dir}")
            sys.exit(1)
    
    # Test mode
    elif args.mode == "test":
        logger.info(f"Testing mode - data_dir: {args.data_dir}")
        
        # Load model
        if os.path.exists(args.model_path):
            logger.info(f"Loading model from {args.model_path}")
            pipeline.load_model(args.model_path)
        else:
            logger.error(f"Model not found: {args.model_path}")
            sys.exit(1)
        
        # Get test subjects
        if os.path.exists(args.data_dir):
            subjects = get_subject_list(args.data_dir)
            
            if subjects:
                # Evaluate
                logger.info(f"Evaluating on {len(subjects)} subjects...")
                metrics = pipeline.evaluate_on_dataset(subjects)
                
                # Print metrics
                logger.info("Evaluation complete!")
                for key, value in sorted(metrics.items()):
                    if isinstance(value, float):
                        logger.info(f"  {key}: {value:.4f}")
                    else:
                        logger.info(f"  {key}: {value}")
            else:
                logger.error(f"No subjects found in {args.data_dir}")
                sys.exit(1)
        else:
            logger.error(f"Data directory not found: {args.data_dir}")
            sys.exit(1)
    
    # Segment mode
    elif args.mode == "segment":
        logger.info(f"Segmentation mode")
        
        # Load model
        if os.path.exists(args.model_path):
            logger.info(f"Loading model from {args.model_path}")
            pipeline.load_model(args.model_path)
        else:
            logger.error(f"Model not found: {args.model_path}")
            sys.exit(1)
        
        # Segment specific subject
        if args.subject:
            subject_dir = args.subject
            if os.path.exists(subject_dir):
                logger.info(f"Segmenting subject: {subject_dir}")
                prediction, metrics = pipeline.segment(subject_dir, save_output=True)
                
                # Print metrics
                logger.info("Segmentation complete!")
                for key, value in sorted(metrics.items()):
                    if isinstance(value, float) and value != float('inf'):
                        logger.info(f"  {key}: {value:.4f}")
                    elif value != float('inf'):
                        logger.info(f"  {key}: {value}")
            else:
                logger.error(f"Subject directory not found: {subject_dir}")
                sys.exit(1)
        else:
            logger.error("Please specify --subject for segmentation mode")
            sys.exit(1)
    
    logger.info("Pipeline execution complete!")


if __name__ == "__main__":
    main()
