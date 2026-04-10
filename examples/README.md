# Examples Directory

This directory contains runnable examples demonstrating different aspects of the pipeline.

## Running Examples

### Example 1: Data Exploration
```bash
python examples/01_data_exploration.py
```
Demonstrates:
- Loading multimodal MRI data
- Analyzing modality statistics
- Preprocessing pipeline
- Visualization of modalities

### Example 2: Feature Engineering
```bash
python examples/02_feature_engineering.py
```
Demonstrates:
- Extracting 142 handcrafted features
- Analyzing feature distributions
- Feature categories breakdown
- Feature statistics

### Example 3: Model Training
```bash
python examples/03_model_training.py
```
Demonstrates:
- Training cascade Random Forest
- Evaluating on test set
- Model evaluation metrics
- Feature importance analysis

## Prerequisites

- BraTS dataset downloaded and extracted to `data/` directory
- Dependencies installed: `pip install -r requirements.txt`

## Output

All examples save results to the `results/` directory:
- Visualizations (PNG images)
- Trained models (PKL files)
- Metrics and logs (TXT files)

## Customization

Edit the examples to:
- Change number of subjects processed
- Modify model parameters
- Adjust visualization settings
- Use custom data path

## Next Steps

After running examples:
1. Review generated outputs in `results/`
2. Read full documentation in `docs/`
3. Explore source code in `src/`
4. Use `main.py` for production pipeline
