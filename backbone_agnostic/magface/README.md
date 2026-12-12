# MagFace Backbone – QuAVF

This directory contains the MagFace backbone implementation of the Quality-Aware Verification Framework (QuAVF).

## Directory Structure

- `src/`: Notebooks and utility scripts for the MagFace pipeline.
- `weights/`: Pretrained MagFace checkpoint (not included in GitHub).
- `train/`: Training dataset (not included in GitHub).
- `test/`: Testing dataset (not included in GitHub).
- `unknown/`: Unknown-identity evaluation dataset (not included in GitHub).
- `third_party/MagFace/`: Official MagFace implementation (cloned separately; not included in GitHub).
- `outputs/`: Generated embeddings, features, models, logs and evaluation results.

## Pipeline Execution Order

1. `extract_embeddings.ipynb` – Extract MagFace embeddings.
2. `generate_features.ipynb` – Generate QuAVF features.
3. `train_mlp.ipynb` – Train the downstream MLP.
4. `evaluate.ipynb` – Evaluate the trained model.
5. `make_figures.ipynb` – Generate evaluation visualizations.

## Data and Model Requirements

The dataset, pretrained checkpoint and external MagFace repository must be obtained separately and placed in their corresponding directories before running the notebooks.

Refer to the official MagFace repository for checkpoint and implementation instructions.

## Notes

Generated files are kept outside version control to avoid committing large experimental artifacts.
