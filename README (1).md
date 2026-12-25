# When Does Multi-Pool Fusion Help? Multiple-Instance Classification of Patient Image Sets

Code for the paper of the same title.

## Files
- `amf_net_real_data.py`: PyTorch code for the real-data experiments (Section 6.10)
- `requirements.txt`: Python packages

The code for the synthetic benchmark (Sections 6.1-6.9) is not in this repository.

## Datasets (not included in this repository)
- BreakHis: [add exact source and version]
- HAM10000: [add exact source and version]
- BraTS-MGMT: Kaggle `srikanthmachiraju/rsnamiccaibraintumorradiogenomic512png`
- LIDC-IDRI: Kaggle `washingtongold/lidcidri30` (copy of the TCIA collection)

## How to run (Kaggle GPU notebook)
1. Add the dataset to the notebook with "Add Input".
2. Run the code of `amf_net_real_data.py` in one cell.
3. In a new cell, run the lines for your dataset. Each run skips splits that are already finished.

```python
# LIDC-IDRI (15 splits)
main_run({'DATASET': 'lidc', 'RUN_NAME': 'v1', 'BACKBONE': 'convnext_tiny', 'RUN_ABLATIONS': True})
# BraTS-MGMT (5 splits)
main_run({'DATASET': 'brats_mgmt', 'RUN_NAME': 'v1', 'BACKBONE': 'convnext_tiny', 'RUN_ABLATIONS': True, 'REPEATS': 1})
# HAM10000 (5 splits)
main_run({'DATASET': 'ham10000', 'RUN_NAME': 'v1', 'BACKBONE': 'convnext_tiny', 'RUN_ABLATIONS': True})
main_run({'DATASET': 'ham10000', 'RUN_NAME': 'v1', 'BACKBONE': 'resnet18'})
# BreakHis (15 splits)
main_run({'DATASET': 'breakhis', 'RUN_NAME': 'v1', 'BACKBONE': 'resnet18'})
```

Internet must be on to download the ImageNet weights. Results can differ slightly between runs and library versions.
