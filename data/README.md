# Data

This directory should contain pre-processed graph data for both datasets.

## BCNB Dataset

The Early Breast Cancer Core-Needle Biopsy (BCNB) dataset is publicly available:
- **Paper:** [Xu et al., Frontiers in Oncology 2021](https://doi.org/10.3389/fonc.2021.759007)
- **Download:** Available through the original publication

The patient-level splits used for every reported BCNB result are published here:

```
data/BCNB/splits/
  ├── train_patient_ids.txt   # 630 patients
  ├── val_patient_ids.txt     # 210 patients
  └── test_patient_ids.txt    # 218 patients
```

One BCNB patient identifier per line, 1,058 in total. This is the original 6:2:2 partition
distributed with the dataset. The three sets are disjoint, and `test_patient_ids.txt` matches the
`patient_id` column of every prediction file in [`../results/`](../results/) exactly. The test
partition was held out entirely during hyperparameter and model selection; Monte Carlo
cross-validation for hyperparameter selection was run over the combined train and validation pool
(840 patients).

The graph files themselves are not redistributed. Place the pre-processed `.pt` graphs in
`data/BCNB/graphs/` and the subtype labels in `data/BCNB/ground_truth/`:

```
data/BCNB/
  ├── graphs/          # Pre-computed k-NN spatial graphs (.pt files)
  ├── splits/          # Published above
  └── ground_truth/    # Molecular subtype labels
```

## SBC Dataset

The Stavanger Breast Cancer (SBC) dataset is a private collection from Stavanger University Hospital, Norway. Access is available under restricted data access agreement. See [Nielsen et al., Cancers 2024](https://doi.org/10.3390/cancers17193234) for cohort details.

Place the pre-processed `.pt` graph files in `data/SBC/`.

Expected structure:
```
data/SBC/
  ├── graphs/          # Pre-computed KNN spatial graphs (.pt files)
  ├── folds/           # Cross-validation fold assignments
  └── ground_truth/    # Molecular subtype labels
```

## Graph Construction

Graphs are constructed from H&E whole-slide images using the WSI2Graph pipeline:
1. Tissue segmentation and extraction of non-overlapping 512 x 512 patches at 10x magnification for BCNB and 20x for SBC, in each case half the magnification at which the slides were scanned
2. Feature extraction using VGG16 (512-d) or CONCH foundation model (512-d)
3. KNN graph construction (k=19) based on normalized Euclidean distance of patch coordinates

Each `.pt` file contains a PyTorch Geometric `Data` object with:
- `x`: Node features (N x 512)
- `edge_index`: Graph connectivity (2 x E)
- Spatial coordinates for convex hull and topology analysis
