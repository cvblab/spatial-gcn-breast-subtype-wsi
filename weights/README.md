# Model Weights

Pre-trained model weights for reproducing the results in the paper.

Every metric in this file is computed directly from the per-patient prediction files in
[`../results/`](../results/) and matches Table 2 of the paper. Nothing here is transcribed from an
intermediate log or provenance file.

## Evaluation Protocol 1 — within-domain, BCNB original test split (n = 218)

Split: original BCNB partition, 630 train / 210 val / 218 test.
Checkpoint selection: best validation F1. Test set held out entirely during selection.

### Context-Aware (CA) models

| File | Task | Hyperparameters | Accuracy | Weighted F1 | Predictions |
|------|------|-----------------|----------|-------------|-------------|
| `bcnb_2class_ca_genconv_attn.pth` | Binary (TNBC vs Other) | lr 1e-5, wd 1e-5 | 0.885 | 0.875 | `results/BCNB_2class_CA_predictions.csv` |
| `bcnb_3class_ca_genconv_attn.pth` | Ternary (Luminals vs HER2+ vs TNBC) | lr 2e-5, wd 0 | 0.693 | 0.689 | `results/BCNB_3class_CA_predictions.csv` |
| `bcnb_4class_ca_genconv_attn.pth` | Quaternary (L-A vs L-B vs HER2+ vs TNBC) | lr 1e-5, wd 0 | 0.486 | 0.482 | `results/BCNB_4class_CA_predictions.csv` |

All CA models share:

- `PatchGCN_MeanMax_LSelec` architecture
- 5 GENConv graph convolutional layers
- Gated attention pooling
- Hidden dimension 128
- k = 19 nearest-neighbour graph construction (normalised Euclidean distance over patch coordinates)
- Input: 512-d VGG16 patch features from the frozen NCA backbone
- Adam optimiser; weighted categorical cross-entropy loss
- Hyperparameters selected by Monte Carlo cross-validation (5-fold x 3 repeats) on the combined
  train+val pool (840 patients), then final training on the 630-patient train split with the
  210-patient val split for early stopping

Note that learning rate and weight decay are task-specific; the per-task values are in the table
above. Weight decay is not incidental: for the binary task, wd = 1e-5 yields 0.885 accuracy against
0.862 without it.

### Non-Context-Aware (NCA) models

| File | Task | Hyperparameters | Accuracy | Weighted F1 | Predictions |
|------|------|-----------------|----------|-------------|-------------|
| `bcnb_2class_nca_vgg16_attn.pth` | Binary (TNBC vs Other) | lr 2e-3, SGD | 0.839 | 0.845 | `results/BCNB_2class_NCA_predictions.csv` |
| `bcnb_3class_nca_vgg16_attn.pth` | Ternary (Luminals vs HER2+ vs TNBC) | lr 2e-3, SGD | 0.601 | 0.616 | `results/BCNB_3class_NCA_predictions.csv` |
| `bcnb_4class_nca_vgg16_attn.pth` | Quaternary (L-A vs L-B vs HER2+ vs TNBC) | lr 2e-3, SGD | 0.399 | 0.399 | `results/BCNB_4class_NCA_predictions.csv` |

All NCA models share:

- VGG16 backbone (ImageNet pre-trained, fine-tuned on the BCNB train split)
- Attention-based MIL aggregation
- 100 epochs, checkpoint at best validation F1
- The backbone is frozen before any GCN training, so CA models operate on fixed representations that
  were never co-optimised with the graph network

## Reproducing the reported numbers

The prediction files in [`../results/`](../results/) contain one row per test patient
(`patient_id, y_true, y_pred, y_prob_*`). Every confusion matrix, table value, per-class
sensitivity and McNemar test reported for Evaluation Protocol 1 can be recomputed from them without
re-running inference:

```python
import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

df = pd.read_csv("results/BCNB_2class_CA_predictions.csv")
print(confusion_matrix(df.y_true, df.y_pred))          # [[184, 8], [17, 9]]
print(accuracy_score(df.y_true, df.y_pred))            # 0.885
print(f1_score(df.y_true, df.y_pred, average="weighted"))  # 0.875
```

To regenerate the predictions from the checkpoints instead:

```python
import torch
from models import PatchGCN

model = PatchGCN(num_features=512, num_classes=2, num_layers=5, pooling='attention')
model.load_state_dict(torch.load('weights/bcnb_2class_ca_genconv_attn.pth'))
model.eval()
```

## Retraining from scratch

All models can be retrained using the scripts in `scripts/training/`. See the main README for
instructions.
