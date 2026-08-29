# Per-patient predictions

Patient-level predictions for Evaluation Protocol 1 (within-domain, BCNB). Every confusion matrix,
table value, per-class metric and statistical test reported for Protocol 1 recomputes from these six
files, without re-running inference.

## Files

| File | Task | Model |
|------|------|-------|
| `BCNB_2class_NCA_predictions.csv` | Binary (Other vs TNBC) | Non-context-aware |
| `BCNB_2class_CA_predictions.csv` | Binary | Context-aware |
| `BCNB_3class_NCA_predictions.csv` | Ternary (Luminals vs HER2+ vs TNBC) | Non-context-aware |
| `BCNB_3class_CA_predictions.csv` | Ternary | Context-aware |
| `BCNB_4class_NCA_predictions.csv` | Quaternary (L-A vs L-B vs HER2+ vs TNBC) | Non-context-aware |
| `BCNB_4class_CA_predictions.csv` | Quaternary | Context-aware |

## Schema

```
patient_id,y_true,y_pred,y_prob_0,y_prob_1[,y_prob_2[,y_prob_3]]
```

- `patient_id` — BCNB patient identifier
- `y_true` — ground-truth class index
- `y_pred` — predicted class index (argmax of the probability columns)
- `y_prob_k` — softmax probability for class `k`; one column per class

218 rows per file, one per patient in the original BCNB test partition.

Class index order follows the task: binary `0 = Other, 1 = TNBC`; ternary
`0 = Luminals, 1 = HER2(+), 2 = TNBC`; quaternary
`0 = Luminal A, 1 = Luminal B, 2 = HER2(+), 3 = TNBC`.

## Provenance

Split: original BCNB partition, 630 train / 210 validation / 218 test, published as patient-ID lists
in [`../data/BCNB/splits/`](../data/BCNB/splits/). The `patient_id` column of every file here matches
`test_patient_ids.txt` exactly. The test partition was held out entirely during hyperparameter
selection and model selection.

Checkpoint selection: best validation weighted F1. The corresponding weights are in
[`../weights/`](../weights/), with per-task hyperparameters listed in
[`../weights/README.md`](../weights/README.md).

## Reproducing the reported numbers

```python
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, recall_score

d = pd.read_csv("BCNB_2class_CA_predictions.csv")
print(accuracy_score(d.y_true, d.y_pred))              # 0.8853
print(f1_score(d.y_true, d.y_pred, average="weighted"))# 0.8746
print(confusion_matrix(d.y_true, d.y_pred))            # [[184, 8], [17, 9]]
print(recall_score(d.y_true, d.y_pred, average=None))  # per-class sensitivity
```

Accuracy and weighted F1 for all six configurations:

| Task | Model | Accuracy | Weighted F1 |
|------|-------|----------|-------------|
| Binary | NCA | 0.8394 | 0.8454 |
| Binary | CA | 0.8853 | 0.8746 |
| Ternary | NCA | 0.6009 | 0.6163 |
| Ternary | CA | 0.6927 | 0.6887 |
| Quaternary | NCA | 0.3991 | 0.3993 |
| Quaternary | CA | 0.4862 | 0.4824 |

Paired McNemar tests between CA and NCA on these predictions give p = 0.024 (binary), p = 0.011
(ternary) and p = 0.015 (quaternary); see `../examples/results/mcnemar_protocol1.csv`.

## Protocols 2 and 3

Predictions for the cross-domain protocols are not included here. Those protocols evaluate on the SBC
cohort, which is available only under a restricted data access agreement, so per-patient outputs for
those slides are not redistributable. Summary metrics are in
[`../examples/results/`](../examples/results/).
