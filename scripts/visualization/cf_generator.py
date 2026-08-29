"""
Confusion-matrix figure generator.

Every matrix is computed from the per-patient prediction CSVs in results/ at run
time, so the figures and the reported tables always derive from the same source.

Outputs six PNGs to examples/figures/cfs/, one per task and architecture.
"""

import pathlib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# ---------------------------------------------------------------------------
# Paths — derived from the repository root so the script is portable
# ---------------------------------------------------------------------------
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
from _paths import RESULTS_DIR, REPO_ROOT  # noqa: E402

PRED = pathlib.Path(RESULTS_DIR)
OUT  = pathlib.Path(REPO_ROOT) / "examples" / "figures" / "cfs"

CONFIGS = [
    # (label, n_classes, csv_filename, output_png)
    (
        "NCA", 2,
        "BCNB_2class_NCA_predictions.csv",
        "binary_NCA_10x_BCNB_test_cfsn_best_f1.png",
    ),
    (
        "NCA", 3,
        "BCNB_3class_NCA_predictions.csv",
        "ternary_NCA_10x_BCNB_test_cfsn_best_f1.png",
    ),
    (
        "NCA", 4,
        "BCNB_4class_NCA_predictions.csv",
        "quaternary_NCA_10x_BCNB_test_cfsn_best_f1.png",
    ),
    (
        "CA", 2,
        "BCNB_2class_CA_predictions.csv",
        "binary_CA_10x_BCNB_test_cfsn_best_f1.png",
    ),
    (
        "CA", 3,
        "BCNB_3class_CA_predictions.csv",
        "ternary_CA_10x_BCNB_test_cfsn_best_f1.png",
    ),
    (
        "CA", 4,
        "BCNB_4class_CA_predictions.csv",
        "quaternary_CA_10x_BCNB_test_cfsn_best_f1.png",
    ),
]

LABELS = {
    2: ["Other", "TNBC"],
    3: ["Luminals", "HER2+", "TNBC"],
    4: ["L-A", "L-B", "HER2+", "TNBC"],  # short form for 4×4 tick labels
}

FIGSIZE = {2: (3, 3), 3: (3.5, 3.5), 4: (4, 4)}


def draw_matrix(cm_data: np.ndarray, labels: list, ax: plt.Axes) -> None:
    """Render one confusion matrix onto ax, matching the committed visual style."""
    ax.imshow(cm_data, interpolation="nearest", cmap="Blues", aspect="equal")

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels, fontsize=14, fontweight="bold")
    ax.set_yticklabels(labels, fontsize=14, fontweight="bold")

    thresh = cm_data.max() / 2.0
    for i in range(cm_data.shape[0]):
        for j in range(cm_data.shape[1]):
            color = "white" if cm_data[i, j] > thresh else "black"
            ax.text(
                j, i, str(int(cm_data[i, j])),
                ha="center", va="center",
                color=color, fontsize=18, fontweight="bold",
            )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    for model, n_classes, csv_name, png_name in CONFIGS:
        csv_path = PRED / csv_name
        df = pd.read_csv(csv_path)
        cm = confusion_matrix(df["y_true"], df["y_pred"])

        labels = LABELS[n_classes]
        fig, ax = plt.subplots(1, 1, figsize=FIGSIZE[n_classes])
        draw_matrix(cm, labels, ax)

        plt.tight_layout()
        plt.subplots_adjust(left=0.15, right=0.95, top=0.95, bottom=0.15)

        out_path = OUT / png_name
        plt.savefig(
            out_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none",
            pad_inches=0.1,
        )
        plt.close()
        print(f"Written: {out_path}")
        print(f"  n={len(df)}  matrix:\n{cm}\n")


if __name__ == "__main__":
    main()
