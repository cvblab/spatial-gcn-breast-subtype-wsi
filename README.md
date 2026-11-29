# Spatial Context-Aware Breast Cancer Molecular Subtype Prediction

Official code repository for:

> **Spatial Context-Aware Breast Cancer Molecular Subtype Prediction in Whole-Slide Images using Graph Convolutional Networks: Cross-Domain Evaluation**
>
> Claudio Fernandez-Martin, Umay Kiraz, Emiel A.M. Janssen, Valery Naranjo, Julio Silva-Rodriguez\*, Sandra Morales\*
>
> Published open access in *Computer Methods and Programs in Biomedicine* 288 (2027) 109696, [doi:10.1016/j.cmpb.2026.109696](https://doi.org/10.1016/j.cmpb.2026.109696)

## Overview

This repository provides the code for systematically comparing context-aware (graph-based) and non-context-aware (attention-based) aggregation mechanisms for breast cancer molecular subtype prediction from H&E whole-slide images. The framework includes:

- **Three evaluation protocols**: within-domain (BCNB), constrained cross-domain transfer (SBC), and foundation model integration (CONCH)
- **Graph topology analysis**: structural comparison between core-needle biopsy and surgical resection specimens
- **Quantitative interpretability**: attention concentration (Gini), tissue composition enrichment, and spatial coverage (convex hull)
- **Clinical metrics**: per-class sensitivity for TNBC/HER2(+) and Confidence Operating Characteristic (COC) curves

![Overview of the framework](examples/figures/fig1_framework.png)

*Figure 1 of the paper. Both branches share the same feature extractor and classifier and differ only in how patch features are aggregated.*

## Repository Structure

```
spatial-gcn-breast-subtype-wsi/
  models/                  # Model class definitions
    mil_models.py          # PatchGCN (CA) with GENConv + gated attention
    conch_models.py        # CONCH baseline and attention models
  scripts/
    _paths.py              # Shared, repository-relative path configuration
    training/
      retrain_gcn_mccv_generic.py     # CA training with Monte Carlo cross-validation
      retrain_3class_gcn_mccv.py      # Ternary-task variant
      retrain_classifier_predictions.py  # Protocol 2: classifier-only retraining
      conch_classifier_predictions.py    # Protocol 3: CONCH feature aggregation
    inference/
      generate_predictions.py         # Writes the per-patient prediction CSVs
    evaluation/
      clinical_metrics.py             # Per-class metrics, COC curves, McNemar tests
    interpretability/
      extract_ca_attention_bcnb.py    # Extract per-patch attention weights
      compute_attention_concentration.py  # Gini, effective patch count, hull fraction
      analyze_attention_tissue_composition.py  # Tissue composition of attended patches
      batch_gnnexplainer.py           # GNNExplainer over the test set
      analyze_gnnexplainer_tissue.py  # Tissue correlation of explainer output
    topology/
      graph_topology_analysis.py      # BCNB vs SBC graph structure comparison
    visualization/
      cf_generator.py                 # Confusion matrices from the prediction CSVs
      generate_tissue_overlays.py     # Per-patient attention overlays
      plot_interpretability_figure.py # Tissue composition figure
  data/                    # Placeholder (see data/README.md for download instructions)
  weights/                 # Placeholder (see weights/README.md)
  examples/                # Example outputs (figures and CSV results)
  configs/                 # Configuration templates
```

## Installation

```bash
# Clone the repository
git clone https://github.com/cvblab/spatial-gcn-breast-subtype-wsi.git
cd spatial-gcn-breast-subtype-wsi

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

**Note:** PyTorch and PyTorch Geometric installation depends on your CUDA version. See [PyTorch](https://pytorch.org/get-started/) and [PyG](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html) installation guides.

## Usage

### Training (Evaluation Protocol 1: Within-Domain)

Retrain GCN models with Monte Carlo cross-validation:

```bash
python scripts/training/retrain_gcn_mccv_generic.py \
    --task 2class \
    --data_dir data/BCNB \
    --output_dir weights/
```

### Constrained Cross-Domain Transfer (Evaluation Protocol 2)

Fine-tune classifiers on the target domain with frozen feature extractors:

```bash
python scripts/training/retrain_classifier_predictions.py \
    --task 2class \
    --source_weights weights/bcnb_2class_ca_genconv_attn.pth \
    --target_data data/SBC
```

### Foundation Model Evaluation (Evaluation Protocol 3)

Train aggregation mechanisms from scratch using CONCH features:

```bash
python scripts/training/conch_classifier_predictions.py \
    --task 2class \
    --conch_features data/SBC/conch_features \
    --output_dir results/conch/
```

### Per-Patient Predictions and Confusion Matrices

Regenerate the prediction files, then the confusion matrices, from the trained weights:

```bash
python scripts/inference/generate_predictions.py \
    --task 2class \
    --weights weights/ \
    --data_dir data/BCNB

python scripts/visualization/cf_generator.py
```

`cf_generator.py` reads every matrix from `results/*.csv`, so the figures and the reported tables
always derive from the same predictions. The published CSVs in [`results/`](results/) let you skip
inference entirely.

### Clinical Metrics and Statistical Tests

```bash
python scripts/evaluation/clinical_metrics.py \
    --predictions results/predictions/ \
    --output results/clinical/
```

### Graph Topology Analysis

```bash
python scripts/topology/graph_topology_analysis.py \
    --bcnb_graphs data/BCNB/graphs/ \
    --sbc_graphs data/SBC/graphs/ \
    --output results/topology/
```

### Interpretability Analysis

```bash
# Extract attention weights
python scripts/interpretability/extract_ca_attention_bcnb.py \
    --weights weights/bcnb_2class_ca_genconv_attn.pth \
    --data data/BCNB

# Compute concentration and spatial coverage metrics
python scripts/interpretability/compute_attention_concentration.py \
    --attention_dir results/attention/ \
    --output results/interpretability/

# Generate tissue overlay visualizations
python scripts/visualization/generate_tissue_overlays.py \
    --patient_id 817 \
    --task 2class \
    --output results/overlays/
```

## Example Outputs

### Clinical Performance (COC Curves)
![COC Curves](examples/figures/manuscript_coc_curves_1x3.png)

### Graph Topology Analysis
![Topology](examples/figures/manuscript_topology_figure.png)

### Interpretability: Tissue Composition
![Tissue Composition](examples/figures/manuscript_tissue_composition_figure.png)

### Attention Overlays

Attention distribution for a TNBC core-needle biopsy (patient 817, binary task), correctly classified
by both architectures. The non-context-aware model concentrates on a few tumour-rich patches; the
context-aware model spreads attention across a broader area of the biopsy.

<table>
<tr>
<td><img src="examples/figures/overlays/panel_2class_817_nca_attention.png" width="200"></td>
<td><img src="examples/figures/overlays/panel_2class_817_ca_attention.png" width="200"></td>
<td><img src="examples/figures/overlays/panel_2class_817_tissue_seg.png" width="200"></td>
</tr>
<tr>
<td align="center"><sub>NCA attention</sub></td>
<td align="center"><sub>CA attention</sub></td>
<td align="center"><sub>Tissue segmentation</sub></td>
</tr>
</table>

All three patients and all four views per patient are in
[`examples/figures/`](examples/figures/).

## Datasets

- **BCNB**: 1,058 core-needle biopsies. Publicly available ([Xu et al., 2021](https://doi.org/10.3389/fonc.2021.759007)).
- **SBC**: 533 surgical resections from Stavanger University Hospital. Available under restricted data access agreement ([Nielsen et al., 2024](https://doi.org/10.3390/cancers17193234)).

## Citation

If you use this code in your research, please cite:

```bibtex
@article{fernandezmartin2027spatial,
  title={Spatial Context-Aware Breast Cancer Molecular Subtype Prediction in Whole-Slide Images using Graph Convolutional Networks: Cross-Domain Evaluation},
  author={Fern{\'a}ndez-Mart{\'i}n, Claudio and Kiraz, Umay and Janssen, Emiel A.M. and Naranjo, Valery and Silva-Rodriguez, Julio and Morales, Sandra},
  journal={Computer Methods and Programs in Biomedicine},
  volume={288},
  pages={109696},
  year={2027},
  doi={10.1016/j.cmpb.2026.109696}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

This work was funded by the Horizon 2020 European Union research and innovation programme under the Marie Sklodowska Curie grant agreement No 860627 (CLARIFY Project), Ayuda a Primeros Proyectos de Investigacion (PAID-06-23) from UPV, and partially by GVA through project CIPROM/2022/20.
