# MMSN: Multimodal Sheaf-based Network for Glioblastoma subtype prediction

We developed a novel framework called MMSN which introduces the structure-aware fusion of MRI and histopathology image data encoded as graphs, for glioblastoma molecular subtype prediction.

![Model Architecture](model_architecture.png)

## Introduction
This work has been accepted in AMAI workshop for MICCAI 2025, Daejon, South Korea.

> **Multimodal Sheaf-based Network for Glioblastoma subtype prediction**
> 
> Shekhnaz Idrissova and Islem Rekik
> 
> BASIRA Lab, Imperial-X and Department of Computing, Imperial College London, London, UK
> 
> **Abstract:** Glioblastoma is a highly invasive brain tumor with rapid
progression rates. Recent studies have shown that glioblastoma molec-
ular subtype classification serves as a significant biomarker for effective
targeted therapy selection. However, this classification currently requires
invasive tissue extraction for comprehensive histopathological analysis.
Existing multimodal approaches combining MRI and histopathology im-
ages are limited and lack robust mechanisms for preserving shared struc-
tural information across modalities. In particular, graph-based models
often fail to retain discriminative features within heterogeneous graphs,
and structural reconstruction mechanisms for handling missing or in-
complete modality data are largely underexplored. To address these lim-
itations, we propose a novel sheaf-based framework for structure-aware
and consistent fusion of MRI and histopathology data. Our model out-
performs baseline methods and demonstrates robustness in incomplete
or missing data scenarios, contributing to the development of virtual
biopsy tools for rapid diagnostics.

# Dataset description
The IvyGAP study dataset was used for this research. 30 patients who met the eligibility criteria, including the availability of MRI data, histopathology data, and clinical information were included in the study.

To access the IvyGAP dataset, please refer to the following website: https://glioblastoma.alleninstitute.org/ 

## Project Structure

```bash
├── examples/                 # Example scripts and sample data
│   ├── basic_usage.py        # Example of how to use the package
│   ├── labels.csv            # Sample labels for demo
│   └── data/                 # Example dataset
│       ├── mri_graphs/       # Sample MRI graph data
│       └── histology_graphs/ # Sample histology graph data
└── src/                      # Source code
    └── mmsn/                 # Main package
        ├── data/             # Dataset loading and preprocessing
        │   └── dataset.py    # Dataset class and utilities
        ├── models/           # Model definitions
        │   └── mmsn.py       # MMSN model architecture
        └── training/         # Training and evaluation code
            ├── trainer.py    # Training loop
            └── evaluation.py # Evaluation metrics and scripts
```
## Installation
Ensure you have Python 3.x installed. To install the required dependencies, use
```bash
pip install -e .
```
## Run the pipeline
```bash
python examples/basic_usage.py
```
## Citation
If you use this work, please cite:
```bibtex
@inproceedings{idrissova2025mmsn,
  title={MMSN: Multimodal Sheaf-based Network for Glioblastoma subtype prediction},
  author={Idrissova, Shekhnaz and Rekik, Islem},
  booktitle={},
  year={2025},
  organization={Springer}
}
```

