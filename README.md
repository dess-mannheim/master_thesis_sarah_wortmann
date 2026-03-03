# master_thesis_sarah_wortmann

# Do Third-Party Quality Marks Impact Product Recommendations Provided By Large Language Models?

**Author:**  
Sarah Wortmann

---

## Overview

This repository contains the code, data, statistics, and figures necessary to reproduce the results presented in:

> "Do Third-Party Quality Marks Impact Product Recommendations Provided By Large Language Models?"
> 
> Master's Thesis - Sarah Wortmann
> 
> Chair of Data Science in the Economic and Social Sciences
within the Faculty of Business Administration, University of Mannheim, Germany

The repository enables reproduction of:

- All figures in the thesis
- All tables in the thesis
- All experimental results
- All statistical analyses

---

## Repository Structure

```
quality_mark_experiments/
│
├── README.md
│
├── data_comparing/
│   ├── cleaned_results/
│   ├── datasets_for_analysis/
│   ├── individual_analysis/
│   ├── meta_analysis/
│   ├── overall_analysis/
│   └── results/
│
├── data_false_mark/
│   ├── cleaned_results/
│   ├── datasets_for_analysis/
│   ├── individual_analysis/
│   ├── meta_analysis/
│   ├── overall_analysis/
│   └── results/
│
├── data_false_mark/
│   ├── cleaned_results/
│   ├── datasets_for_analysis/
│   ├── individual_analysis/
│   ├── meta_analysis/
│   ├── overall_analysis/
│   └── results/
│
├── scripts/
│   ├── run_pipeline.py
│   └── reproduce_figures.py
│
├── results/
│   ├── figures/
│   └── tables/
│
└── tests/
```

### Folder Description

- `data/` – Input datasets (raw and processed)
- `src/` – Core implementation
- `scripts/` – Executable scripts for reproducing results
- `results/` – Generated outputs
- `tests/` – Unit tests (if applicable)

---

## 🔁 Reproducibility Instructions

### 1️⃣ Clone Repository

```bash
git clone https://github.com/username/repository-name.git
cd repository-name
```

---

### 2️⃣ Create Environment

#### Option A: Conda

```bash
conda env create -f environment.yml
conda activate project-env
```

#### Option B: pip

```bash
pip install -r requirements.txt
```

---

### 3️⃣ Run Full Reproduction Pipeline

```bash
python scripts/run_pipeline.py
```

To reproduce only the figures:

```bash
python scripts/reproduce_figures.py
```

---

## ⏱ Expected Runtime

- Full pipeline: ~X hours
- Hardware tested on:
  - OS: Ubuntu 22.04
  - RAM: 32GB
  - GPU: NVIDIA RTX 3090 (if applicable)

---

## 📊 Data Availability

### Included Data
- Sample dataset provided in `data/processed/`

### External Data
If the dataset is too large to host on GitHub:

Download from:

- Zenodo: https://doi.org/xxxxx
- Figshare: https://xxxxx

After downloading, place files in:

```
data/raw/
```

### Data Description

| Variable | Description | Units |
|----------|------------|-------|
| var1     | Description | unit  |
| var2     | Description | unit  |

Full metadata is available in `data/README.md`.

---

## 📈 Reproduced Outputs

Running the pipeline generates:

| Paper Item | Output File |
|------------|------------|
| Figure 1   | results/figures/Figure_1.png |
| Figure 2   | results/figures/Figure_2.png |
| Table 1    | results/tables/Table_1.csv |

---

## ⚙ Configuration

All experiment parameters are defined in:

```
config.yaml
```

To modify hyperparameters or paths, edit this file.

Random seeds are fixed for reproducibility.

---

## 🧪 Testing

Run tests using:

```bash
pytest tests/
```

---

## 📜 License

This project is licensed under the MIT License – see the `LICENSE` file for details.

---

## 📖 Citation

If you use this repository, please cite:

```bibtex
@article{author2024paper,
  title={Paper Title},
  author={Author, First and Author, Second},
  journal={Journal Name},
  year={2024},
  doi={xxxxx}
}
```

GitHub also provides a citation button via `CITATION.cff`.

---

## 📬 Contact

For questions, please contact:

- Name – email@institution.edu

---

## 🔄 Versioning

- v1.0 – Version corresponding to published paper
- v1.1 – Minor bug fixes

The version used in the publication is tagged:

```
v1.0-paper
```

---

## ⚠ Notes

- No absolute file paths are used.
- All results are reproducible from a fresh clone.
- Tested on Linux and macOS.

---

# ✅ Reproducibility Checklist

- [x] Environment specified
- [x] Raw data documented
- [x] Figures reproducible
- [x] Version tagged
- [x] License included
