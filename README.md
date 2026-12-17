<div align="center">

# 🧬 Predicting Externally Visible Characteristics (EVC) Using DNA Data

**Forensic DNA Phenotyping (FDP-EVC): From Silver Labels to Ground Truth with Interpretable Deep Learning & Uncertainty-Aware Conformal Prediction**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-003366?style=for-the-badge)](https://shap.readthedocs.io/)
[![Conformal Prediction](https://img.shields.io/badge/Safety-Conformal%20Prediction-C51230?style=for-the-badge)](#4-uncertainty-aware-forensic-safety-platt-scaling--conformal-prediction)
[![Institution](https://img.shields.io/badge/HUST-SOICT%20Group%205-C51230?style=for-the-badge)](#)

*An end-to-end, leakage-free genomic machine learning framework bridging **Forensic DNA Phenotyping (FDP)**, **Explainable AI (SHAP)**, and **Conformal Reject Options**.*

[Overview](#-1-executive-summary--scientific-motivation) •
[Datasets & Papers](#-2-datasets--literature-references) •
[Pipeline Architecture](#-3-zero-leakage-experimental-pipeline) •
[Key Results](#-4-experimental-results--biological-validation) •
[Quickstart](#-5-repository-structure--quickstart)

</div>

---

## 🎯 1. Executive Summary & Scientific Motivation

**Forensic DNA Phenotyping (FDP)** predicts **Externally Visible Characteristics (EVCs)**—such as eye color, hair/coat color, and skin pigmentation—directly from Single Nucleotide Polymorphisms (**SNPs**) when crime-scene DNA yields no match in national forensic databases (e.g., CODIS).

This project addresses **three critical gaps** in applied genomic machine learning:

1. **Exposing the "Silver Label" Trap (Part A — Human 1000 Genomes):**  
   Standard secondary benchmarks (`full_dataset.csv`, 2,481 samples, 41 HIrisPlex-S SNPs) rely on *model-predicted* labels from HIrisPlex-S rather than true human photographs. Training classifiers on silver labels achieves **99.96% accuracy**—a circular reasoning artifact (*model-mimicking-model*) rather than real-world clinical validation.
2. **Validating on Verified Ground Truth (Part B — Canine GWAS & WGS Cohorts):**  
   To establish rigorous scientific ground truth, we evaluate on two large-scale canine cohorts with **photo-verified / owner-verified phenotypes**:
   - **Canine Eye Color** (*Deane-Coe et al., Dryad*): **2,769 dogs $\times$ 213,245 SNPs**, featuring extreme class imbalance (**3.90% blue eyes**).
   - **Canine Coat Color** (*Darwin's Ark, PNAS 2025*): **1,930 dogs $\times$ 29,089,701 WGS SNPs** for **Black Coat (54.8%)** and **Red/Brown/Tan Coat (48.5%)**.
3. **Interpretable & Forensic-Safe AI (`SHAP` + `Platt Scaling` + `Conformal Prediction`):**  
   - **Biological Sanity Check:** `shap.GradientExplainer` proves our `Tuned Weighted MLP` converges **12/12 top SNPs** onto Chromosome 18 (`ALX4` locus) for blue eyes and identifies `MC1R`, `CBD103`, `ASIP`, `TYRP1` for coat colors.
   - **Forensic Reject Option:** Calibrated **Split Conformal Prediction** and **Mondrian Conformal** abstain on ambiguous genotypes—boosting **Blue-Eye Precision from `64.42%` to `94.31%`** and **Black-Coat Accuracy from `59.59%` to `76.03%`**.

---

## 📚 2. Datasets & Literature References

> [!NOTE]
> Raw PLINK binary genomic files (`.bed`, `.bim`, `.zip`, up to 22.7 GB) are excluded from Git version control via `.gitignore`. Use the official links below to download them and run the preprocessing scripts directly.

### 2.1. Benchmark Datasets

| Cohort | Species | Samples | Genetic Features | Phenotypes & Distribution | Ground Truth | Official Source / Link |
| :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **1000 Genomes + HIrisPlex-S** | Human | 2,481 | 41 `rsID` SNPs | Eye (2 cls), Hair (4 cls), Skin (5 cls) | Silver Labels (HIrisPlex-S) | Included in repo (`full_dataset.csv`) & [Original Repo](https://github.com/mnhhuyen/FDP-EVC) |
| **Canine Eye Color GWAS** | Dog | 2,769 | 213,245 SNPs (PLINK) | Blue Eyes (**108 / 3.90%**) vs. Non-Blue (2,661) | Photo-verified Lab Truth | [Dryad: `doi:10.5061/dryad.h305b15`](https://datadryad.org/dataset/doi%3A10.5061%2Fdryad.h305b15) |
| **Darwin's Ark Coat Color** | Dog | 1,930 | 29,089,701 WGS SNPs | Black Coat (**54.8%**), Red/Brown/Tan (**48.5%**) | Survey Ground Truth | [Dryad: `doi:10.5061/dryad.83bk3jb4r`](https://datadryad.org/dataset/doi:10.5061/dryad.83bk3jb4r) |

### 2.2. Literature Foundation (2021–2025)
- **Dataset Metadata & Papers Folder:** [Google Drive Papers Collection](https://drive.google.com/drive/folders/10wZ5J4f7mYRPoHdX2XOES-lyk1RJiLm0?usp=sharing) | [Dataset Info PDF](https://drive.google.com/file/d/1P720bM7fI7M48No4fxK3V7f9eG6T1j1C/view?usp=drive_link)
- **Related Canine Papers:** [Eye Color Paper (Deane-Coe et al.)](https://drive.google.com/file/d/16XODCAv12XQ_ZWIe1X9gqmeGRYhHbmR5/view?usp=drive_link) | [Coat Color Paper (Lord et al., PNAS 2025)](https://drive.google.com/file/d/1ZFI1H7oWYyaQMXmRcWTHSttbwa0oKFvf/view?usp=drive_link)
- **Core FDP & EVC Literature:**
  - *2025* — Forensic DNA phenotyping: a review on SNP panels, genotyping techniques, and prediction models
  - *2024* — Machine learning applications in forensic DNA profiling: A critical review
  - *2023* — Recent advances in Forensic DNA Phenotyping of appearance, ancestry and age
  - *2022* — Forensic DNA phenotyping: Inferring phenotypic traits from crime scene DNA
  - *2021* — Evaluation of supervised machine-learning methods for predicting appearance traits from DNA
  - *2021* — GenNet framework: interpretable deep learning for predicting phenotypes from genetic data

---

## ⚙️ 3. Zero-Leakage Experimental Pipeline

To prevent feature-selection leakage ($p \gg n$), SNP ranking is performed **strictly inside each training fold** of Stratified 5-Fold Cross-Validation. For uncertainty calibration, Out-of-Fold (OOF) logits are further partitioned into disjoint **Platt Calibration (25%)**, **Conformal Calibration (25%)**, and **Evaluation (50%)** splits across 15 random trials.

```mermaid
flowchart LR
    A["Raw PLINK Genotypes<br/>(.bed / .bim / .fam)"] --> B["Vectorized GWAS Scan<br/>p < 5e-8 Candidate Pool"]
    B --> C["Stratified 5-Fold CV<br/>Top-K SNPs Selected on Train Only"]
    C --> D["Model Arena<br/>LR vs RF vs Tuned Weighted MLP"]
    D --> E["SHAP GradientExplainer<br/>Biological Locus Verification"]
    D --> F["Platt Scaling + Conformal<br/>Reject Option for Ambiguous Cases"]
```

---

## 📊 4. Experimental Results & Biological Validation

### 4.1. Part B1: Canine Eye Color (Extreme Imbalance: 3.90% Blue Eyes)

| Model (5-Fold OOF, 52 SNPs/Fold) | PR-AUC | ROC-AUC | Best F1 (Blue) | Precision (Blue) | Recall (Blue) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.0390 | 0.5000 | 0.0000 | — | — |
| Random Forest (`balanced`) | 0.4713 | 0.8819 | 0.5841 | 0.5593 | 0.6111 |
| Logistic Regression (`balanced`) | **0.5866** | 0.8827 | 0.6298 | 0.5827 | **0.6852** |
| **Tuned MLP (`pos_weight = 24.64`)** ⭐ | 0.5757 | **0.8925** | **0.6321** | **0.6442** | 0.6204 |

<p align="center">
  <img src="outputs/dog_experiments/dog_models_comparison.png" width="48%" alt="Canine Eye Color 5-Fold Comparison"/>
  <img src="outputs/dog_experiments/shap_top12_dog_eye.png" width="48%" alt="SHAP Top 12 SNPs Chr18 ALX4"/>
</p>

- **Biological Verification via SHAP:** **12 out of 12** top-ranked SNPs by `shap.GradientExplainer` localize cleanly on **Chromosome 18** (`42.3 Mb – 49.5 Mb`, peaking at `BICF2G630691391`, GWAS $p = 3.83 \times 10^{-174}$), directly matching the known **ALX4** duplication responsible for blue eyes in dogs.

#### Uncertainty Calibration & Forensic Reject Option (Eye Color)

Because heavy class weighting (`pos_weight = 24.64`) inflates raw probabilities, we apply **Platt Scaling** prior to **Split Conformal** and **Mondrian (Class-Conditional) Conformal Prediction**:

- **Calibration Error Reduction:** `Brier Score` drops by **56.4%** (`0.0562` $\to$ **`0.0245`**).
- **High-Precision Forensic Mode (`Platt + Conformal`, $\alpha = 0.10$):** Retains **91.52%** of samples while boosting **Blue-Eye Precision from `64.42%` to `94.31%`** (Overall Accuracy **`98.74%`**).
- **Zero-Miss Minority Mode (`Mondrian Conformal`, $\alpha = 0.05$):** Guarantees $\ge 95\%$ empirical coverage on **both** classes (`95.52%` Brown, `96.54%` Blue), raising **Blue-Eye Recall to `95.32%`**.

<p align="center">
  <img src="outputs/dog_experiments/conformal_calibrated_comparison.png" width="92%" alt="Platt Scaling and Mondrian Conformal Comparison"/>
</p>

---

### 4.2. Part B2: Canine Coat Color (Darwin's Ark WGS, $N = 1,930$)

Genome-wide GWAS across 145,449 sampled variants (from 29M SNPs) rediscovers classic canine pigmentation loci: **Chr 5 (`MC1R`, $p = 7.29 \times 10^{-22}$)**, **Chr 16 (`CBD103`, $p = 9.61 \times 10^{-14}$)**, **Chr 24 (`ASIP`, $p = 6.08 \times 10^{-13}$)**, and **Chr 11 (`TYRP1`, $p = 3.93 \times 10^{-12}$)**.

| Coat Trait | Model (5-Fold OOF, 100 SNPs/Fold) | PR-AUC | ROC-AUC | F1-Score | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Black Coat** *(54.8%)* | Logistic Regression | 0.6974 | 0.6633 | 0.6449 | 61.71% |
| | **Random Forest** ⭐ | **0.7398** | **0.7001** | **0.6830** | **64.46%** |
| | Tuned MLP | 0.6806 | 0.6411 | 0.6321 | 59.59% |
| **Red/Brown/Tan** *(48.5%)* | Logistic Regression | 0.6222 | 0.6516 | 0.6068 | 60.78% |
| | **Random Forest** ⭐ | **0.6341** | **0.6796** | **0.6368** | **63.06%** |
| | Tuned MLP | 0.6187 | 0.6466 | 0.5926 | 60.47% |

> **Why Random Forest outperforms MLP on Coat Color:** Unlike eye color (driven predominantly by one strong `ALX4` region), canine coat color is governed by **epistatic `IF–ELSE` gene switches** (e.g., recessive `MC1R` masks `CBD103`/`ASIP`). Tree ensembles naturally model thresholded epistasis without overfitting on $N=1,930$ samples.

<p align="center">
  <img src="outputs/dog_coat_experiments/coat_models_comparison.png" width="48%" alt="Canine Coat Color 5-Fold Comparison"/>
  <img src="outputs/dog_coat_experiments/coat_conformal_tradeoff.png" width="48%" alt="Conformal Reject Option on Coat Color"/>
</p>

<p align="center">
  <img src="outputs/dog_coat_experiments/shap_top12_black_coat.png" width="48%" alt="SHAP Black Coat"/>
  <img src="outputs/dog_coat_experiments/shap_top12_red_brown_tan_coat.png" width="48%" alt="SHAP Red Brown Tan Coat"/>
</p>

- **Conformal Reject Option Impact ($\alpha = 0.05$, 95% Empirical Coverage):** Abstaining on polygenic/mixed-breed boundary cases improves **Black Coat Accuracy from `59.59%` to `76.03%` (+16.4%, F1 `0.8322`)** and **Red/Brown/Tan Accuracy from `60.47%` to `73.76%` (+13.3%)**.

---

### 4.3. Part A: Human Silver-Label Baseline (1000 Genomes + HIrisPlex-S)

<p align="center">
  <img src="outputs/experiments/conformal_tradeoff.png" width="90%" alt="Human Silver Label Conformal Tradeoff"/>
</p>

- **5-Fold OOF Tuned MLP:** Eye Accuracy `99.96%`, Hair Macro-F1 `0.9460` (`99.40%` Accuracy at $\alpha=0.05$), Skin Macro-F1 `0.9542` (`98.41%` Accuracy at $\alpha=0.05$).
- **SHAP Verification:** Correctly recovers `rs16891982_C` (`SLC45A2`), `rs12203592_T` (`IRF4`), `rs1805007_T` (`MC1R`), `rs1426654_G` (`SLC24A5`), and `rs1800414_C` (`OCA2`).

---

## 📁 5. Repository Structure & Quickstart

```text
Predicting-Externally-Visible-Characteristics-EVC-Using-DNA-Data/
├── README.md                              # Enterprise project documentation
├── requirements.txt                       # Python dependencies
├── FDP_EVC_HUST_BaoCao_Thay.pptx          # Final HUST presentation deck (13 slides)
│
├── # --- Part A: Human Silver-Label Pipeline ---
├── full_dataset.csv                       # Parsed 41-SNP dataset (2,481 samples)
├── hirisplex_results_FN_v2.csv            # Raw HIrisPlex-S probability outputs
├── run_pipeline.py                        # Baseline LR / SVM / RF 5-Fold pipeline
├── experiment_xai_conformal.py            # Tuned MLP + SHAP + Conformal (Human)
│
├── # --- Part B: Canine Ground-Truth Pipeline ---
├── prepare_dog_gwas.py                    # Vectorized GWAS on 213k SNPs (Eye Color)
├── experiment_dog_eye.py                  # 5-Fold MLP + SHAP + Conformal (Eye Color)
├── experiment_dog_calibrated_conformal.py # Platt Scaling & Mondrian Conformal
├── prepare_dog_coat_gwas.py               # Genome-wide GWAS on 29M SNPs (Coat Color)
├── experiment_dog_coat.py                 # 5-Fold + SHAP + Conformal (Coat Color)
│
└── outputs/
    ├── experiments/                       # Human SHAP & Conformal charts + JSON
    ├── dog_experiments/                   # Canine Eye Color charts + JSON
    └── dog_coat_experiments/              # Canine Coat Color charts + JSON
```

### 🚀 Quickstart Reproduction

```bash
# 1. Clone repository & install dependencies
git clone https://github.com/hungtd036205000405/Predicting-Externally-Visible-Characteristics-EVC-Using-DNA-Data.git
cd Predicting-Externally-Visible-Characteristics-EVC-Using-DNA-Data
pip install -r requirements.txt

# 2. Run Part A (Human 41-SNP XAI + Conformal Pipeline)
python experiment_xai_conformal.py

# 3. Run Part B (After downloading Dryad datasets into data_dog/ and data_dog_coat/)
python prepare_dog_gwas.py
python experiment_dog_eye.py
python experiment_dog_calibrated_conformal.py

python prepare_dog_coat_gwas.py
python experiment_dog_coat.py
```

---

## 🗺️ 6. Roadmap & Future Work

- [x] Zero-leakage 5-Fold GWAS feature selection & Tuned Weighted MLP (`pos_weight`)
- [x] Biological sanity check with `SHAP` across Eye & Coat color traits
- [x] Probability calibration (`Platt Scaling`) + `Split` & `Mondrian` Conformal Reject Option
- [ ] **PCA-Adjusted GWAS:** Incorporate `relatedness_matrix.txt` / top-10 genomic PCs to control population stratification
- [ ] **Cross-Breed Generalization:** Evaluate `GroupKFold` by dog breed to quantify out-of-distribution robustness
- [ ] **GenNet Architecture Benchmark:** Compare sparse SNP-to-Gene neural topology against Random Forest & TabPFN/TabICL
- [ ] **Interactive Streamlit Demo:** Deploy `.vcf`/`.csv` upload with real-time SHAP waterfall & conformal abstention warnings

---

<div align="center">

**Developed by Group 5 — School of Information and Communication Technology (SOICT), Hanoi University of Science and Technology (HUST)**  
*Built for transparent, biologically grounded, and forensically responsible DNA phenotyping.*

</div>
