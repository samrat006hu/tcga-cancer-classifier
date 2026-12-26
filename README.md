# Multi-Class Cancer Classification from TCGA RNA-Seq Data

## Overview
This project classifies 5 primary cancer types (**BRCA, KIRC, COAD, LUAD, PRAD**) from bulk RNA-Seq gene expression profiles ($n = 801$ samples, $20,531$ genes). It is built as a leakage-free, reproducible machine learning pipeline suitable for high-dimensional ($p \gg n$) transcriptomic data.

## Data Source
* **Dataset:** Gene Expression Cancer RNA-Seq (UCI Machine Learning Repository, Dataset #401), originally derived from The Cancer Genome Atlas (TCGA) Pan-Cancer HiSeq cohort.
* **Classes:** BRCA (300), KIRC (146), LUAD (141), PRAD (136), COAD (78).

## Methodology
1. **Stratified Split First:** Data is split 80/20 (`train_test_split(..., stratify=y, random_state=42)`) *before* any preprocessing to prevent data leakage.
2. **Leakage-Free Pipeline:** `VarianceThreshold(0.0)` (removes 267 constant genes) $\rightarrow$ `StandardScaler()` $\rightarrow$ Classifier, fit strictly inside each training fold.
3. **Model Selection:** 5-fold Stratified Cross-Validation on the training set ($n = 640$) only, evaluated on both Accuracy and Macro-F1 (to account for class imbalance).
4. **Final Evaluation:** Winning model evaluated **once** on the held-out test set ($n = 161$).

## Results

### 5-Fold Stratified CV (Training Set Only)
| Model | CV Accuracy (Mean ± Std) | CV Macro-F1 (Mean ± Std) |
| :--- | :---: | :---: |
| **LinearSVM** | **1.0000 ± 0.0000** | **1.0000 ± 0.0000** |
| RandomForest | 0.9969 ± 0.0038 | 0.9974 ± 0.0032 |
| LogisticRegression | 0.9953 ± 0.0062 | 0.9954 ± 0.0065 |

### Held-Out Test Set (LinearSVM)
* **Test Accuracy:** `99.38%` (160 / 161)
* **Test Macro-F1:** `0.9947`
* **Error Analysis:** The single misclassification was 1 LUAD sample predicted as BRCA—biologically plausible since both are epithelial adenocarcinomas sharing glandular transcriptional programs.

## Key Visualizations

### UMAP Projection (Training Set)
![UMAP](results/figures/04_umap_train.png)

### Held-Out Test Confusion Matrix
![Confusion Matrix](results/figures/05_confusion_matrix.png)

### Top 20 Most Important Features
![Top 20 Genes](results/figures/06_top20_genes.png)

## How to Run (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
py src\01_eda.py
py src\02_visualize.py
py src\03_train_cv.py
py src\04_final_eval.py
```

## Limitations & Next Steps
* **Anonymised Genes:** UCI Dataset #401 anonymises gene names (`gene_0`-`gene_20530`). Stage 2 extends this pipeline to UCSC Xena TCGA Pan-Cancer data with real HGNC gene symbols for biological marker validation.
* **Primary Tissue Separability:** Primary tumor tissues have strongly distinct transcriptomes; harder clinical tasks include intra-cancer subtyping (e.g., BRCA PAM50 subtypes) and external cohort validation.

---

## Stage 2: Biological Validation with Real HGNC Gene Symbols (UCSC Xena TCGA)

To overcome the anonymised features in Stage 1, the same leakage-free pipeline (`SimpleImputer` -> `VarianceThreshold` -> `StandardScaler` -> `LogisticRegression`) was applied to **UCSC Xena TCGA Pan-Cancer (PANCAN)** batch-effects-normalized RNA-Seq data (`Primary Tumor` samples across the same 5 cancer types, held-out test set $n = 619$).

### Stage 2 Held-Out Test Results
* **Test Accuracy:** `99.52%` (616 / 619)
* **Test Macro-F1:** `0.9948`

### Top 5 Real Human Marker Genes Per Cancer Type
| Cancer Type | Top 5 Model-Selected HGNC Genes | Biological Sanity-Check |
| :--- | :--- | :--- |
| **BRCA** | `EN1`, `LMX1B`, `GATA3`, `TRPS1`, `SCGB2A2` | `GATA3`, `TRPS1`, `SCGB2A2` (Mammaglobin-A) are canonical breast markers |
| **COAD** | `MAB21L2`, `CDX1`, `MEP1A`, `SPINK4`, `GUCY2C` | `CDX1` and `GUCY2C` are classic intestinal/colonic markers |
| **KIRC** | `C14orf105`, `SLC22A2`, `POU3F3`, `CDH16`, `ACSM2A` | `CDH16` (Ksp-cadherin) and `SLC22A2` are kidney-specific markers |
| **LUAD** | `SFTA3`, `SFTPB`, `SFTPA1`, `NKX2-1`, `SCGB3A2` | `NKX2-1` (TTF-1) and surfactant genes (`SFTPB`, `SFTPA1`) are classic lung markers |
| **PRAD** | `KLK2`, `KLK3`, `TMEFF2`, `PCA3`, `LMAN1L` | `KLK3` (PSA) and `PCA3` are gold-standard prostate cancer markers |

### Stage 2 Visualizations
![Stage 2 Confusion Matrix](results/stage2/01_stage2_confusion_matrix.png)
![Stage 2 Top 20 Real Genes](results/stage2/02_stage2_top20_real_genes.png)
