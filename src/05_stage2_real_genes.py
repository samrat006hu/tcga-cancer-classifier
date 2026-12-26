from pathlib import Path
import gzip
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

DATA_DIR = Path("data/stage2")
OUT_DIR = Path("results/stage2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXP_FILE = DATA_DIR / "EB++AdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz"
PHENO_FILE = DATA_DIR / "TCGA_phenotype_denseDataOnlyDownload.tsv.gz"

# 1. Load tiny phenotype file and filter to Primary Tumor for our 5 cancers
print("1. Reading phenotype answer key...")
pheno = pd.read_csv(PHENO_FILE, sep="\t")
disease_map = {
    "breast invasive carcinoma": "BRCA",
    "kidney clear cell carcinoma": "KIRC",
    "colon adenocarcinoma": "COAD",
    "lung adenocarcinoma": "LUAD",
    "prostate adenocarcinoma": "PRAD",
}
pheno = pheno[
    (pheno["sample_type"] == "Primary Tumor") &
    (pheno["_primary_disease"].isin(disease_map.keys()))
].copy()
pheno["Class"] = pheno["_primary_disease"].map(disease_map)

# 2. Peek at the header of the big expression file to find matching samples
with gzip.open(EXP_FILE, "rt") as f:
    header_cols = f.readline().strip().split("\t")

gene_col = header_cols[0]
available_samples = set(header_cols[1:])
pheno = pheno[pheno["sample"].isin(available_samples)].drop_duplicates(subset="sample")
keep_samples = pheno["sample"].tolist()

print(f"Found {len(keep_samples)} matching Primary Tumor samples across 5 cancers:")
print(pheno["Class"].value_counts())

# 3. Load ONLY those samples from the big .gz file (fast & light on RAM!)
print("\n2. Loading gene expression for those samples (takes ~30-60 seconds)...")
exp = pd.read_csv(EXP_FILE, sep="\t", usecols=[gene_col] + keep_samples, index_col=0)

# Transpose so rows = patients, columns = real HGNC gene symbols
X = exp.T.loc[keep_samples]
y = pheno.set_index("sample").loc[keep_samples, "Class"]
print(f"Loaded matrix shape: {X.shape} (samples x real genes)")

# 4. Stratified 80/20 split BEFORE any preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# 5. Leakage-free Pipeline
print("\n3. Training LogisticRegression on Study Pile...")
pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("var_filter", VarianceThreshold(threshold=0.0)),
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=42)),
])
pipe.fit(X_train, y_train)

# 6. Final evaluation on held-out test set
y_pred = pipe.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n=== Stage 2 Held-Out Test Accuracy: {acc:.4f} ===\n")

report = classification_report(y_test, y_pred, digits=4)
print(report)
(OUT_DIR / "stage2_classification_report.txt").write_text(report)

# Save Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues", xticks_rotation=45, ax=ax)
ax.set_title("Stage 2 Confusion Matrix (UCSC Xena TCGA, Real Genes)")
plt.tight_layout()
plt.savefig(OUT_DIR / "01_stage2_confusion_matrix.png", dpi=300)
plt.close()

# 7. Extract Top 5 Real Human Marker Genes PER Cancer Type
var_mask = pipe.named_steps["var_filter"].get_support()
gene_names = X_train.columns[var_mask]
clf = pipe.named_steps["clf"]

print("=== Top 5 Real Human Marker Genes Per Cancer Type ===")
rows = []
for idx, cancer in enumerate(clf.classes_):
    top5_idx = np.argsort(clf.coef_[idx])[-5:][::-1]
    top5_genes = gene_names[top5_idx].tolist()
    top5_weights = clf.coef_[idx][top5_idx].round(4).tolist()
    print(f"  {cancer}: {', '.join(top5_genes)}")
    for g, w in zip(top5_genes, top5_weights):
        rows.append({"Cancer": cancer, "Gene": g, "Weight": w})

markers_df = pd.DataFrame(rows)
markers_df.to_csv(OUT_DIR / "top5_markers_per_cancer.csv", index=False)

# Save Top 20 Overall Genes Chart
mean_imp = np.mean(np.abs(clf.coef_), axis=0)
top20_idx = np.argsort(mean_imp)[-20:][::-1]
top20_df = pd.DataFrame({"Gene": gene_names[top20_idx], "Importance": mean_imp[top20_idx]})
top20_df.to_csv(OUT_DIR / "top20_real_genes.csv", index=False)

plt.figure(figsize=(8, 6))
sns.barplot(data=top20_df, y="Gene", x="Importance", hue="Gene", legend=False, palette="viridis")
plt.title("Stage 2: Top 20 Real HGNC Genes (UCSC Xena TCGA)")
plt.tight_layout()
plt.savefig(OUT_DIR / "02_stage2_top20_real_genes.png", dpi=300)
plt.close()

print("\nDone! Saved all Stage 2 results to results/stage2/")
