from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import umap

DATA_DIR = Path("data/raw")
FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("Loading data...")
X = pd.read_csv(DATA_DIR / "data.csv", index_col=0)
y = pd.read_csv(DATA_DIR / "labels.csv", index_col=0)["Class"]

# 1. Stratified 80/20 split BEFORE any preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
print(f"Study Pile (Train): {X_train.shape}")
print(f"Final Exam (Test):  {X_test.shape}")

# 2. Clean & scale ONLY the Study Pile
prep = Pipeline([
    ("var_filter", VarianceThreshold(threshold=0.0)),
    ("scaler", StandardScaler()),
])
X_train_scaled = prep.fit_transform(X_train)

# 3. Map 1: PCA
print("Drawing PCA map...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_train_scaled)
var_exp = pca.explained_variance_ratio_ * 100

plt.figure(figsize=(7, 5))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y_train, palette="Set1", s=45, alpha=0.85)
plt.title("PCA of TCGA RNA-Seq Training Set")
plt.xlabel(f"PC1 ({var_exp[0]:.1f}% variance)")
plt.ylabel(f"PC2 ({var_exp[1]:.1f}% variance)")
plt.legend(title="Cancer Type", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(FIG_DIR / "03_pca_train.png", dpi=300)
plt.close()

# 4. Map 2: UMAP (on top 50 PCs to reduce noise)
print("Drawing UMAP map (takes ~10-20 seconds)...")
X_pca50 = PCA(n_components=50, random_state=42).fit_transform(X_train_scaled)
reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
X_umap = reducer.fit_transform(X_pca50)

plt.figure(figsize=(7, 5))
sns.scatterplot(x=X_umap[:, 0], y=X_umap[:, 1], hue=y_train, palette="Set1", s=45, alpha=0.85)
plt.title("UMAP (from Top 50 PCs) of TCGA RNA-Seq Training Set")
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.legend(title="Cancer Type", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(FIG_DIR / "04_umap_train.png", dpi=300)
plt.close()

print("Done! Saved 03_pca_train.png and 04_umap_train.png to results/figures/")
