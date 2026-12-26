from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = Path("data/raw")
FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("Loading data.csv (this takes ~10-15 seconds)...")
X = pd.read_csv(DATA_DIR / "data.csv", index_col=0)
y = pd.read_csv(DATA_DIR / "labels.csv", index_col=0)["Class"]

assert (X.index == y.index).all(), "Sample IDs do not match!"
print(f"Features shape: {X.shape}")
print(f"Labels shape:   {y.shape}")

print(f"Total missing values in X: {X.isna().sum().sum()}")
print(f"Total missing values in y: {y.isna().sum()}")
print(f"Expression min: {X.min().min():.4f}, max: {X.max().max():.4f}")

zero_var_count = (X.var(axis=0) == 0).sum()
print(f"Zero-variance genes (always the same): {zero_var_count}")

class_counts = y.value_counts()
print("\nClass distribution:")
print(class_counts)

# Plot 1: Class balance
plt.figure(figsize=(7, 4))
sns.barplot(x=class_counts.index, y=class_counts.values, hue=class_counts.index, legend=False, palette="viridis")
plt.title("TCGA RNA-Seq Class Distribution (n = 801)")
plt.xlabel("Cancer Type")
plt.ylabel("Number of Samples")
plt.tight_layout()
plt.savefig(FIG_DIR / "01_class_distribution.png", dpi=300)
plt.close()

# Plot 2: Average expression of each gene
plt.figure(figsize=(7, 4))
sns.histplot(X.mean(axis=0), bins=50, kde=True)
plt.title("Distribution of Mean Expression Across 20,531 Genes")
plt.xlabel("Mean Expression Value")
plt.ylabel("Number of Genes")
plt.tight_layout()
plt.savefig(FIG_DIR / "02_gene_mean_distribution.png", dpi=300)
plt.close()

print("\nDone! Saved 2 charts to results/figures/")
