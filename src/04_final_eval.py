from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

DATA_DIR = Path("data/raw")
FIG_DIR = Path("results/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

print("Loading data...")
X = pd.read_csv(DATA_DIR / "data.csv", index_col=0)
y = pd.read_csv(DATA_DIR / "labels.csv", index_col=0)["Class"]

# Exact same stratified 80/20 split (random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

# Train our winning model (LinearSVM) on the full Study Pile
print("Training LinearSVM on Study Pile...")
best_pipe = Pipeline([
    ("var_filter", VarianceThreshold(threshold=0.0)),
    ("scaler", StandardScaler()),
    ("clf", SVC(kernel="linear", C=1.0, random_state=42)),
])
best_pipe.fit(X_train, y_train)

# ONE final evaluation on the held-out Final Exam
y_pred = best_pipe.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
print(f"\n=== Held-Out Final Exam Accuracy: {test_acc:.4f} ===\n")

report = classification_report(y_test, y_pred, digits=4)
print("Per-Class Report Card:")
print(report)
Path("results/test_classification_report.txt").write_text(report)

# Save Confusion Matrix PNG
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, cmap="Blues", xticks_rotation=45, ax=ax
)
ax.set_title("Held-Out Test Confusion Matrix (LinearSVM)")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_confusion_matrix.png", dpi=300)
plt.close()

# Extract Top 20 most important genes
var_mask = best_pipe.named_steps["var_filter"].get_support()
feature_names = X_train.columns[var_mask]
clf = best_pipe.named_steps["clf"]
importances = np.mean(np.abs(clf.coef_), axis=0)

top_idx = np.argsort(importances)[-20:][::-1]
top_genes = pd.DataFrame({
    "Gene": feature_names[top_idx],
    "Importance": importances[top_idx],
})
print("Top 20 Most Important Clue Genes:")
print(top_genes.to_string(index=False))
top_genes.to_csv("results/top20_features.csv", index=False)

plt.figure(figsize=(8, 6))
sns.barplot(data=top_genes, y="Gene", x="Importance", hue="Gene", legend=False, palette="magma")
plt.title("Top 20 Most Important Genes (LinearSVM)")
plt.tight_layout()
plt.savefig(FIG_DIR / "06_top20_genes.png", dpi=300)
plt.close()

print("\nDone! Saved confusion matrix and top 20 genes to results/figures/")
