from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

DATA_DIR = Path("data/raw")
Path("results").mkdir(exist_ok=True)

print("Loading data...")
X = pd.read_csv(DATA_DIR / "data.csv", index_col=0)
y = pd.read_csv(DATA_DIR / "labels.csv", index_col=0)["Class"]

# Exact same stratified 80/20 split (random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

def make_pipeline(model):
    return Pipeline([
        ("var_filter", VarianceThreshold(threshold=0.0)),
        ("scaler", StandardScaler()),
        ("clf", model),
    ])

models = {
    "LogisticRegression": LogisticRegression(max_iter=2000, C=1.0, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "LinearSVM": SVC(kernel="linear", C=1.0, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []

print("Running 5-fold practice quizzes on the Study Pile (takes ~30-60 seconds)...")
for name, clf in models.items():
    print(f"  Testing {name}...")
    pipe = make_pipeline(clf)
    scores = cross_validate(
        pipe, X_train, y_train, cv=cv,
        scoring=["accuracy", "f1_macro"], n_jobs=-1
    )
    results.append({
        "Model": name,
        "CV Accuracy Mean": round(scores["test_accuracy"].mean(), 4),
        "CV Accuracy Std": round(scores["test_accuracy"].std(), 4),
        "CV Macro-F1 Mean": round(scores["test_f1_macro"].mean(), 4),
        "CV Macro-F1 Std": round(scores["test_f1_macro"].std(), 4),
    })

cv_df = pd.DataFrame(results).sort_values(by="CV Macro-F1 Mean", ascending=False)
print("\n=== 5-Fold Stratified CV Results (Study Pile Only) ===")
print(cv_df.to_string(index=False))
cv_df.to_csv("results/cv_results.csv", index=False)
print("\nSaved table to results/cv_results.csv")
