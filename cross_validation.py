import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(
    "data/ecoli_4mer_features.csv"
)

feature_columns = [
    c for c in df.columns
    if c not in ["assembly_ID", "phenotype"]
]

X = df[feature_columns]

y = df["phenotype"].map({
    "susceptible": 0,
    "resistant": 1
})


# ============================================================
# MODEL
# ============================================================

model = Pipeline([
    (
        "scaler",
        StandardScaler()
    ),
    (
        "logistic",
        LogisticRegression(
            class_weight="balanced",
            max_iter=5000,
            random_state=42
        )
    )
])


# ============================================================
# 5-FOLD CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "mcc": "matthews_corrcoef",
    "accuracy": "accuracy"
}


print("=" * 60)
print("5-FOLD CROSS-VALIDATION")
print("=" * 60)

results = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring,
    n_jobs=-1
)


# ============================================================
# RESULTS
# ============================================================

print("\nFold ROC-AUC:")
print(results["test_roc_auc"])

print(
    "\nMean ROC-AUC:",
    results["test_roc_auc"].mean()
)

print(
    "Std ROC-AUC:",
    results["test_roc_auc"].std()
)


print("\nFold PR-AUC:")
print(results["test_pr_auc"])

print(
    "\nMean PR-AUC:",
    results["test_pr_auc"].mean()
)

print(
    "Std PR-AUC:",
    results["test_pr_auc"].std()
)


print("\nFold F1:")
print(results["test_f1"])

print(
    "\nMean F1:",
    results["test_f1"].mean()
)

print(
    "Std F1:",
    results["test_f1"].std()
)


print("\nFold MCC:")
print(results["test_mcc"])

print(
    "\nMean MCC:",
    results["test_mcc"].mean()
)

print(
    "Std MCC:",
    results["test_mcc"].std()
)


print("\nFold Accuracy:")
print(results["test_accuracy"])

print(
    "\nMean Accuracy:",
    results["test_accuracy"].mean()
)

print(
    "Std Accuracy:",
    results["test_accuracy"].std()
)