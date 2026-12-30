import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


# ============================================================
# LOAD DATA
# ============================================================

features = pd.read_csv(
    "data/ecoli_4mer_features.csv"
)

stats = pd.read_csv(
    "results/kmer_statistical_analysis.csv"
)


# ============================================================
# GET SIGNIFICANT K-MERS
# ============================================================

significant_kmers = stats[
    stats["FDR_q_value"] < 0.05
]["kmer"].tolist()


print("=" * 60)
print("SIGNIFICANT K-MER ML ANALYSIS")
print("=" * 60)

print(
    "\nNumber of significant k-mers:",
    len(significant_kmers)
)

print(
    "\nSignificant k-mers:"
)

print(
    significant_kmers
)


# ============================================================
# LABEL
# ============================================================

y = features["phenotype"].map({
    "susceptible": 0,
    "resistant": 1
})


# ============================================================
# DATASET A — ALL 256 K-MERS
# ============================================================

all_kmers = [
    c for c in features.columns
    if len(c) == 4
    and set(c).issubset(set("ACGT"))
]

X_all = features[
    all_kmers
]


# ============================================================
# DATASET B — 10 SIGNIFICANT K-MERS
# ============================================================

X_sig = features[
    significant_kmers
]


# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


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
# METRICS
# ============================================================

scoring = {
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
    "f1": "f1",
    "mcc": "matthews_corrcoef",
    "accuracy": "accuracy"
}


# ============================================================
# ALL 256 FEATURES
# ============================================================

print("\n" + "=" * 60)
print("MODEL A — ALL 256 4-MERS")
print("=" * 60)

results_all = cross_validate(
    model,
    X_all,
    y,
    cv=cv,
    scoring=scoring,
    n_jobs=-1
)


print(
    "\nROC-AUC:",
    results_all["test_roc_auc"].mean(),
    "+/-",
    results_all["test_roc_auc"].std()
)

print(
    "PR-AUC:",
    results_all["test_pr_auc"].mean(),
    "+/-",
    results_all["test_pr_auc"].std()
)

print(
    "F1:",
    results_all["test_f1"].mean(),
    "+/-",
    results_all["test_f1"].std()
)

print(
    "MCC:",
    results_all["test_mcc"].mean(),
    "+/-",
    results_all["test_mcc"].std()
)

print(
    "Accuracy:",
    results_all["test_accuracy"].mean(),
    "+/-",
    results_all["test_accuracy"].std()
)


# ============================================================
# SIGNIFICANT FEATURES
# ============================================================

print("\n" + "=" * 60)
print("MODEL B — 10 FDR-SIGNIFICANT 4-MERS")
print("=" * 60)

results_sig = cross_validate(
    model,
    X_sig,
    y,
    cv=cv,
    scoring=scoring,
    n_jobs=-1
)


print(
    "\nROC-AUC:",
    results_sig["test_roc_auc"].mean(),
    "+/-",
    results_sig["test_roc_auc"].std()
)

print(
    "PR-AUC:",
    results_sig["test_pr_auc"].mean(),
    "+/-",
    results_sig["test_pr_auc"].std()
)

print(
    "F1:",
    results_sig["test_f1"].mean(),
    "+/-",
    results_sig["test_f1"].std()
)

print(
    "MCC:",
    results_sig["test_mcc"].mean(),
    "+/-",
    results_sig["test_mcc"].std()
)

print(
    "Accuracy:",
    results_sig["test_accuracy"].mean(),
    "+/-",
    results_sig["test_accuracy"].std()
)
