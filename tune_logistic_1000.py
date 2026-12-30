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
    "data/ecoli_4mer_features_1000.csv"
)

kmer_columns = [
    c for c in df.columns
    if len(c) == 4
    and set(c).issubset(set("ACGT"))
]

X = df[kmer_columns]

y = df["phenotype"].map({
    "susceptible": 0,
    "resistant": 1
})


print("=" * 60)
print("LOGISTIC REGRESSION HYPERPARAMETER TUNING")
print("=" * 60)

print("\nDataset:", X.shape)


# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# TEST DIFFERENT C VALUES
# ============================================================

C_values = [
    0.001,
    0.01,
    0.1,
    0.3,
    1,
    3,
    10,
    30,
    100
]


results = []


for C in C_values:

    print("\n" + "=" * 60)
    print(f"C = {C}")
    print("=" * 60)

    model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "logistic",
            LogisticRegression(
                C=C,
                class_weight="balanced",
                max_iter=5000,
                random_state=42
            )
        )
    ])

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring={
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision",
            "f1": "f1",
            "mcc": "matthews_corrcoef",
            "accuracy": "accuracy"
        },
        n_jobs=-1
    )

    result = {
        "C": C,

        "ROC-AUC mean":
            scores["test_roc_auc"].mean(),

        "ROC-AUC SD":
            scores["test_roc_auc"].std(),

        "PR-AUC mean":
            scores["test_pr_auc"].mean(),

        "PR-AUC SD":
            scores["test_pr_auc"].std(),

        "F1 mean":
            scores["test_f1"].mean(),

        "F1 SD":
            scores["test_f1"].std(),

        "MCC mean":
            scores["test_mcc"].mean(),

        "MCC SD":
            scores["test_mcc"].std(),

        "Accuracy mean":
            scores["test_accuracy"].mean(),

        "Accuracy SD":
            scores["test_accuracy"].std()
    }

    results.append(result)

    print(
        f"ROC-AUC: {result['ROC-AUC mean']:.4f} "
        f"+/- {result['ROC-AUC SD']:.4f}"
    )

    print(
        f"PR-AUC: {result['PR-AUC mean']:.4f} "
        f"+/- {result['PR-AUC SD']:.4f}"
    )

    print(
        f"F1: {result['F1 mean']:.4f} "
        f"+/- {result['F1 SD']:.4f}"
    )

    print(
        f"MCC: {result['MCC mean']:.4f} "
        f"+/- {result['MCC SD']:.4f}"
    )

    print(
        f"Accuracy: {result['Accuracy mean']:.4f} "
        f"+/- {result['Accuracy SD']:.4f}"
    )


# ============================================================
# SUMMARY
# ============================================================

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("HYPERPARAMETER TUNING SUMMARY")
print("=" * 60)

print(
    results_df.round(4).to_string(
        index=False
    )
)


# ============================================================
# BEST VALUES
# ============================================================

best_roc = results_df.loc[
    results_df["ROC-AUC mean"].idxmax()
]

best_pr = results_df.loc[
    results_df["PR-AUC mean"].idxmax()
]

best_mcc = results_df.loc[
    results_df["MCC mean"].idxmax()
]

print("\n" + "=" * 60)
print("BEST VALUES")
print("=" * 60)

print(
    "\nBest ROC-AUC:"
)

print(
    f"C = {best_roc['C']}, "
    f"ROC-AUC = {best_roc['ROC-AUC mean']:.4f}"
)

print(
    "\nBest PR-AUC:"
)

print(
    f"C = {best_pr['C']}, "
    f"PR-AUC = {best_pr['PR-AUC mean']:.4f}"
)

print(
    "\nBest MCC:"
)

print(
    f"C = {best_mcc['C']}, "
    f"MCC = {best_mcc['MCC mean']:.4f}"
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    "results/logistic_tuning_1000.csv",
    index=False
)

print(
    "\nSaved:"
    " results/logistic_tuning_1000.csv"
)