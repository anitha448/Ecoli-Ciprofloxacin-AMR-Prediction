import pandas as pd
import numpy as np

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    accuracy_score
)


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

X_all = df[kmer_columns]

y = df["phenotype"].map({
    "susceptible": 0,
    "resistant": 1
}).values


print("=" * 60)
print("LEAKAGE-FREE FEATURE SIZE ANALYSIS")
print("=" * 60)

print("\nDataset:", X_all.shape)
print("Total 4-mers:", len(kmer_columns))


# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# FEATURE SIZES
# ============================================================

feature_sizes = [
    10,
    25,
    50,
    100,
    150,
    200,
    226,
    256
]


all_results = []


# ============================================================
# CV
# ============================================================

for n_features in feature_sizes:

    print("\n" + "=" * 60)
    print(f"TOP {n_features} FEATURES")
    print("=" * 60)

    fold_results = []

    for fold, (train_idx, test_idx) in enumerate(
        cv.split(X_all, y),
        start=1
    ):

        X_train = X_all.iloc[train_idx]
        X_test = X_all.iloc[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]


        # ----------------------------------------------------
        # Statistical feature selection ONLY on training data
        # ----------------------------------------------------

        train_df = pd.DataFrame(
            X_train,
            columns=kmer_columns
        )

        resistant = train_df[
            y_train == 1
        ]

        susceptible = train_df[
            y_train == 0
        ]

        p_values = []

        differences = []

        for kmer in kmer_columns:

            r = resistant[kmer].values
            s = susceptible[kmer].values

            _, p = mannwhitneyu(
                r,
                s,
                alternative="two-sided"
            )

            difference = abs(
                r.mean() - s.mean()
            )

            p_values.append(p)
            differences.append(difference)


        # ----------------------------------------------------
        # FDR correction
        # ----------------------------------------------------

        _, q_values, _, _ = multipletests(
            p_values,
            method="fdr_bh"
        )


        stats = pd.DataFrame({
            "kmer": kmer_columns,
            "p_value": p_values,
            "q_value": q_values,
            "difference": differences
        })


        # ----------------------------------------------------
        # Rank by FDR
        # ----------------------------------------------------

        stats = stats.sort_values(
            ["q_value", "difference"],
            ascending=[True, False]
        )

        selected = stats.head(
            n_features
        )["kmer"].tolist()


        # ----------------------------------------------------
        # Model
        # ----------------------------------------------------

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


        model.fit(
            X_train[selected],
            y_train
        )


        # ----------------------------------------------------
        # Predictions
        # ----------------------------------------------------

        probabilities = model.predict_proba(
            X_test[selected]
        )[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)


        # ----------------------------------------------------
        # Metrics
        # ----------------------------------------------------

        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )

        pr_auc = average_precision_score(
            y_test,
            probabilities
        )

        f1 = f1_score(
            y_test,
            predictions
        )

        mcc = matthews_corrcoef(
            y_test,
            predictions
        )

        accuracy = accuracy_score(
            y_test,
            predictions
        )


        fold_results.append({
            "fold": fold,
            "n_features": n_features,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,
            "F1": f1,
            "MCC": mcc,
            "Accuracy": accuracy
        })


        print(
            f"Fold {fold}: "
            f"selected={len(selected)}, "
            f"ROC-AUC={roc_auc:.4f}, "
            f"PR-AUC={pr_auc:.4f}, "
            f"F1={f1:.4f}, "
            f"MCC={mcc:.4f}, "
            f"Accuracy={accuracy:.4f}"
        )


    # --------------------------------------------------------
    # Mean / SD
    # --------------------------------------------------------

    fold_df = pd.DataFrame(
        fold_results
    )

    result = {
        "Features": n_features,

        "ROC-AUC mean":
            fold_df["ROC-AUC"].mean(),

        "ROC-AUC SD":
            fold_df["ROC-AUC"].std(),

        "PR-AUC mean":
            fold_df["PR-AUC"].mean(),

        "PR-AUC SD":
            fold_df["PR-AUC"].std(),

        "F1 mean":
            fold_df["F1"].mean(),

        "F1 SD":
            fold_df["F1"].std(),

        "MCC mean":
            fold_df["MCC"].mean(),

        "MCC SD":
            fold_df["MCC"].std(),

        "Accuracy mean":
            fold_df["Accuracy"].mean(),

        "Accuracy SD":
            fold_df["Accuracy"].std()
    }

    all_results.append(result)


# ============================================================
# FINAL COMPARISON
# ============================================================

results_df = pd.DataFrame(
    all_results
)

print("\n" + "=" * 60)
print("FEATURE SIZE COMPARISON")
print("=" * 60)

print(
    results_df.round(4).to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    "results/feature_size_cv_1000.csv",
    index=False
)

print(
    "\nSaved:"
    " results/feature_size_cv_1000.csv"
)
