import pandas as pd
import numpy as np

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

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
    "data/ecoli_4mer_features.csv"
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
print("LEAKAGE-FREE K-MER CROSS-VALIDATION")
print("=" * 60)

print("\nTotal genomes:", len(df))
print("Total 4-mers:", len(kmer_columns))


# ============================================================
# 5-FOLD STRATIFIED CV
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Store results
all_results = []
selected_kmers_each_fold = []


# ============================================================
# LOOP THROUGH FOLDS
# ============================================================

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y),
    start=1
):

    print("\n" + "=" * 60)
    print("FOLD", fold)
    print("=" * 60)

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]


    # --------------------------------------------------------
    # FEATURE SELECTION USING TRAINING DATA ONLY
    # --------------------------------------------------------

    p_values = []

    for kmer in kmer_columns:

        resistant_values = X_train.loc[
            y_train == 1,
            kmer
        ]

        susceptible_values = X_train.loc[
            y_train == 0,
            kmer
        ]

        _, p_value = mannwhitneyu(
            resistant_values,
            susceptible_values,
            alternative="two-sided"
        )

        p_values.append(p_value)


    # --------------------------------------------------------
    # FDR CORRECTION
    # --------------------------------------------------------

    reject, q_values, _, _ = multipletests(
        p_values,
        method="fdr_bh"
    )


    # --------------------------------------------------------
    # SELECT SIGNIFICANT K-MERS
    # --------------------------------------------------------

    selected_kmers = [
        kmer
        for kmer, significant
        in zip(kmer_columns, reject)
        if significant
    ]


    # If no k-mers are significant, use top 10 by p-value
    if len(selected_kmers) == 0:

        print(
            "No FDR-significant k-mers in this fold."
        )

        top_indices = np.argsort(
            p_values
        )[:10]

        selected_kmers = [
            kmer_columns[i]
            for i in top_indices
        ]


    selected_kmers_each_fold.append(
        selected_kmers
    )


    print(
        "Selected k-mers:",
        len(selected_kmers)
    )

    print(
        selected_kmers
    )


    # --------------------------------------------------------
    # TRAIN MODEL USING SELECTED K-MERS
    # --------------------------------------------------------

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
        X_train[selected_kmers],
        y_train
    )


    # --------------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------------

    probability = model.predict_proba(
        X_test[selected_kmers]
    )[:, 1]

    prediction = (
        probability >= 0.50
    ).astype(int)


    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    roc_auc = roc_auc_score(
        y_test,
        probability
    )

    pr_auc = average_precision_score(
        y_test,
        probability
    )

    f1 = f1_score(
        y_test,
        prediction,
        zero_division=0
    )

    mcc = matthews_corrcoef(
        y_test,
        prediction
    )

    accuracy = accuracy_score(
        y_test,
        prediction
    )


    print(
        f"ROC-AUC: {roc_auc:.4f}"
    )

    print(
        f"PR-AUC:  {pr_auc:.4f}"
    )

    print(
        f"F1:      {f1:.4f}"
    )

    print(
        f"MCC:     {mcc:.4f}"
    )

    print(
        f"Accuracy:{accuracy:.4f}"
    )


    all_results.append({
        "fold": fold,
        "n_selected_kmers": len(selected_kmers),
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "F1": f1,
        "MCC": mcc,
        "Accuracy": accuracy
    })


# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(
    all_results
)


print("\n" + "=" * 60)
print("LEAKAGE-FREE RESULTS")
print("=" * 60)

print(
    results_df.to_string(index=False)
)


# ============================================================
# MEAN AND SD
# ============================================================

metrics = [
    "ROC-AUC",
    "PR-AUC",
    "F1",
    "MCC",
    "Accuracy"
]

print("\n" + "=" * 60)
print("MEAN ± SD")
print("=" * 60)

for metric in metrics:

    mean = results_df[metric].mean()

    sd = results_df[metric].std()

    print(
        f"{metric}: {mean:.4f} +/- {sd:.4f}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df.to_csv(
    "results/proper_kmer_cv.csv",
    index=False
)

print(
    "\nSaved:"
    " results/proper_kmer_cv.csv"
)