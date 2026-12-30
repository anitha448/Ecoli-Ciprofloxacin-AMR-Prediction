import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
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
    "data/ecoli_4mer_features_1000.csv"
)

kmer_columns = [
    c for c in df.columns
    if len(c) == 4
    and set(c).issubset(set("ACGT"))
]

X = df[kmer_columns].values

y = df["phenotype"].map({
    "susceptible": 0,
    "resistant": 1
}).values


print("=" * 60)
print("RELATEDNESS ROBUSTNESS ANALYSIS")
print("=" * 60)

print("\nDataset:", X.shape)


# ============================================================
# STANDARDIZE + PCA
# ============================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA(
    n_components=20,
    random_state=42
)

X_pca = pca.fit_transform(X_scaled)

print(
    "Variance explained by 20 PCs:",
    round(
        pca.explained_variance_ratio_.sum(),
        4
    )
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
# CLUSTER SETTINGS
# ============================================================

cluster_numbers = [
    10,
    20,
    30,
    50
]

all_results = []


# ============================================================
# TEST EACH CLUSTER RESOLUTION
# ============================================================

for n_clusters in cluster_numbers:

    print("\n" + "=" * 60)
    print(
        f"CLUSTER RESOLUTION: {n_clusters} GROUPS"
    )
    print("=" * 60)


    # --------------------------------------------------------
    # Clustering
    # --------------------------------------------------------

    clusterer = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )

    groups = clusterer.fit_predict(
        X_pca
    )


    group_sizes = pd.Series(
        groups
    ).value_counts()

    print(
        "\nSmallest group:",
        group_sizes.min()
    )

    print(
        "Largest group:",
        group_sizes.max()
    )


    # --------------------------------------------------------
    # Grouped CV
    # --------------------------------------------------------

    cv = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    fold_results = []


    for fold, (train_idx, test_idx) in enumerate(
        cv.split(
            X,
            y,
            groups=groups
        ),
        start=1
    ):

        X_train = X[train_idx]
        X_test = X[test_idx]

        y_train = y[train_idx]
        y_test = y[test_idx]


        train_groups = set(
            groups[train_idx]
        )

        test_groups = set(
            groups[test_idx]
        )

        overlap = train_groups.intersection(
            test_groups
        )


        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        model.fit(
            X_train,
            y_train
        )


        # ----------------------------------------------------
        # Predict
        # ----------------------------------------------------

        probabilities = model.predict_proba(
            X_test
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
            "clusters": n_clusters,
            "fold": fold,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,
            "F1": f1,
            "MCC": mcc,
            "Accuracy": accuracy,
            "Group_overlap": len(overlap)
        })


        print(
            f"Fold {fold}: "
            f"ROC-AUC={roc_auc:.4f}, "
            f"PR-AUC={pr_auc:.4f}, "
            f"F1={f1:.4f}, "
            f"MCC={mcc:.4f}, "
            f"Accuracy={accuracy:.4f}"
        )


    fold_df = pd.DataFrame(
        fold_results
    )

    all_results.extend(
        fold_results
    )


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print(
        "\nMean ROC-AUC:",
        round(
            fold_df["ROC-AUC"].mean(),
            4
        )
    )

    print(
        "Mean PR-AUC:",
        round(
            fold_df["PR-AUC"].mean(),
            4
        )
    )

    print(
        "Mean F1:",
        round(
            fold_df["F1"].mean(),
            4
        )
    )

    print(
        "Mean MCC:",
        round(
            fold_df["MCC"].mean(),
            4
        )
    )

    print(
        "Mean Accuracy:",
        round(
            fold_df["Accuracy"].mean(),
            4
        )
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

all_df = pd.DataFrame(
    all_results
)

summary = (
    all_df
    .groupby("clusters")
    .agg(
        ROC_AUC_mean=("ROC-AUC", "mean"),
        ROC_AUC_SD=("ROC-AUC", "std"),
        PRAUC_mean=("PR-AUC", "mean"),
        PRAUC_SD=("PR-AUC", "std"),
        F1_mean=("F1", "mean"),
        F1_SD=("F1", "std"),
        MCC_mean=("MCC", "mean"),
        MCC_SD=("MCC", "std"),
        Accuracy_mean=("Accuracy", "mean"),
        Accuracy_SD=("Accuracy", "std")
    )
    .reset_index()
)


print("\n" + "=" * 60)
print("RELATEDNESS ROBUSTNESS SUMMARY")
print("=" * 60)

print(
    summary.round(4).to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

all_df.to_csv(
    "results/relatedness_robustness_folds_1000.csv",
    index=False
)

summary.to_csv(
    "results/relatedness_robustness_summary_1000.csv",
    index=False
)


print("\nSaved:")
print(
    "results/relatedness_robustness_folds_1000.csv"
)

print(
    "results/relatedness_robustness_summary_1000.csv"
)