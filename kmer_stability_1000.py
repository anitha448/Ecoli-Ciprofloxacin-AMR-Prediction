import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# ============================================================
# SETTINGS
# ============================================================

DATA_FILE = "data/ecoli_4mer_features_1000.csv"
OUTPUT_FILE = "results/kmer_stability_1000.csv"

N_SPLITS = 5
C = 0.3
RANDOM_STATE = 42

# Number of top features to track in each fold
TOP_N = 50


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE)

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
print("K-MER STABILITY ANALYSIS")
print("=" * 60)

print("\nDataset:", X.shape)
print("Total 4-mers:", len(kmer_columns))
print("Number of folds:", N_SPLITS)
print("Tracking top features:", TOP_N)


# ============================================================
# CROSS-VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


selection_counts = {
    kmer: 0
    for kmer in kmer_columns
}


coefficient_values = {
    kmer: []
    for kmer in kmer_columns
}


for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y),
    start=1
):

    print("\n" + "=" * 60)
    print(f"FOLD {fold}")
    print("=" * 60)

    X_train = X.iloc[train_idx]
    y_train = y.iloc[train_idx]

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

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
                random_state=RANDOM_STATE
            )
        )
    ])

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Extract coefficients
    # --------------------------------------------------------

    coefficients = (
        model.named_steps["logistic"].coef_[0]
    )

    fold_results = pd.DataFrame({
        "kmer": kmer_columns,
        "coefficient": coefficients
    })

    fold_results["absolute_coefficient"] = (
        fold_results["coefficient"].abs()
    )

    fold_results = fold_results.sort_values(
        "absolute_coefficient",
        ascending=False
    )

    # --------------------------------------------------------
    # Select top N
    # --------------------------------------------------------

    top_features = (
        fold_results
        .head(TOP_N)
        ["kmer"]
        .tolist()
    )

    for kmer in top_features:
        selection_counts[kmer] += 1

    # Store coefficient for every k-mer
    for _, row in fold_results.iterrows():

        coefficient_values[
            row["kmer"]
        ].append(
            row["coefficient"]
        )

    print(
        f"Top {TOP_N} features identified."
    )

    print(
        "Top 10:"
    )

    print(
        fold_results[
            [
                "kmer",
                "coefficient"
            ]
        ]
        .head(10)
        .to_string(index=False)
    )


# ============================================================
# BUILD STABILITY TABLE
# ============================================================

stability = pd.DataFrame({
    "kmer": kmer_columns,
    "selection_count": [
        selection_counts[kmer]
        for kmer in kmer_columns
    ]
})


stability["selection_frequency"] = (
    stability["selection_count"]
    / N_SPLITS
)


# ============================================================
# COEFFICIENT STABILITY
# ============================================================

mean_coefficients = []
sd_coefficients = []

for kmer in kmer_columns:

    values = coefficient_values[kmer]

    mean_coefficients.append(
        np.mean(values)
    )

    sd_coefficients.append(
        np.std(values)
    )


stability["mean_coefficient"] = (
    mean_coefficients
)

stability["sd_coefficient"] = (
    sd_coefficients
)

stability["mean_absolute_coefficient"] = (
    stability["mean_coefficient"].abs()
)


# ============================================================
# STABILITY CATEGORY
# ============================================================

def classify_stability(count):

    if count == 5:
        return "very_stable"

    elif count >= 4:
        return "stable"

    elif count >= 3:
        return "moderately_stable"

    elif count >= 2:
        return "weakly_stable"

    else:
        return "unstable"


stability["stability_category"] = (
    stability["selection_count"]
    .apply(classify_stability)
)


# ============================================================
# SORT BY STABILITY
# ============================================================

stability = stability.sort_values(
    [
        "selection_count",
        "mean_absolute_coefficient"
    ],
    ascending=[False, False]
).reset_index(drop=True)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("K-MER STABILITY RESULTS")
print("=" * 60)

print(
    "\nFeatures selected in all 5 folds:",
    (
        stability["selection_count"] == 5
    ).sum()
)

print(
    "Features selected in >=4 folds:",
    (
        stability["selection_count"] >= 4
    ).sum()
)

print(
    "Features selected in >=3 folds:",
    (
        stability["selection_count"] >= 3
    ).sum()
)


# ============================================================
# TOP 50 MOST STABLE
# ============================================================

print("\n" + "=" * 60)
print("TOP 50 MOST STABLE 4-MERS")
print("=" * 60)

print(
    stability[
        [
            "kmer",
            "selection_count",
            "selection_frequency",
            "mean_coefficient",
            "sd_coefficient",
            "stability_category"
        ]
    ]
    .head(50)
    .to_string(index=False)
)


# ============================================================
# VERY STABLE FEATURES
# ============================================================

very_stable = stability[
    stability["selection_count"] == 5
]


print("\n" + "=" * 60)
print("FEATURES SELECTED IN ALL 5 FOLDS")
print("=" * 60)

print(
    "\nNumber:",
    len(very_stable)
)

if len(very_stable) > 0:

    print(
        very_stable[
            [
                "kmer",
                "mean_coefficient",
                "sd_coefficient"
            ]
        ]
        .to_string(index=False)
    )


# ============================================================
# STABLE FEATURES >= 4 FOLDS
# ============================================================

stable_features = stability[
    stability["selection_count"] >= 4
]


print("\n" + "=" * 60)
print("FEATURES SELECTED IN >=4 OF 5 FOLDS")
print("=" * 60)

print(
    "\nNumber:",
    len(stable_features)
)

print(
    stable_features[
        [
            "kmer",
            "selection_count",
            "selection_frequency",
            "mean_coefficient",
            "sd_coefficient"
        ]
    ]
    .to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

stability.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)

print(
    OUTPUT_FILE
)