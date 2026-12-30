import pandas as pd
import numpy as np


# ============================================================
# FILES
# ============================================================

STABILITY_FILE = "results/kmer_stability_1000.csv"
CONCORDANCE_FILE = "results/kmer_ml_statistical_concordance_1000.csv"

OUTPUT_FILE = "results/final_candidate_kmers_1000.csv"


# ============================================================
# LOAD RESULTS
# ============================================================

stability = pd.read_csv(STABILITY_FILE)
concordance = pd.read_csv(CONCORDANCE_FILE)


print("=" * 60)
print("FINAL CANDIDATE K-MER SELECTION")
print("=" * 60)


# ============================================================
# MERGE
# ============================================================

df = stability.merge(
    concordance[
        [
            "kmer",
            "coefficient",
            "absolute_coefficient",
            "Resistant_mean",
            "Susceptible_mean",
            "Difference",
            "p_value",
            "FDR_q_value",
            "ML_direction",
            "Statistical_direction",
            "direction_agreement"
        ]
    ],
    on="kmer",
    how="inner"
)


print("\nTotal k-mers:", len(df))


# ============================================================
# DEFINE CRITERIA
# ============================================================

# Criterion 1:
# Statistically significant after FDR correction

df["FDR_significant"] = (
    df["FDR_q_value"] < 0.05
)


# Criterion 2:
# Selected in at least 4 of 5 folds

df["stable"] = (
    df["selection_count"] >= 4
)


# Criterion 3:
# Strong ML contribution.
#
# We use the top 50% of absolute coefficients
# rather than an arbitrary coefficient value.

coefficient_cutoff = (
    df["absolute_coefficient"].median()
)

df["strong_ML"] = (
    df["absolute_coefficient"]
    >= coefficient_cutoff
)


# Criterion 4:
# ML direction agrees with statistical direction

df["directionally_concordant"] = (
    df["direction_agreement"]
)


# ============================================================
# FINAL ROBUST CANDIDATES
# ============================================================

df["final_candidate"] = (
    df["FDR_significant"]
    &
    df["stable"]
    &
    df["strong_ML"]
    &
    df["directionally_concordant"]
)


candidates = (
    df[
        df["final_candidate"]
    ]
    .sort_values(
        [
            "selection_count",
            "absolute_coefficient",
            "FDR_q_value"
        ],
        ascending=[
            False,
            False,
            True
        ]
    )
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 60)
print("FINAL CANDIDATE CRITERIA")
print("=" * 60)

print(
    "\nFDR significant:",
    df["FDR_significant"].sum()
)

print(
    "Stable (>=4/5 folds):",
    df["stable"].sum()
)

print(
    "Strong ML:",
    df["strong_ML"].sum()
)

print(
    "Directionally concordant:",
    df["directionally_concordant"].sum()
)

print(
    "\nFINAL ROBUST CANDIDATES:",
    len(candidates)
)


# ============================================================
# PRINT CANDIDATES
# ============================================================

print("\n" + "=" * 60)
print("FINAL ROBUST CANDIDATE 4-MERS")
print("=" * 60)

if len(candidates) > 0:

    print(
        candidates[
            [
                "kmer",
                "selection_count",
                "selection_frequency",
                "coefficient",
                "absolute_coefficient",
                "Resistant_mean",
                "Susceptible_mean",
                "Difference",
                "p_value",
                "FDR_q_value",
                "ML_direction"
            ]
        ]
        .to_string(index=False)
    )

else:

    print(
        "\nNo k-mers met all four criteria."
    )


# ============================================================
# RESISTANCE CANDIDATES
# ============================================================

resistance = candidates[
    candidates["ML_direction"] == "resistance"
]


print("\n" + "=" * 60)
print("RESISTANCE-ASSOCIATED CANDIDATES")
print("=" * 60)

print(
    "\nNumber:",
    len(resistance)
)

if len(resistance) > 0:

    print(
        resistance[
            [
                "kmer",
                "selection_count",
                "coefficient",
                "Difference",
                "FDR_q_value"
            ]
        ]
        .to_string(index=False)
    )


# ============================================================
# SUSCEPTIBILITY CANDIDATES
# ============================================================

susceptibility = candidates[
    candidates["ML_direction"] == "susceptibility"
]


print("\n" + "=" * 60)
print("SUSCEPTIBILITY-ASSOCIATED CANDIDATES")
print("=" * 60)

print(
    "\nNumber:",
    len(susceptibility)
)

if len(susceptibility) > 0:

    print(
        susceptibility[
            [
                "kmer",
                "selection_count",
                "coefficient",
                "Difference",
                "FDR_q_value"
            ]
        ]
        .to_string(index=False)
    )


# ============================================================
# SAVE
# ============================================================

candidates.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)

print(
    OUTPUT_FILE
)