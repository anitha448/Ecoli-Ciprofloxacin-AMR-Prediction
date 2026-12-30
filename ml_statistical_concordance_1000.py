import pandas as pd
import numpy as np


# ============================================================
# LOAD COMBINED RESULTS
# ============================================================

file = "results/final_kmer_interpretation_1000.csv"

df = pd.read_csv(file)


print("=" * 60)
print("ML–STATISTICAL K-MER CONCORDANCE ANALYSIS")
print("=" * 60)

print("\nTotal 4-mers:", len(df))


# ============================================================
# DEFINE DIRECTIONS
# ============================================================

# Logistic regression:
# Positive coefficient -> resistance-associated
# Negative coefficient -> susceptibility-associated

df["ML_direction"] = np.where(
    df["coefficient"] > 0,
    "resistance",
    "susceptibility"
)


# Statistical analysis:
# Positive Difference -> higher frequency in resistant
# Negative Difference -> higher frequency in susceptible

df["Statistical_direction"] = np.where(
    df["Difference"] > 0,
    "resistance",
    "susceptibility"
)


# ============================================================
# DIRECTIONAL AGREEMENT
# ============================================================

df["direction_agreement"] = (
    df["ML_direction"]
    ==
    df["Statistical_direction"]
)


agreement_count = (
    df["direction_agreement"].sum()
)

agreement_percent = (
    agreement_count / len(df) * 100
)


print("\n" + "=" * 60)
print("DIRECTIONAL AGREEMENT")
print("=" * 60)

print(
    f"\nAgreement: "
    f"{agreement_count}/{len(df)} "
    f"({agreement_percent:.2f}%)"
)


# ============================================================
# BOTH FDR SIGNIFICANT + STRONG ML
# ============================================================

# Use FDR < 0.05 as statistical significance.
#
# For ML importance, use absolute coefficient >= median.
# This avoids arbitrarily selecting only 10 features.

coefficient_threshold = (
    df["absolute_coefficient"].median()
)

print(
    "\nMedian absolute coefficient:",
    round(coefficient_threshold, 4)
)


df["strong_ML"] = (
    df["absolute_coefficient"]
    >= coefficient_threshold
)

df["FDR_significant"] = (
    df["FDR_q_value"] < 0.05
)


df["concordant"] = (
    df["strong_ML"]
    &
    df["FDR_significant"]
    &
    df["direction_agreement"]
)


concordant = (
    df[df["concordant"]]
    .sort_values(
        "absolute_coefficient",
        ascending=False
    )
)


print("\n" + "=" * 60)
print("CONCORDANT K-MERS")
print("=" * 60)

print(
    "\nNumber of concordant k-mers:",
    len(concordant)
)


print(
    concordant[
        [
            "kmer",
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


# ============================================================
# TOP 20 ML FEATURES WITH STATISTICS
# ============================================================

top_ml = (
    df
    .sort_values(
        "absolute_coefficient",
        ascending=False
    )
    .head(20)
)


print("\n" + "=" * 60)
print("TOP 20 ML FEATURES + STATISTICAL EVIDENCE")
print("=" * 60)

print(
    top_ml[
        [
            "kmer",
            "coefficient",
            "Difference",
            "p_value",
            "FDR_q_value",
            "ML_direction",
            "Statistical_direction",
            "direction_agreement"
        ]
    ]
    .to_string(index=False)
)


# ============================================================
# TOP FDR FEATURES + ML COEFFICIENTS
# ============================================================

top_fdr = (
    df
    .sort_values(
        "FDR_q_value",
        ascending=True
    )
    .head(20)
)


print("\n" + "=" * 60)
print("TOP 20 FDR FEATURES + ML COEFFICIENTS")
print("=" * 60)

print(
    top_fdr[
        [
            "kmer",
            "FDR_q_value",
            "Difference",
            "coefficient",
            "absolute_coefficient",
            "direction_agreement"
        ]
    ]
    .to_string(index=False)
)


# ============================================================
# FDR-SIGNIFICANT FEATURES
# ============================================================

fdr_features = (
    df[
        df["FDR_q_value"] < 0.05
    ]
)


print("\n" + "=" * 60)
print("FDR-SIGNIFICANT FEATURES")
print("=" * 60)

print(
    "\nFDR-significant:",
    len(fdr_features)
)


print(
    "Of these, directionally concordant:",
    fdr_features["direction_agreement"].sum()
)


# ============================================================
# SAVE ALL RESULTS
# ============================================================

df.to_csv(
    "results/kmer_ml_statistical_concordance_1000.csv",
    index=False
)


concordant.to_csv(
    "results/concordant_kmers_1000.csv",
    index=False
)


top_ml.to_csv(
    "results/top20_ml_kmers_with_statistics_1000.csv",
    index=False
)


print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)

print(
    "\nresults/kmer_ml_statistical_concordance_1000.csv"
)

print(
    "results/concordant_kmers_1000.csv"
)

print(
    "results/top20_ml_kmers_with_statistics_1000.csv"
)