import pandas as pd
import numpy as np

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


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


# ============================================================
# SPLIT GROUPS
# ============================================================

resistant = df[
    df["phenotype"] == "resistant"
]

susceptible = df[
    df["phenotype"] == "susceptible"
]


print("=" * 60)
print("1000-GENOME 4-MER STATISTICAL ANALYSIS")
print("=" * 60)

print("\nDataset shape:", df.shape)

print(
    "\nNumber of 4-mers:",
    len(kmer_columns)
)

print(
    "\nResistant genomes:",
    len(resistant)
)

print(
    "Susceptible genomes:",
    len(susceptible)
)


# ============================================================
# TEST EVERY 4-MER
# ============================================================

results = []

for kmer in kmer_columns:

    r = resistant[kmer].values
    s = susceptible[kmer].values

    statistic, p_value = mannwhitneyu(
        r,
        s,
        alternative="two-sided"
    )

    r_mean = np.mean(r)
    s_mean = np.mean(s)

    difference = r_mean - s_mean

    results.append({
        "kmer": kmer,
        "Resistant_mean": r_mean,
        "Susceptible_mean": s_mean,
        "Difference": difference,
        "Abs_difference": abs(difference),
        "p_value": p_value
    })


results_df = pd.DataFrame(results)


# ============================================================
# FDR CORRECTION
# ============================================================

reject, q_values, _, _ = multipletests(
    results_df["p_value"],
    method="fdr_bh"
)

results_df["FDR_q_value"] = q_values
results_df["FDR_significant"] = reject


# ============================================================
# SORT BY FDR
# ============================================================

results_by_fdr = results_df.sort_values(
    "FDR_q_value"
)


# ============================================================
# SORT BY EFFECT SIZE
# ============================================================

results_by_difference = results_df.sort_values(
    "Abs_difference",
    ascending=False
)


# ============================================================
# SIGNIFICANT FEATURES
# ============================================================

significant = results_df[
    results_df["FDR_significant"]
].copy()

significant = significant.sort_values(
    "FDR_q_value"
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("STATISTICAL RESULTS")
print("=" * 60)

print(
    "\nTotal 4-mers tested:",
    len(results_df)
)

print(
    "\nFDR-significant 4-mers:",
    len(significant)
)


print("\n" + "=" * 60)
print("TOP 20 4-MERS BY FDR")
print("=" * 60)

print(
    results_by_fdr[
        [
            "kmer",
            "Resistant_mean",
            "Susceptible_mean",
            "Difference",
            "p_value",
            "FDR_q_value"
        ]
    ].head(20).to_string(index=False)
)


print("\n" + "=" * 60)
print("TOP 20 BY ABSOLUTE FREQUENCY DIFFERENCE")
print("=" * 60)

print(
    results_by_difference[
        [
            "kmer",
            "Resistant_mean",
            "Susceptible_mean",
            "Difference",
            "p_value",
            "FDR_q_value"
        ]
    ].head(20).to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

results_df.to_csv(
    "results/kmer_statistical_analysis_1000.csv",
    index=False
)

significant.to_csv(
    "results/significant_kmers_1000.csv",
    index=False
)


print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)

print(
    "\nresults/kmer_statistical_analysis_1000.csv"
)

print(
    "results/significant_kmers_1000.csv"
)