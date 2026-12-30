import pandas as pd
import numpy as np

from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. LOAD FEATURE MATRIX
# ============================================================

file = "data/ecoli_4mer_features.csv"

df = pd.read_csv(file)

print("=" * 60)
print("4-MER STATISTICAL ANALYSIS")
print("=" * 60)

print("\nDataset shape:", df.shape)


# ============================================================
# 2. IDENTIFY 4-MER COLUMNS
# ============================================================

kmer_columns = [
    c for c in df.columns
    if len(c) == 4 and
    set(c).issubset(set("ACGT"))
]

print(
    "Number of 4-mers:",
    len(kmer_columns)
)


# ============================================================
# 3. SPLIT RESISTANT / SUSCEPTIBLE
# ============================================================

resistant = df[
    df["phenotype"] == "resistant"
]

susceptible = df[
    df["phenotype"] == "susceptible"
]

print(
    "\nResistant genomes:",
    len(resistant)
)

print(
    "Susceptible genomes:",
    len(susceptible)
)


# ============================================================
# 4. STATISTICAL TEST FOR EACH 4-MER
# ============================================================

results = []

for kmer in kmer_columns:

    resistant_values = resistant[kmer]

    susceptible_values = susceptible[kmer]

    # Mean frequency
    resistant_mean = resistant_values.mean()

    susceptible_mean = susceptible_values.mean()

    # Difference
    difference = (
        resistant_mean -
        susceptible_mean
    )

    # Mann-Whitney U test
    statistic, p_value = mannwhitneyu(
        resistant_values,
        susceptible_values,
        alternative="two-sided"
    )

    results.append({

        "kmer": kmer,

        "Resistant_mean":
            resistant_mean,

        "Susceptible_mean":
            susceptible_mean,

        "Difference":
            difference,

        "p_value":
            p_value

    })


# ============================================================
# 5. CREATE RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(results)


# ============================================================
# 6. FDR CORRECTION
# ============================================================

reject, q_values, _, _ = multipletests(
    results_df["p_value"],
    method="fdr_bh"
)

results_df["FDR_q_value"] = q_values

results_df["Significant_FDR"] = reject


# ============================================================
# 7. SORT BY FDR
# ============================================================

results_df = results_df.sort_values(
    "FDR_q_value"
)


# ============================================================
# 8. SUMMARY
# ============================================================

print("\nTotal 4-mers tested:")

print(
    len(results_df)
)

print(
    "\nFDR-significant 4-mers:",
    results_df["Significant_FDR"].sum()
)


# ============================================================
# 9. TOP 20 BY FDR
# ============================================================

print("\n" + "=" * 60)
print("TOP 20 4-MERS BY FDR")
print("=" * 60)

print(
    results_df[
        [
            "kmer",
            "Resistant_mean",
            "Susceptible_mean",
            "Difference",
            "p_value",
            "FDR_q_value"
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# 10. TOP 20 BY ABSOLUTE FREQUENCY DIFFERENCE
# ============================================================

top_difference = results_df.copy()

top_difference["Absolute_difference"] = (
    top_difference["Difference"].abs()
)

top_difference = top_difference.sort_values(
    "Absolute_difference",
    ascending=False
)

print("\n" + "=" * 60)
print("TOP 20 BY ABSOLUTE FREQUENCY DIFFERENCE")
print("=" * 60)

print(
    top_difference[
        [
            "kmer",
            "Resistant_mean",
            "Susceptible_mean",
            "Difference",
            "p_value",
            "FDR_q_value"
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# 11. SAVE RESULTS
# ============================================================

output = "results/kmer_statistical_analysis.csv"

results_df.to_csv(
    output,
    index=False
)

print("\nSaved:", output)
