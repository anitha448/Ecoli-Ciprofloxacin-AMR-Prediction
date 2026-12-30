import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# ============================================================
# SETTINGS
# ============================================================

C = 0.3
RANDOM_STATE = 42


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
print("4-MER FEATURE INTERPRETATION")
print("=" * 60)

print("\nDataset:", X.shape)
print("Number of 4-mers:", len(kmer_columns))


# ============================================================
# TRAIN FINAL MODEL ON ALL 1000 GENOMES
# ============================================================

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


print("\nTraining final interpretation model...")

model.fit(
    X,
    y
)

print("Training completed.")


# ============================================================
# EXTRACT LOGISTIC REGRESSION COEFFICIENTS
# ============================================================

logistic = model.named_steps["logistic"]

coefficients = logistic.coef_[0]


results = pd.DataFrame({
    "kmer": kmer_columns,
    "coefficient": coefficients
})


results["absolute_coefficient"] = (
    results["coefficient"].abs()
)


# ============================================================
# SORT FEATURES
# ============================================================

results = results.sort_values(
    "absolute_coefficient",
    ascending=False
).reset_index(drop=True)


# ============================================================
# TOP RESISTANCE-ASSOCIATED FEATURES
# ============================================================

resistance_features = (
    results[
        results["coefficient"] > 0
    ]
    .sort_values(
        "coefficient",
        ascending=False
    )
)


print("\n" + "=" * 60)
print("TOP 20 RESISTANCE-ASSOCIATED 4-MERS")
print("=" * 60)

print(
    resistance_features[
        [
            "kmer",
            "coefficient",
            "absolute_coefficient"
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# TOP SUSCEPTIBILITY-ASSOCIATED FEATURES
# ============================================================

susceptibility_features = (
    results[
        results["coefficient"] < 0
    ]
    .sort_values(
        "coefficient",
        ascending=True
    )
)


print("\n" + "=" * 60)
print("TOP 20 SUSCEPTIBILITY-ASSOCIATED 4-MERS")
print("=" * 60)

print(
    susceptibility_features[
        [
            "kmer",
            "coefficient",
            "absolute_coefficient"
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# TOP 20 OVERALL
# ============================================================

print("\n" + "=" * 60)
print("TOP 20 4-MERS BY ABSOLUTE COEFFICIENT")
print("=" * 60)

print(
    results[
        [
            "kmer",
            "coefficient",
            "absolute_coefficient"
        ]
    ]
    .head(20)
    .to_string(index=False)
)


# ============================================================
# MERGE WITH STATISTICAL RESULTS
# ============================================================

stat_file = (
    "results/kmer_statistical_analysis_1000.csv"
)

try:

    stats = pd.read_csv(
        stat_file
    )

    print("\nStatistical results loaded.")

    merged = results.merge(
        stats[
            [
                "kmer",
                "Resistant_mean",
                "Susceptible_mean",
                "Difference",
                "p_value",
                "FDR_q_value"
            ]
        ],
        on="kmer",
        how="left"
    )

    merged.to_csv(
        "results/final_kmer_interpretation_1000.csv",
        index=False
    )

    print(
        "Saved: "
        "results/final_kmer_interpretation_1000.csv"
    )

except FileNotFoundError:

    print(
        "\nWARNING: Statistical result file not found."
    )

    results.to_csv(
        "results/final_kmer_interpretation_1000.csv",
        index=False
    )


# ============================================================
# TOP 20 COEFFICIENT PLOT
# ============================================================

top20 = results.head(20).copy()

top20 = top20.sort_values(
    "coefficient"
)


plt.figure(
    figsize=(9, 7)
)

plt.barh(
    top20["kmer"],
    top20["coefficient"]
)

plt.axvline(
    0,
    linestyle="--"
)

plt.xlabel(
    "Logistic Regression Coefficient"
)

plt.ylabel(
    "4-mer"
)

plt.title(
    "Top 20 4-mer Features by Model Coefficient"
)

plt.tight_layout()

plt.savefig(
    "results/top20_kmer_coefficients_1000.png",
    dpi=300
)

plt.close()


# ============================================================
# TOP 10 RESISTANCE + TOP 10 SUSCEPTIBILITY
# ============================================================

top_resistance = (
    resistance_features
    .head(10)
)

top_susceptibility = (
    susceptibility_features
    .head(10)
)

interpretation_plot = pd.concat([
    top_susceptibility,
    top_resistance
])

interpretation_plot = (
    interpretation_plot
    .sort_values("coefficient")
)


plt.figure(
    figsize=(9, 8)
)

plt.barh(
    interpretation_plot["kmer"],
    interpretation_plot["coefficient"]
)

plt.axvline(
    0,
    linestyle="--"
)

plt.xlabel(
    "Logistic Regression Coefficient"
)

plt.ylabel(
    "4-mer"
)

plt.title(
    "Resistance- and Susceptibility-Associated 4-mers"
)

plt.tight_layout()

plt.savefig(
    "results/resistance_susceptibility_kmers_1000.png",
    dpi=300
)

plt.close()


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("INTERPRETATION COMPLETE")
print("=" * 60)

print(
    "\nPositive coefficient = greater association "
    "with resistant class"
)

print(
    "Negative coefficient = greater association "
    "with susceptible class"
)

print("\nSaved:")

print(
    "results/final_kmer_interpretation_1000.csv"
)

print(
    "results/top20_kmer_coefficients_1000.png"
)

print(
    "results/resistance_susceptibility_kmers_1000.png"
)