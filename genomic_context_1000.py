import pandas as pd
import os


# ============================================================
# SETTINGS
# ============================================================

DATA_FILE = "data/ecoli_4mer_features_1000.csv"

FASTA_ROOT = "data/ncbi_genomes_1000/ncbi_dataset/data"

OUTPUT_SUMMARY = "results/genomic_context_16_kmers_1000.csv"
OUTPUT_DETAIL = "results/genomic_context_by_genome_1000.csv"


# ============================================================
# FINAL 16 CANDIDATE K-MERS
# ============================================================

candidate_kmers = [
    "CGGC",
    "TGAT",
    "CGGA",
    "TGCA",
    "CTTG",
    "GAGC",
    "GGGT",
    "GTCG",
    "GACT",
    "ACCT",
    "TATA",
    "TCTT",
    "ATCT",
    "CCTC",
    "CTCA",
    "CAAT"
]


resistance_kmers = {
    "CGGC",
    "TGAT",
    "CGGA",
    "TGCA",
    "CTTG",
    "GAGC",
    "GGGT",
    "GTCG",
    "GACT"
}


# ============================================================
# LOAD METADATA
# ============================================================

metadata = pd.read_csv(DATA_FILE)

metadata = metadata[
    ["assembly_ID", "phenotype"]
].copy()

metadata["assembly_ID"] = (
    metadata["assembly_ID"]
    .astype(str)
    .str.strip()
)


print("=" * 60)
print("GENOMIC CONTEXT ANALYSIS")
print("=" * 60)

print("\nGenomes:", len(metadata))
print("Candidate k-mers:", len(candidate_kmers))


# ============================================================
# FIND FASTA FILES
# ============================================================

fasta_files = {}

for root, dirs, files in os.walk(FASTA_ROOT):

    for filename in files:

        if not filename.endswith("_genomic.fna"):
            continue

        full_path = os.path.join(
            root,
            filename
        )

        # The directory immediately containing the FASTA
        # is the assembly directory.
        #
        # Example:
        # .../GCA_004282785.1/
        #       GCA_004282785.1_ASM..._genomic.fna

        assembly_id = os.path.basename(
            root
        )

        fasta_files[assembly_id] = full_path


print("\nFASTA files found:", len(fasta_files))


# ============================================================
# CHECK MATCHING
# ============================================================

metadata_ids = set(
    metadata["assembly_ID"]
)

fasta_ids = set(
    fasta_files.keys()
)

missing = metadata_ids - fasta_ids
extra = fasta_ids - metadata_ids


print("Metadata assembly IDs:", len(metadata_ids))
print("Matching FASTA IDs:",
      len(metadata_ids & fasta_ids))

print("Missing FASTA files:",
      len(missing))

print("Extra FASTA files:",
      len(extra))


if len(missing) > 0:

    print("\nFirst missing IDs:")

    for x in sorted(missing)[:20]:
        print(x)


if len(missing) > 0:

    raise RuntimeError(
        "Some metadata assemblies do not have matching FASTA files."
    )


# ============================================================
# SEARCH K-MERS
# ============================================================

results = []


for index, row in metadata.iterrows():

    assembly = row["assembly_ID"]
    phenotype = row["phenotype"]

    fasta = fasta_files[assembly]

    # --------------------------------------------------------
    # Read FASTA
    # --------------------------------------------------------

    sequence_parts = []

    with open(
        fasta,
        "r"
    ) as handle:

        for line in handle:

            if not line.startswith(">"):

                sequence_parts.append(
                    line.strip().upper()
                )

    sequence = "".join(
        sequence_parts
    )

    genome_length = len(sequence)

    # --------------------------------------------------------
    # Search each candidate
    # --------------------------------------------------------

    for kmer in candidate_kmers:

        count = 0
        start = 0

        while True:

            position = sequence.find(
                kmer,
                start
            )

            if position == -1:
                break

            count += 1

            # Count overlapping occurrences
            start = position + 1

        results.append({

            "assembly_ID": assembly,

            "phenotype": phenotype,

            "kmer": kmer,

            "count": count,

            "present": count > 0,

            "genome_length": genome_length

        })

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if (index + 1) % 100 == 0:

        print(
            f"{index + 1}/1000 genomes processed"
        )


# ============================================================
# CREATE DETAIL TABLE
# ============================================================

results_df = pd.DataFrame(
    results
)


print(
    "\nTotal occurrence records:",
    len(results_df)
)


# ============================================================
# SUMMARY
# ============================================================

summary = []


for kmer in candidate_kmers:

    subset = results_df[
        results_df["kmer"] == kmer
    ]

    resistant = subset[
        subset["phenotype"] == "resistant"
    ]

    susceptible = subset[
        subset["phenotype"] == "susceptible"
    ]

    resistant_presence = (
        resistant["present"].mean()
    )

    susceptible_presence = (
        susceptible["present"].mean()
    )

    resistant_count = (
        resistant["count"].mean()
    )

    susceptible_count = (
        susceptible["count"].mean()
    )

    association = (
        "resistance"
        if kmer in resistance_kmers
        else "susceptibility"
    )

    summary.append({

        "kmer": kmer,

        "association": association,

        "resistant_presence_fraction":
            resistant_presence,

        "susceptible_presence_fraction":
            susceptible_presence,

        "presence_difference":
            resistant_presence
            - susceptible_presence,

        "resistant_mean_count":
            resistant_count,

        "susceptible_mean_count":
            susceptible_count,

        "count_difference":
            resistant_count
            - susceptible_count

    })


summary_df = pd.DataFrame(
    summary
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n" + "=" * 60)
print("K-MER GENOMIC PRESENCE SUMMARY")
print("=" * 60)

print(
    summary_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE
# ============================================================

summary_df.to_csv(
    OUTPUT_SUMMARY,
    index=False
)

results_df.to_csv(
    OUTPUT_DETAIL,
    index=False
)


print("\n" + "=" * 60)
print("SAVED")
print("=" * 60)

print(OUTPUT_SUMMARY)
print(OUTPUT_DETAIL)