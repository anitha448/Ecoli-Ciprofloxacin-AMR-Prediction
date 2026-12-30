import pandas as pd
import glob
import os

print("=" * 60)
print("1000-GENOME QC")
print("=" * 60)

# ------------------------------------------------------------
# Metadata
# ------------------------------------------------------------

metadata = pd.read_csv(
    "data/ecoli_ciprofloxacin_1000.csv"
)

metadata_ids = set(
    metadata["assembly_ID"]
    .dropna()
    .astype(str)
)

print(
    "\nMetadata genomes:",
    len(metadata_ids)
)


# ------------------------------------------------------------
# FASTA files
# ------------------------------------------------------------

fasta_files = glob.glob(
    "data/ncbi_genomes_1000/**/**/*_genomic.fna",
    recursive=True
)

downloaded_ids = set()

for fasta in fasta_files:

    filename = os.path.basename(fasta)

    # Assembly ID is the directory immediately above the file
    assembly_id = os.path.basename(
        os.path.dirname(fasta)
    )

    downloaded_ids.add(
        assembly_id
    )


print(
    "Downloaded genomes:",
    len(downloaded_ids)
)


# ------------------------------------------------------------
# Compare
# ------------------------------------------------------------

missing = metadata_ids - downloaded_ids

extra = downloaded_ids - metadata_ids


print(
    "\nMissing genomes:",
    len(missing)
)

print(
    "Extra genomes:",
    len(extra)
)


# ------------------------------------------------------------
# Results
# ------------------------------------------------------------

if len(missing) == 0 and len(extra) == 0:

    print(
        "\n✅ ALL 1000 METADATA GENOMES MATCH FASTA FILES!"
    )

else:

    print(
        "\n⚠️ MISMATCH DETECTED"
    )

    if missing:
        print(
            "\nFirst missing IDs:"
        )
        print(
            list(missing)[:10]
        )

    if extra:
        print(
            "\nFirst extra IDs:"
        )
        print(
            list(extra)[:10]
        )