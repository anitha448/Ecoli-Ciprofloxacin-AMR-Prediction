import pandas as pd
import os
import glob

# Load our 50-genome phenotype dataset
metadata = pd.read_csv(
    "data/ecoli_ciprofloxacin_50.csv"
)

# Get downloaded FASTA files
fasta_files = glob.glob(
    "data/ncbi_genomes/ncbi_dataset/data/*/*_genomic.fna"
)

# Extract assembly IDs from the FASTA paths
downloaded_ids = set()

for file in fasta_files:

    folder = os.path.basename(
        os.path.dirname(file)
    )

    downloaded_ids.add(folder)


# Assembly IDs from metadata
metadata_ids = set(
    metadata["assembly_ID"].astype(str)
)

# Compare
missing = metadata_ids - downloaded_ids
extra = downloaded_ids - metadata_ids


print("=" * 60)
print("GENOME QC")
print("=" * 60)

print(
    "Metadata genomes:",
    len(metadata_ids)
)

print(
    "Downloaded genomes:",
    len(downloaded_ids)
)

print(
    "Missing genomes:",
    len(missing)
)

print(
    "Extra genomes:",
    len(extra)
)


if missing:

    print("\nMissing assembly IDs:")

    for x in sorted(missing):
        print(x)


if extra:

    print("\nExtra assembly IDs:")

    for x in sorted(extra):
        print(x)


if not missing:

    print("\n✅ ALL 50 METADATA GENOMES HAVE MATCHING FASTA FILES!")

else:

    print(
        "\n⚠️ Some genomes are missing."
    )