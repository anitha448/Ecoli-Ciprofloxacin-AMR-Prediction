
## Results and Visualisations

### 1. Receiver Operating Characteristic (ROC) Curve

The final logistic regression model achieved a ROC-AUC of 0.8559 on the held-out test set.

![ROC Curve](figures/final_test_roc_curve.png)

### 2. Precision-Recall Curve

The model achieved a reported PR-AUC of 0.8540 on the held-out test set.

![Precision-Recall Curve](figures/final_test_pr_curve.png)

### 3. Top 20 K-mer Coefficients

Logistic regression coefficients illustrate the associations between selected 4-mer features and ciprofloxacin resistance predictions.

![K-mer Coefficients](figures/top20_kmer_coefficients_1000.png)

### 4. Resistance and Susceptibility-associated K-mers

Visualisation of k-mer features associated with resistant and susceptible phenotypes.

![Resistance and Susceptibility](figures/resistance_susceptibility_kmers_1000.png)
# K-mer-Based Ciprofloxacin Resistance Prediction in *Escherichia coli*

A bioinformatics and machine learning research project investigating whether genome-wide DNA 4-mer frequencies can distinguish ciprofloxacin-resistant and susceptible *E. coli* isolates.

## Objectives

- Curate a balanced genome-linked antimicrobial resistance phenotype dataset.
- Extract normalized 4-mer frequencies from genome assemblies.
- Compare machine learning classifiers and investigate composition-based grouped validation.
- Explore statistical feature selection, feature stability and genomic interpretation.

## Dataset

Phenotype source: [EBI AMR Portal, July 2026 release](https://ftp.ebi.ac.uk/pub/databases/amr_portal/releases/2026-07/phenotype.parquet). The selection script removes missing assembly IDs, excludes phenotypes other than resistant and susceptible, removes assemblies with conflicting labels, deduplicates assembly IDs and randomly samples 500 isolates per class (seed 42). Genome FASTA inputs are expected in the NCBI Datasets directory structure.

## Methodology

1. Retrieve phenotype data and select 1,000 assemblies (500 resistant, 500 susceptible).
2. Obtain genome FASTA files and validate inputs.
3. Generate 256 possible DNA 4-mers and normalize counts by the total number of valid 4-mers.
4. Compare logistic regression, random forest and linear SVM using five-fold stratified cross-validation.
5. Investigate grouped validation using standardized 4-mer frequencies, 20 PCA components and Ward agglomerative clustering. Robustness results cover 10, 20, 30 and 50 clusters.
6. Explore feature significance, stability and genomic context using the associated analysis scripts.
7. Evaluate the final logistic regression configuration (C = 0.3; test fraction = 0.20; seed = 42).

## Recorded results

### Baseline cross-validation (mean)

| Model | ROC-AUC | PR-AUC | F1 | MCC | Accuracy |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8667 | 0.8681 | 0.7866 | 0.5767 | 0.7880 |
| Random Forest | 0.8330 | 0.8393 | 0.7440 | 0.4972 | 0.7480 |
| Linear SVM | 0.8478 | 0.8496 | 0.7696 | 0.5414 | 0.7700 |

### Held-out evaluation

| Metric | Value |
|---|---:|
| ROC-AUC | 0.8559 |
| PR-AUC (as reported) | 0.8540 |
| F1 | 0.7624 |
| MCC | 0.5201 |
| Accuracy | 0.7600 |
| Sensitivity | 0.7700 |
| Specificity | 0.7500 |

### Composition-based grouped validation robustness (mean)

| Clusters | ROC-AUC | PR-AUC | F1 | MCC | Accuracy |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.8107 | 0.8041 | 0.7337 | 0.4852 | 0.7652 |
| 20 | 0.8324 | 0.8233 | 0.7707 | 0.5550 | 0.7778 |
| 30 | 0.8332 | 0.8325 | 0.7680 | 0.5376 | 0.7687 |
| 50 | 0.8448 | 0.8496 | 0.7559 | 0.5166 | 0.7567 |

These are previously recorded outputs, not independently reproduced results.

## Installation

Recorded Python version: 3.11.9.

```bash
git clone https://github.com/anitha448/Ecoli-Ciprofloxacin-AMR-Prediction.git
cd Ecoli-Ciprofloxacin-AMR-Prediction
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data results models
```

## Running the core analysis

```bash
python download_data.py
python select_large_dataset.py
```

Retrieve the selected assembly IDs from NCBI and place the corresponding FASTA files under `data/ncbi_genomes_1000/ncbi_dataset/data/` before feature extraction. The exact genome retrieval procedure still needs documentation.

```bash
python make_features_1000.py
python baseline_1000_ml.py
python relatedness_cv_1000.py
python relatedness_robustness_1000.py
```

Additional scripts cover statistical analysis, feature-size evaluation, tuning, final testing and interpretation. Their exact prerequisites and execution order remain to be verified; the commands above are a provisional core workflow, not a tested end-to-end reproduction guide.

## Limitations

- 4-mer composition is a proxy for genomic similarity, not a validated phylogeny or SNP distance.
- Group definition uses scaling, PCA and clustering on the full feature dataset; this is a retrospective grouping design. Predictive preprocessing and model selection require a separate leakage audit.
- The FASTA reader concatenates contigs, potentially counting artificial junction-spanning 4-mers.
- The balanced sample does not necessarily represent clinical resistance prevalence.
- Independence of the final test set from earlier model selection has not yet been verified. External clinical validation is not established.
- Large datasets and generated results are excluded from version control. This is a research prototype, not a clinical diagnostic tool.

## Author

Anitha Gavali

M.Sc. Bioinformatics
