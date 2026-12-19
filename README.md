# CBL 8BE090 - AI for Drug Discovery

Predicting how quickly ligands dissociate from their protein targets (the dissociation rate constant, $k_{off}$).

## The project

Drug discovery involves identifying compounds that interact with biological targets, such as proteins. For
a very long time, drug-target interactions have largely been evaluated based on the binding affinity, which
describes how strongly a drug binds to its target. This approach has often emphasized the structural
complementarity between the drug and its binding site. However, binding affinity does not fully describe
the dynamic nature of drug-target interactions. Previous research has put another view forth, which is the
importance of drug-target residence time. The residence time describes how long a drug stays bound to its
target.

An important parameter for determining the residence time is the dissociation rate constant kof f . This
describes how quickly a drug dissociates from its target. The average residence time can be calculated as
the inverse of the dissociation rate constant: $\tau = 1/k_{off}$ . Therefore, understanding and predicting kof f may
provide valuable insights into the residence time

## Data
The original dataset contains 5,605 rows. Each row is a reported $k_{off}$ value for one ligand (SMILES) and one protein (amino-acid sequence). The data covers 300 unique protein sequences in 7 target classes. The dataset can be found [here](./data/raw/koff_data_raw.csv).

### Data dictionary

| Column | Type | Unit | Description |
|--------|------|------|-------------|
| `seq_id` | string | – | Identifier of a unique protein sequence (`SEQ_0001`, …). A single target can have several `seq_id`s, for example for different constructs or mutants. |
| `target_name` | string | – | Name of the protein target, as reported in the source data (for example `MAPK1`, `HCV NS3/4A`). |
| `uniprot_id` | string | – | UniProt accession of the target. Empty if not available. |
| `target_class` | string | – | Target class: `Kinases`, `Enzymes`, `GPCRs`, `Chaperones`, `Viral Proteins`, `Gene Regulators` or `Others`. |
| `sequence` | string | – | Amino-acid sequence of the protein (one-letter codes, uppercase). |
| `smiles` | string | – | Structure of the ligand as a SMILES string. All SMILES can be parsed by RDKit, but they are **not canonical**. |
| `stereo_defined` | bool | – | `True` if the SMILES contains stereochemistry (assigned chiral centres or double-bond stereo), as determined with RDKit. |
| `pkoff` | float | – | **Prediction target.** $\mathrm{p}k_{off} = -\log_{10}(k_{off})$, with $k_{off}$ in s⁻¹. Higher pkoff means slower dissociation and a longer residence time. |
| `koff` | float | s⁻¹ | Dissociation rate constant, calculated as $k_{off} = 10^{-\mathrm{p}k_{off}}$. |
| `assay_method` | string | – | Experimental method, mapped onto a few labels: `SPR`, `BLI`, `stopped-flow`, `enzyme kinetics`, `radioligand`, `fluorescence`, `ITC`, `other`. Empty if not reported. |
| `temperature` | float | °C | Temperature of the measurement. Empty if not reported. |

### Processing and curation
The data has been processed to make the smiles canonical. Double pairs have been removed as well as outliers. Full documentation of the data processing and curation can be found [here](./notebooks/data_curation.ipynb). The curated and processed dataset: [koff_data_clean.csv](./data/processed/koff_data_clean.csv)

### Source and licence

The data comes from the **KinetX** dataset, which is published under the **MIT licence**.
> Li, J., Yang, Y., Gu, S., Wang, S., Liu, B., Liu, H., & Yao, X. (2026). BiCoA-Net: An Interpretable Bidirectional Co-Attention Framework for Predicting Protein-Ligand Binding Kinetics. *Acta Physico-Chimica Sinica*, 100284. https://doi.org/10.1016/j.actphy.2026.100284

### Environment

Use the [installation file (.yml)](environment.yml) to install the correct dependencies.

### Requirements
We recommend Python 3.11 and requires these main packages.

+ [pandas](https://pandas.pydata.org/)
+ [numpy](https://numpy.org/)
+ [pyarrow](https://arrow.apache.org/docs/python/index.html)
+ [RDKit](https://www.rdkit.org/)
+ [scikit-learn](https://scikit-learn.org/)
+ [PyTorch](https://pytorch.org/)
+ [protpy](https://pypi.org/project/protpy/)
+ [transformers](https://huggingface.co/docs/transformers)

## Getting started

### Feature extraction
The [feature extraction script](./feature%20extraction/feature_extraction.py) computes molecular and protein features and save the enriched dataset to Parquet. Reads a CSV dataset containing SMILES strings and amino acid sequences, generates individual feature vectors (Morgan fingerprints, CTD descriptors, ChemBERTa embeddings, and ESM-2 embeddings) as well as their pairwise concatenations, appends them as new columns, and exports the resulting DataFrame to a [Parquet file](./feature%20extraction/featuresData.parquet). To access the needed combination for model training, the [extracting_new_data_parquet] has to be changed by filling in the desired combination.

## $k_{off}$ prediction
### 1. Molecular Clustering & Data Splitting
To prevent data leakage between structurally similar ligands, data splitting is performed based on molecular clusters:
* **Fingerprints & Similarity:** SMILES strings are converted into binary Morgan fingerprints using `RDKit`. Pairwise distances are calculated as `1 - Tanimoto similarity`.
* **Clustering:** Ligands are grouped using `RDKit`'s Butina clustering algorithm. The grouping threshold is controlled by the `cluster_constant` parameter (range `0.0` to `1.0`, where `0.0` requires identical molecules and `1.0` groups all molecules together). The cluster_constant is set to 0.65.
* **Train/Test Split:** The dataset is split into **80% training** and **20% test** sets, keeping intact clusters together.
* **Cross-Validation:** Within the training set, a 5-fold `GroupKFold` (`scikit-learn`) is applied for validation.

### 2. Model Training & Hyperparameter Tuning
A Random Forest regressor (`scikit-learn`) is trained using the following configuration:

* **Base Parameters:**
  * `random_state`: 1
  * `n_estimators`: 100
  * `min_samples_split`: 2
  * `n_jobs`: -3
* **Grid Search:** Hyperparameters are tuned using `GridSearchCV` optimizing for **RMSE**:
  * `max_depth`: `[30, 40, None]`
  * `max_features`: `[0.2, 0.3, 0.4]`
  * `min_samples_leaf`: `[1,2]`

### 3. Evaluation
Model performance is evaluated on the test set using **RMSE** and **$R^2$** (`scikit-learn`), reporting the mean and standard deviation across 10 repetitions of a random forest with the optimized parameters. 

