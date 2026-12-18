import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

import protpy as pp

import torch
from transformers import AutoTokenizer, AutoModel

device = "cuda" if torch.cuda.is_available() else "cpu"

chem_tokenizer = AutoTokenizer.from_pretrained("DeepChem/ChemBERTa-77M-MTR")
chem_model = AutoModel.from_pretrained("DeepChem/ChemBERTa-77M-MTR").to(device)

esm_tokenizer = AutoTokenizer.from_pretrained("facebook/esm2_t6_8M_UR50D")
esm_model = AutoModel.from_pretrained("facebook/esm2_t6_8M_UR50D").to(device)

#Define how your fingerprints looks, radius=2 for ECFP4, radius=3 for ECFP6
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)

def create_fingerpint_ligand(smiles):
    """Generate a count-based Morgan fingerprint for a given SMILES string.

    Converts a SMILES representation into an RDKit molecule object and computes
    its count-based Morgan fingerprint as a NumPy array using a pre-configured
    fingerprint generator (`fpgen`).

    Parameters
    ----------
    smiles : str
        The SMILES representation of the ligand/molecule.

    Returns
    -------
    np.ndarray
        A 1D NumPy array containing the substructure counts of the Morgan
        fingerprint.
    """

    molecule = Chem.MolFromSmiles(smiles)

    fingerPrint = fpgen.GetCountFingerprintAsNumPy(molecule)
    return fingerPrint

def create_CTD_amino_sequence(sequence):
    """Compute Composition, Transition, and Distribution (CTD) descriptors for a protein sequence.

    Calculates the CTD physicochemical property descriptors for a given amino
    acid sequence and flattens the resulting structure into a 1D NumPy feature
    vector.

    Parameters
    ----------
    sequence : str
        The amino acid sequence in single-letter code format (e.g., 'ACDEFGHIK').

    Returns
    -------
    np.ndarray
        A 1D NumPy array containing the flattened CTD feature vector.
    """

    ctd_information = pp.ctd(sequence)
    feature_vector = ctd_information.to_numpy().flatten()
    return feature_vector

def create_chemberta_features(smiles):
    """Extract a ChemBERTa embedding vector for a given SMILES string.

    Tokenizes the input SMILES string, runs a forward pass through a
    pre-trained ChemBERTa model without gradient tracking, and applies mean
    pooling across the sequence length to produce a fixed-size feature vector.

    Parameters
    ----------
    smiles : str
        The SMILES representation of the molecule. Sequences longer than 512
        tokens will be truncated.

    Returns
    -------
    np.ndarray
        A 1D NumPy array of shape `(384,)` containing the mean-pooled
        ChemBERTa embeddings.
    """

    inputs = chem_tokenizer(smiles, truncation=True, max_length=512, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = chem_model(**inputs)
        
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

def create_esm2_features(sequence):
    """Extract an ESM-2 protein embedding vector for a given amino acid sequence.

    Tokenizes the input protein sequence, performs a forward pass through a
    pre-trained ESM-2 model without gradient tracking, and applies mean pooling
    across the sequence length to produce a fixed-size feature vector.

    Parameters
    ----------
    sequence : str
        The amino acid sequence in single-letter code format (e.g., 'ACDEFGHIK').
        Sequences exceeding the model's maximum context length will be truncated.

    Returns
    -------
    np.ndarray
        A 1D NumPy array of shape `(embedding_dim,)` containing the mean-pooled
        ESM-2 embeddings (e.g., 320 for `esm2_t6_8M`).
    """

    inputs = esm_tokenizer(sequence, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = esm_model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

def create_smiles_amino_lists(dataFile):
    df = pd.read_csv(dataFile) 
    smiles_list = df['smiles'].tolist() 
    amino_list =  df['sequence'].tolist()

    return smiles_list, amino_list


def add_features_to_file(dataFile, outputFile):
    """Compute molecular and protein features and save the enriched dataset to Parquet.

    Reads a CSV dataset containing SMILES strings and amino acid sequences,
    generates individual feature vectors (Morgan fingerprints, CTD descriptors,
    ChemBERTa embeddings, and ESM-2 embeddings) as well as their pairwise
    concatenations, appends them as new columns, and exports the resulting
    DataFrame to a Parquet file.

    Parameters
    ----------
    dataFile : str or pathlib.Path
        Path to the input CSV file. Must contain `'smiles'` and `'sequence'`
        columns.
    outputFile : str or pathlib.Path
        Destination path where the resulting Parquet file will be saved.

    Returns
    -------
    None

    Notes
    -----
    The following feature columns are added to the output DataFrame:
    - `morgan`: Count-based Morgan fingerprint for the ligand.
    - `ctd`: Composition, Transition, and Distribution descriptors for the protein.
    - `chemberta`: Pre-trained ChemBERTa embedding vector for the ligand.
    - `esm2`: Pre-trained ESM-2 embedding vector for the protein.
    - `morgan_ctd`, `morgan_esm2`, `chemberta_ctd`, `chemberta_esm2`: Pairwise
      concatenations of the ligand and protein feature vectors.
    """

    smiles_list = create_smiles_amino_lists(dataFile)[0]
    amino_list =  create_smiles_amino_lists(dataFile)[1]
    
    morgan_list = []
    ctd_list = []
    chemberta_list = []
    esm2_list = []

    morgan_ctd_list = []
    morgan_esm2_list = []
    chemberta_ctd_list = []
    chemberta_esm2_list = []

    for smile, amino in zip(smiles_list, amino_list):
        
        #Feature lists
        morgan = create_fingerpint_ligand(smile)
        ctd = create_CTD_amino_sequence(amino)
        chemberta = create_chemberta_features(smile)
        esm2 = create_esm2_features(amino)

        #Concatenate feature combinations
        morgan_ctd = np.concatenate([morgan, ctd])
        morgan_esm2 = np.concatenate([morgan, esm2])
        chemberta_ctd = np.concatenate([chemberta, ctd])
        chemberta_esm2 = np.concatenate([chemberta, esm2])

        #Append to total list
        morgan_list.append(list(morgan))
        ctd_list.append(list(ctd))
        chemberta_list.append(list(chemberta))
        esm2_list.append(list(esm2))

        morgan_ctd_list.append(list(morgan_ctd))
        morgan_esm2_list.append(list(morgan_esm2))
        chemberta_ctd_list.append(list(chemberta_ctd))
        chemberta_esm2_list.append(list(chemberta_esm2))

    # Put all the lists in a new column in the dataframe
    df['morgan'] = morgan_list
    df['ctd'] = ctd_list
    df['chemberta'] = chemberta_list
    df['esm2'] = esm2_list

    df['morgan_ctd'] = morgan_ctd_list
    df['morgan_esm2'] = morgan_esm2_list
    df['chemberta_ctd'] = chemberta_ctd_list
    df['chemberta_esm2'] = chemberta_esm2_list

    df.to_parquet(outputFile)

if __name__ == "__main__":
    file = "./data/processed/koff_data_clean.csv"
    add_features_to_file(file, 'featuresData.parquet')