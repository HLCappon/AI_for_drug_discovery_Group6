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
    """Return the fingerprint for a given SMILES string"""

    molecule = Chem.MolFromSmiles(smiles)

    #Count based Morgan Fingerprint
    fingerPrint = fpgen.GetCountFingerprintAsNumPy(molecule)
    return fingerPrint

def create_CTD_amino_sequence(sequence):
    ctd_information = pp.ctd(sequence)
    feature_vector = ctd_information.to_numpy().flatten()
    return feature_vector

def create_chemberta_features(smiles):
    """Zet één SMILES-string om naar een 1D NumPy-array (384 waarden)."""
    inputs = chem_tokenizer(smiles, truncation=True, max_length=512, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = chem_model(**inputs)
        
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

def create_esm2_features(sequence):
    inputs = esm_tokenizer(sequence, truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = esm_model(**inputs)
    return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

def add_features_to_file(dataFile, outputFile):
    """Give a cleaned up dataset"""

    df = pd.read_csv(dataFile) 

    smiles_list = df['smiles'].tolist()
    amino_list =  df['sequence'].tolist()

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

    # Zet alle lijsten als nieuwe kolommen in de tabel
    df['morgan'] = morgan_list
    df['ctd'] = ctd_list
    df['chemberta'] = chemberta_list
    df['esm2'] = esm2_list

    df['morgan_ctd'] = morgan_ctd_list
    df['morgan_esm2'] = morgan_esm2_list
    df['chemberta_ctd'] = chemberta_ctd_list
    df['chemberta_esm2'] = chemberta_esm2_list

    df.to_pickle(outputFile)

#Voorbeeld
#file = "koff_data.csv"
#add_features_to_file(file, 'newData.pkl')

# Laad alleen de benodigde kolommen uit het Parquet-bestand
#df = pd.read_parquet("newData.parquet", columns=["chemberta_ctd", "pkoff"])

# Kies welke feature-combinatie je wilt gebruiken voor je model
#X = np.vstack(df["chemberta_ctd"].values)
#Y = df["pkoff"].values

# 1. Inladen .pkl to .parquet (not important)
#df = pd.read_pickle("newData.pkl")

# 2. Opslaan als Parquet (vereist 'pyarrow' of 'fastparquet')
#df.to_parquet("newData.parquet", engine="pyarrow", compression="zstd", index=False)

# 3. Controleer of alles identiek terugkomt
#df_check = pd.read_parquet("newData.parquet")
#print("Gelijk aantal rijen en kolommen:", df.shape == df_check.shape)
