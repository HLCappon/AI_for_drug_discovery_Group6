import pandas as pd
import numpy as np

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

import protpy as pp

#Define how your fingerprints looks, radius=2 for ECFP4, radius=3 for ECFP6
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)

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

def concatenate_ligand_protein(dataFile):
    """Give a cleaned up dataset"""

    df = pd.read_csv(dataFile) 

    smiles_list = df['smiles'].tolist()
    amino_list =  df['sequence'].tolist()

    X = []
    Y = df['pkoff'].to_numpy()

    for smile, amino in zip(smiles_list, amino_list):
        smile_features = create_fingerpint_ligand(smile)
        amino_features = create_CTD_amino_sequence(amino)
        
        total_feature_vector = np.concatenate([smile_features, amino_features])
        X.append(total_feature_vector)

    return np.array(X), Y

file = "C:/Users/20234152/OneDrive - TU Eindhoven/Documents/Computational biology/AI_for_drug_discovery_Group6/koff_data.csv"
X, Y = concatenate_ligand_protein(file)