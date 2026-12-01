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

def add_features_to_csv(dataFile, outputFile):
    """Give a cleaned up dataset"""

    df = pd.read_csv(dataFile) 

    smiles_list = df['smiles'].tolist()
    amino_list =  df['sequence'].tolist()

    smile_features_list = []
    amino_features_list = []
    combined_features_list = []

    for smile, amino in zip(smiles_list, amino_list):
        smile_features = create_fingerpint_ligand(smile)
        amino_features = create_CTD_amino_sequence(amino)

        total_feature_vector = np.concatenate([smile_features, amino_features])
        
        smile_features_list.append(smile_features)
        amino_features_list.append(amino_features)
        combined_features_list.append(total_feature_vector)

    df['smile_features'] = smile_features_list
    df['amino_features'] = amino_features_list
    df['combined_features'] = combined_features_list

    df.to_csv(outputFile, index=False)

def read_features_from_csv(dataFile):

    df = pd.read_csv(dataFile)

    X = df['combined_features'].to_numpy()
    Y = df['pkoff'].to_numpy()

    return X, Y

file = "AI_for_drug_discovery_Group6/koff_data.csv"

add_features_to_csv(file, 'newData.csv')
