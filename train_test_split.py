import pandas as pd
import numpy as np

A = pd.read_csv('C:/Users/20234152/OneDrive - TU Eindhoven/Documents/Computational biology/AI_for_drug_discovery_Group6/koff_data.csv') 

seq_id, target_name, uniprot_id, target_class, sequence, smiles, stereo_defined, pkoff, koff, assay_method, temperature = [], [], [], [], [], [], [], [], [], [], []
for x in A.values:
    seq_id.append(x[0])
    target_name.append(x[1])
    uniprot_id.append(x[2])
    target_class.append(x[3])
    sequence.append(x[4])
    smiles.append(x[5])
    stereo_defined.append(x[6])
    pkoff.append(x[7])
    koff.append(x[8])
    assay_method.append(x[9])
    temperature.append(x[10])

from sklearn.model_selection import GroupShuffleSplit
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

def get_scaffold(smiles):
    scaffolds = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
        scaffolds.append(scaffold)

    return(scaffolds)

Group_Shuffle_Split = GroupShuffleSplit(n_splits= 1, test_size= 0.1, random_state= 3)
train_idx, test_idx = next(Group_Shuffle_Split.split(X= smiles, groups= get_scaffold(smiles)))