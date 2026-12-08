import pandas as pd
import numpy as np
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
import protpy as pp

from train_test_split import train_idx, test_idx
print(train_idx)

#Define how your fingerprints looks, radius=2 for ECFP4, radius=3 for ECFP6
fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)

def create_fingerpint_ligand(smile):
    """Return the fingerprint for a given smile"""

    molecule = Chem.MolFromSmiles(smile)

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

    Xi = []
    Yi = df['pkoff']
    Yi = Yi.tolist()

    for smile, amino in zip(smiles_list, amino_list):
        smiles_features = create_fingerpint_ligand(smile)
        amino_features = create_CTD_amino_sequence(amino)
        
        total_feature_vector = np.concatenate([smiles_features, amino_features])
        Xi.append(total_feature_vector.tolist())

    return Xi, Yi

file = "C:/Users/20234152/OneDrive - TU Eindhoven/Documents/Computational biology/AI_for_drug_discovery_Group6/koff_data.csv"
Xi, Yi = concatenate_ligand_protein(file)
X_train, X_test, Y_train, Y_test, train_smiles = [], [], [], [], []

for i in range(len(Xi)):
    if i in train_idx:
        X_train.append(Xi[i])
        Y_train.append(Yi[i])

    if i in test_idx:
        X_test.append(Xi[i])
        Y_test.append(Yi[i])

for i in train_idx:
    train_smiles.append(smiles[i])

train_scaffolds = (get_scaffold(train_smiles))

Group_KFold = GroupKFold(n_splits= 5)
folds = []
for train_idx, test_idx in Group_KFold.split(X=train_smiles, groups= train_scaffolds ):
    folds.append(test_idx)

crossvalidator = []

for i in range(len(folds)):
    test_idx = folds[i]

    train_idx = np.concatenate(
        [folds[j] for j in range(len(folds)) if j != i]
    )

    crossvalidator.append((train_idx, test_idx))

from testing_the_new_data_parquet import X,Y
model = RandomForestRegressor(n_jobs= 1)


GridSearch = GridSearchCV(estimator= model, param_grid= {'max_features':[0.1, 0.3, 0.5]}, cv= crossvalidator, scoring="neg_root_mean_squared_error", verbose= 3)

GridSearch.fit(X,Y)
print(GridSearch.best_params_)
print(GridSearch.best_score_)
