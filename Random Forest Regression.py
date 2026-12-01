# Modelling
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, train_test_split, KFold, cross_val_score
from sklearn.datasets import fetch_california_housing
from scipy.stats import randint
import pandas as pd

# Tree Visualisation
from sklearn.tree import export_graphviz
from IPython.display import Image

"""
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

sequence_features = []
smiles_features = []
combined features = []

for sequence_features, smiles_features in zip(sequence_features, smiles features):
    combined_features.append(sequence_features + smiles_features)

X_train, X_test, y_train, y_test = train_test_split(combined_features, koff, test_size= 0.10, random_state= 1)

rf = RandomForestRegressor(n_estimators = 100, random_state= 1, n_jobs= -1)
kf = KFold(n_splits=5, shuffle= TRUE, random_state= 1)
scores = cross_val_score(rf, X_train, y_train, cv= kf, scoring = "neg_mean_squared_error")
"""
X, y = fetch_california_housing(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size= 0.10, random_state= 1)

rf = RandomForestRegressor(n_estimators = 100, max_features= 0.3, random_state= 1, n_jobs= -1)
kf = KFold(n_splits= 5, shuffle= True, random_state= 1)
scores = cross_val_score(rf, X_train, y_train, cv= kf, scoring = "neg_mean_squared_error")


mse_scores = -scores

print("Fold MSEs:", mse_scores)
print("Mean MSE:", mse_scores.mean())

rf.fit(X_train, y_train)
predictions = rf.predict(X_test)

from sklearn.metrics import r2_score

r2 = r2_score(y_test, predictions)

print(r2)

print(scores)
print(scores.mean())
print(scores.std())

param_grid = {
    "n_estimators": [100, 300, 500],
    "max_depth": [10, 20, None],
    "min_samples_leaf": [1, 2, 5]
}

grid = GridSearchCV(
    RandomForestRegressor(random_state=1),
    param_grid,
    cv= kf,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train, y_train)

print(grid.best_params_)
print(grid.best_score_)