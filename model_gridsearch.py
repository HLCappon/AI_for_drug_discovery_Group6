import numpy as np
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from feature_extraction import create_smiles_amino_lists, create_fingerpint_ligand
from extracting_new_data_parquet import X,Y

file = "koff_data_clean.csv"
smiles_list = create_smiles_amino_lists(file)[0]

def binary_fingerprint_generator(smiles):
    """Turns smiles into binary fingerprints (where a molecule feature is either 0 or 1)"""
    binary_fingerprint_list = []
    for smile in smiles:
        fingerprint = create_fingerpint_ligand(smile)
        binary_fingerprint = DataStructs.CreateFromBitString(''.join(map(str, (fingerprint > 0).astype(int))))
        binary_fingerprint_list.append(binary_fingerprint)

    return binary_fingerprint_list

def butina_clustering(smiles, cluster_constant):
    """Makes clusters of molecules that have a distance lower than the cluster constant and a similarity of (1 - cluster constant)"""
    distances = []
    binary_fingerprint_list = binary_fingerprint_generator(smiles)
    for i in range(1, len(binary_fingerprint_list)):
        similarities = DataStructs.BulkTanimotoSimilarity(binary_fingerprint_list[i], binary_fingerprint_list[:i])
        distances.extend([1 - sim for sim in similarities])

    clusters = Butina.ClusterData(distances, len(binary_fingerprint_list), cluster_constant, isDistData=True)

    return(clusters)

def get_cluster_labels(splits):
    """Labels the clusters"""
    cluster_labels = np.full(len(smiles_list), -1)
    for cluster_id, cluster in enumerate(splits):
        for idx in cluster:
            cluster_labels[idx] = cluster_id

    return cluster_labels


def cluster_splitting(i):
    cluster_constant = i*0.10 + 0.10
    clusters = butina_clustering(smiles_list, cluster_constant)

    return clusters

best_params = []
best_score = []

if __name__ == "__main__":
    for i in range(1):
        labels = cluster_splitting(i)
        Group_Shuffle_Split = GroupShuffleSplit(n_splits= 1, test_size= 0.2, random_state= 1)
        train_idx, test_idx = next(Group_Shuffle_Split.split(X= smiles_list, groups= get_cluster_labels(labels)))


        train_folds = np.asarray((get_cluster_labels(labels))[train_idx])


        Group_KFold = GroupKFold(n_splits= 5)   
        crossvalidator = list(Group_KFold.split(X= X[train_idx], y= Y[train_idx], groups= train_folds))

    
        model = RandomForestRegressor(random_state = 1, min_samples_leaf= 2, min_samples_split= 2, n_jobs= 8)

        Gridsearch = GridSearchCV(estimator= model, param_grid= {'n_estimators':[4, 400],'max_features':[0.2, 0.01]}, cv= crossvalidator, n_jobs = 1, scoring= {'neg_root_mean_squared_error': 'neg_root_mean_squared_error', 'r2': 'r2'}, refit='neg_root_mean_squared_error', verbose= 3)

        Gridsearch.fit(X[train_idx], Y[train_idx])

        best_params.append(Gridsearch.best_params_)
        best_score.append(Gridsearch.best_score_)

        optimal_model = Gridsearch.best_estimator_

        prediction = optimal_model.predict(X[test_idx])

        rmse = np.sqrt(mean_squared_error(Y[test_idx], prediction))
        r2 = r2_score(Y[test_idx], prediction)

        print(rmse)
        print(r2)

    print(best_params)
    print(best_score)
   


