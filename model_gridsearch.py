import numpy as np
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from feature_extraction import create_smiles_amino_lists, create_fingerpint_ligand
from extracting_new_data_parquet import X,Y #Imports the features (X) of both ligands and porteins, and the associated -log(k_off) values (Y). 
                                            #Whether the features in X are Morgan or Chemberta and CTD or ESM2 
                                            #is determinded in the extracting_new_data_parquet file
import matplotlib.pyplot as plt

file = "koff_data_clean.csv" #Curated dataset without outliers
smiles_list = create_smiles_amino_lists(file)[0] #Extracts a list of smiles from the curated data file for data splitting

def binary_fingerprint_generator(smiles):
    """Turns smiles into binary fingerprints
    
    Converts the Morgan fingerprint of every smile in a binary fingerprint and adds them to a list

    Parameters
    ----------
    smiles: list of str
        The SMILES representation of the ligand/molecule. 

    Returns
    -------
    list
        A list containing the binary fingerprints of all the smiles
        
    """
    binary_fingerprint_list = []

    for smile in smiles:
        fingerprint = create_fingerpint_ligand(smile)
        binary_fingerprint = DataStructs.CreateFromBitString(''.join(map(str, (fingerprint > 0).astype(int))))
        binary_fingerprint_list.append(binary_fingerprint)

    return binary_fingerprint_list

def butina_clustering(smiles, distance_threshold):
    """Makes clusters of molecules

    Computes the similarity between two binary fingerprints using the Tanimoto similtarity. 
    Uses Butina.Clusterdata to make clusters of the data that is similar enough, which is determined
    by the distance threshold. 

    Parameters
    ----------
    smiles: list of str
        The SMILES representation of the ligand/molecule. 

    distance_threshold: float
        A number between 0 and 1

    Returns
    -------
    tuple of tuple of int
        One subtuple for every cluster, with the indexes of the ligands of that cluster.
        The first number in the tuple is the cluster centroid.

    """
    distances = []
    binary_fingerprint_list = binary_fingerprint_generator(smiles)
    for i in range(1, len(binary_fingerprint_list)):
        similarities = DataStructs.BulkTanimotoSimilarity(binary_fingerprint_list[i], binary_fingerprint_list[:i])
        distances.extend([1 - sim for sim in similarities])

    clusters = Butina.ClusterData(distances, len(binary_fingerprint_list), distance_threshold, isDistData=True)

    return(clusters)

def get_cluster_labels(splits):
    """Converts clusters into one cluster label for every single ligand
    
    Uses the global smiles_list to determine the length of the output

    Parameters
    ----------
    splits: tuple of tuples of int
        Output of butina_clustering: the indexes of the ligands of every cluster.

    Returns
    -------
    numpy.ndarray of int
        Array with the same length of smiles_list. The position i gives the number
        of the cluster the ligand with that index belongs to.
    """
    cluster_labels = np.full(len(smiles_list), -1)
    for cluster_id, cluster in enumerate(splits):
        for idx in cluster:
            cluster_labels[idx] = cluster_id

    return cluster_labels


if __name__ == "__main__":
    """
    The main part consists of four steps:
    1. Butina clustering groups similar ligands (with a distance threshold of 0.65)
    2. Train/Test split of 0.80, 0.20 with complete clusters going to one or the other, to keep similar ligands split.
    3. Cross_validation is used for Gridsearch, again for every cluster
    4. The best model is tested on the test set created in step 2
    """

    best_params = []
    best_score = []
    rmse_list = []
    r2_list = []
    values = []
    
    """
    for i in range(1):
        labels = butina_clustering(smiles_list, 0.65)
        sizes = [len(c) for c in labels]
        singletons = 0
        for i in range(len(sizes)):
            if sizes[i] == 1:
                singletons += 1 
        print(singletons)

        plt.figure()
        plt.bar(range(len(sizes)), sizes)
        plt.xlabel("Cluster label")
        plt.ylabel("Number of ligands per cluster")
        plt.title(f"Threshold = {0.65}, Number of clusters = {len(sizes)}")
        plt.show()
    """
    labels = butina_clustering(smiles_list, 0.65)
    for j in range (10):
        print(j)
        Group_Shuffle_Split = GroupShuffleSplit(n_splits= 1, test_size= 0.2, random_state= j)
        train_idx, test_idx = next(Group_Shuffle_Split.split(X= smiles_list, groups= get_cluster_labels(labels)))

        from similarity_analysis import (max_sim_and_knn, similarity_summary,
                                 binned_performance, plot_similarity_analysis)

    
        train_folds = np.asarray((get_cluster_labels(labels))[train_idx]) #Cluster number of every training ligand. GroupKFold uses this to make sure clusters do not get spread over multiple sets


        Group_KFold = GroupKFold(n_splits= 5)   
        crossvalidator = list(Group_KFold.split(X= X[train_idx], y= Y[train_idx], groups= train_folds))

        model = RandomForestRegressor(max_features= 0.4, min_samples_leaf= 1, random_state = j, min_samples_split= 2, n_estimators= 100, n_jobs= -5)
        """
        Gridsearch = GridSearchCV(estimator= model, param_grid= {'max_depth': [40],},  cv= crossvalidator, n_jobs = 1, scoring= {'neg_root_mean_squared_error': 'neg_root_mean_squared_error', 'r2': 'r2'}, refit='neg_root_mean_squared_error', verbose= 3)
        """
        model.fit(X[train_idx], Y[train_idx])

        #best_params.append(Gridsearch.best_params_)
        #best_score.append(Gridsearch.best_score_)

        optimal_model = model

        prediction = optimal_model.predict(X[test_idx])
        """
        fps = binary_fingerprint_generator(smiles_list)          # jouw bestaande functie
        max_sim, knn_pred = max_sim_and_knn(fps, Y, train_idx, test_idx)
        
        print(similarity_summary(max_sim))
        table = binned_performance(Y[test_idx], prediction, max_sim, y_knn=knn_pred)
        print(table.to_string(index=False))
        plot_similarity_analysis(max_sim, table, f"similarity_seed{j}.png")
        """
        rmse = np.sqrt(mean_squared_error(Y[test_idx], prediction))
        r2 = r2_score(Y[test_idx], prediction)

        rmse_list.append(rmse)
        r2_list.append(r2)

    values.append((np.average(rmse_list), np.std(rmse_list), sum(r2_list)/len(r2_list), np.std(r2_list)))
    rmse_list, r2_list = [], []

print(values)
#print(best_params, best_score)

   


