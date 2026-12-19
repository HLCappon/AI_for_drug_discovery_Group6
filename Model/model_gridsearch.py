import numpy as np
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from extracting_new_data_parquet import X,Y #Imports the features (X) of both ligands and porteins, and the associated -log(k_off) values (Y). 
                                            #Whether the features in X are Morgan or Chemberta and CTD or ESM2 
                                            #is determinded in the extracting_new_data_parquet file

from binary_fingerprints import smiles_list
from clustering import butina_clustering, get_cluster_labels

def train_test_split(random_state, groups):
    """Splits the data 80/20

    Splits the data based on their groups, which are acquired useing Butina clustering.
    Return the training and test indices, that can be used for model fitting and testing.
    """
  
    Group_Shuffle_Split = GroupShuffleSplit(n_splits= 1, test_size= 0.2, random_state= random_state)
    train_idx, test_idx = next(Group_Shuffle_Split.split(X= smiles_list, groups= groups))

    return train_idx, test_idx

def get_crossvalidator(train_idx):
    """Creates a Five-fold crossvalidator

    This function takes all the training indices to make a Five-fold crossvalidation. The five fold created
    are all split using Butina clustering."""
  
    train_folds = np.asarray((get_cluster_labels(clusters))[train_idx]) #Cluster number of every training ligand. GroupKFold uses this to make sure clusters do not get spread over multiple sets
    Group_KFold = GroupKFold(n_splits= 5)   
    crossvalidator = list(Group_KFold.split(X= X[train_idx], y= Y[train_idx], groups= train_folds))

    return crossvalidator


clusters = butina_clustering(smiles_list, 0.65)

if __name__ == "__main__":
    """
    The main part consists of four steps:
    1. Butina clustering groups similar ligands (with a distance threshold of 0.65)
    2. Train/Test split of 0.80, 0.20 with complete clusters going to one or the other, to keep similar ligands split.
    3. Cross_validation is used for Gridsearch, again for every cluster
    4. The best parameters are returned
    """

    best_params, best_score, rmse_list, r2_list, values = [], [], [], [], []

    train_idx, test_idx = (train_test_split(1, get_cluster_labels(clusters)))[0], (train_test_split(1, get_cluster_labels(clusters)))[1]
    
    model = RandomForestRegressor(random_state = 1, min_samples_split= 2, n_estimators= 100, n_jobs= -3)
        
    Gridsearch = GridSearchCV(estimator= model, 
                              param_grid= {'max_depth': [30, 40, None], 'max_features': [0.2, 0.3, 0.4], 'min_samples_leaf': [1,2]},  
                              cv= get_crossvalidator(train_idx), 
                              n_jobs = 1, 
                              scoring= {'neg_root_mean_squared_error': 'neg_root_mean_squared_error', 'r2': 'r2'}, 
                              refit='neg_root_mean_squared_error', 
                              verbose= 3)
        
    Gridsearch.fit(X[train_idx], Y[train_idx])
    
    best_params.append(Gridsearch.best_params_)
    best_score.append(Gridsearch.best_score_)
    
    print(best_params, best_score)

   


