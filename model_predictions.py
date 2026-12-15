import numpy as np
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from extracting_new_data_parquet import X,Y
from model_gridsearch import binary_fingerprint_generator, butina_clustering, get_cluster_labels, file, smiles_list

best_params = []
best_score = []

cluster_constant = 0.3
clusters = butina_clustering(smiles_list, cluster_constant)

Group_Shuffle_Split = GroupShuffleSplit(n_splits= 1, test_size= 0.2, random_state= 1)
train_idx, test_idx = next(Group_Shuffle_Split.split(X= smiles_list, groups= get_cluster_labels(clusters)))


train_folds = np.asarray((get_cluster_labels(clusters))[train_idx])

    
Group_KFold = GroupKFold(n_splits= 5)
crossvalidator = list(Group_KFold.split(X= X[train_idx], y= Y[train_idx], groups= train_folds))

model = RandomForestRegressor(random_state = 1, min_samples_leaf= 2, min_samples_split= 2, n_estimators= 400, max_features = 0.4, n_jobs= 8)


model.fit(X[train_idx], Y[train_idx])

prediction = model.predict(X[test_idx])

rmse = np.sqrt(mean_squared_error(Y[test_idx], prediction))
r2 = r2_score(Y[test_idx], prediction)

print(rmse)
print(r2)

