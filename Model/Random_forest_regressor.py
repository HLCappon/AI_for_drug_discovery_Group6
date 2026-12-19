import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from extracting_new_data_parquet import X,Y
from model_gridsearch import train_test_split, clusters
from clustering import get_cluster_labels


def Random_forest_predictor(iterations, clusters, max_depth, min_samples_leaf, max_features,):
    """Splits data, fits the model, predicts the outcome and returns the relevant values

    
    
    rmse_list, r2_list, values = [], [], []
    for j in range(iterations):   
        train_idx, test_idx = (train_test_split(j, get_cluster_labels(clusters)))[0], (train_test_split(j, get_cluster_labels(clusters)))[1]

        model = RandomForestRegressor(max_depth= max_depth, min_samples_leaf= min_samples_leaf, max_features= max_features, random_state = j, min_samples_split= 2, n_estimators= 100, n_jobs= -3)

        model.fit(X[train_idx], Y[train_idx])

        optimal_model = model

        prediction = optimal_model.predict(X[test_idx])
    
        rmse = np.sqrt(mean_squared_error(Y[test_idx], prediction))
        r2 = r2_score(Y[test_idx], prediction)

        rmse_list.append(rmse)
        r2_list.append(r2)

        values.append((np.average(rmse_list), np.std(rmse_list), sum(r2_list)/len(r2_list), np.std(r2_list)))

    return values

print(Random_forest_predictor(10, clusters, max_depth= None, min_samples_leaf= 1, max_features= 0.3)
