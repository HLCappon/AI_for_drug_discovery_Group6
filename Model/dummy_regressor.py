from sklearn.metrics import mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
from clustering import get_cluster_labels
from model_gridsearch import X,Y, clusters, train_test_split
import numpy as np

rmse_list, r2_list, values = [], [], []
for j in range (10):
    
    train_idx, test_idx = (train_test_split(j, get_cluster_labels(clusters)))[0], (train_test_split(j, get_cluster_labels(clusters)))[1]
    dummy_regressor = DummyRegressor(strategy= "mean").fit(X[train_idx], Y[train_idx])
    prediction = dummy_regressor.predict(X[test_idx])
    rmse = np.sqrt(mean_squared_error(Y[test_idx], prediction))
    r2 = r2_score(Y[test_idx], prediction)

    rmse_list.append(rmse)
    r2_list.append(r2)
    
values.append((np.average(rmse_list), np.std(rmse_list), sum(r2_list)/len(r2_list), np.std(r2_list)))
print(values)