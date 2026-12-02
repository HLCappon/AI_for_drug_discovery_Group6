# Modelling
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from scipy.stats import randint
import pandas as pd

from feature_extraction import X,Y 


X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size= 0.10, random_state= 1)

Random_forest = RandomForestRegressor(n_estimators = 100, random_state= 1, n_jobs= -1)
Cross_validator = KFold(n_splits=5, shuffle= TRUE, random_state= 1)
scores = cross_val_score(Random_forest, X_train, Y_train, cv= Cross_validator, scoring = "neg_mean_squared_error")

Radom_forest.fit(X_train, Y_train)
predictions = rf.predict(X_test)

r2 = r2_score(Y_test, predictions)

print(r2)
