import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import *
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
np.random.seed(42)

# 1. Reading the data
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data'
data = pd.read_csv(url, delim_whitespace=True, header=None,
                 names=["mpg", "cylinders", "displacement", "horsepower", "weight",
                        "acceleration", "model year", "origin", "car name"])

print("Initial data shape:", data.shape)
print("Data types before cleaning:\n", data.dtypes)



data['horsepower'] = data['horsepower'].replace('?', np.nan)
data.dropna(inplace=True)
data['horsepower'] = data['horsepower'].astype(float)


data.drop('car name', axis=1, inplace=True)


data = pd.get_dummies(data, columns=['origin', 'cylinders'], drop_first=True)

print("\nCleaned data shape:", data.shape)
print("Data types after cleaning:\n", data.dtypes)



# 2. Data Preparation and Splitting

# Target
X = data.drop('mpg', axis=1)
y = data['mpg']

# Split the data into 80% for training and 20% for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# a) Usage of Custom Decision Tree
print("\n--- Part (a): Evaluating Custom Decision Tree ---")

# For regression, the criterion will be variance reduction.
# We'll use a max_depth of 8 for a reasonably complex model.

my_tree = DecisionTree(criterion='information_gain', max_depth=8)
my_tree.fit(X_train, y_train)

# Make predictions on the test set
y_hat_my_tree = my_tree.predict(X_test)

# Calculate performance metrics
rmse_my_tree = rmse(y_hat_my_tree, y_test)
mae_my_tree = mae(y_hat_my_tree, y_test)

print(f"our Tree - RMSE: {rmse_my_tree:.4f}")
print(f"our Tree - MAE:  {mae_my_tree:.4f}")



# b) Comparison with Scikit-Learn's Decision Tree
print("\n--- Part (b): Comparing with Scikit-Learn's Decision Tree ---")

sklearn_tree = DecisionTreeRegressor(max_depth=8, random_state=42)
sklearn_tree.fit(X_train, y_train)

y_hat_sklearn = pd.Series(sklearn_tree.predict(X_test), index=y_test.index)

rmse_sklearn = rmse(y_hat_sklearn, y_test)
mae_sklearn = mae(y_hat_sklearn, y_test)

print(f"Scikit-Learn Tree - RMSE: {rmse_sklearn:.4f}")
print(f"Scikit-Learn Tree - MAE:  {mae_sklearn:.4f}")


# Final Comparison Summary
print("\n--- Performance Comparison Summary ---")
print(f"                            RMSE      MAE")
print(f"---------------------------------------------")
print(f"Custom Decision Tree:  {rmse_my_tree:<9.4f} {mae_my_tree:<9.4f}")
print(f"Scikit-Learn's Tree:      {rmse_sklearn:<9.4f} {mae_sklearn:<9.4f}")

if rmse_my_tree < rmse_sklearn:
    print("\nConclusion: custom tree performed slightly better.")
else:
    print("\nConclusion: The scikit-learn tree performed slightly better.")
