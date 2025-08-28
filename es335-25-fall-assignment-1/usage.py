"""
The current code given is for the Assignment 1.
You will be expected to use this to make trees for:
> discrete input, discrete output
> real input, real output
> real input, discrete output
> discrete input, real output
"""

# Print statement  are added to segregate  the otput 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import * 

np.random.seed(42)


# Test case 1: Real Input and Real Output
print("\n" + "="*50)
print("      Test Case 1: Real Input, Real Output")
print("="*50)
N = 30
P = 5
X = pd.DataFrame(np.random.randn(N, P))
y = pd.Series(np.random.randn(N))

for criteria in ["information_gain", "gini_index"]:
    tree = DecisionTree(criterion=criteria, max_depth=5)
    tree.fit(X, y)
    y_hat = tree.predict(X)
    
    
    print(f"\n--- Tree Plot for criterion: {criteria} ---")
    tree.plot()
    
    print("\nCriteria :", criteria)
    print("RMSE: ", rmse(y_hat, y))
    print("MAE: ", mae(y_hat, y))



# Test case 2: Real Input and Discrete Output

print("\n" + "="*50)
print("    Test Case 2: Real Input, Discrete Output")
print("="*50)
N = 30
P = 5
X = pd.DataFrame(np.random.randn(N, P))
y = pd.Series(np.random.randint(P, size=N), dtype="category")

for criteria in ["information_gain", "gini_index"]:
    tree = DecisionTree(criterion=criteria, max_depth=5)
    tree.fit(X, y)
    y_hat = tree.predict(X)

    print(f"\n--- Tree Plot for criterion: {criteria} ---")
    tree.plot()

    print("\nCriteria :", criteria)
    print("Accuracy: ", accuracy(y_hat, y))
    for cls in y.unique():
        print(f"Precision for class {cls}: ", precision(y_hat, y, cls))
        print(f"Recall for class {cls}: ", recall(y_hat, y, cls))



# Test case 3: Discrete Input and Discrete Output

print("\n" + "="*50)
print("   Test Case 3: Discrete Input, Discrete Output")
print("="*50)
N = 30
P = 5
X = pd.DataFrame({i: pd.Series(np.random.randint(P, size=N), dtype="category") for i in range(5)})
y = pd.Series(np.random.randint(P, size=N), dtype="category")

for criteria in ["information_gain", "gini_index"]:
    tree = DecisionTree(criterion=criteria, max_depth=5)
    tree.fit(X, y)
    y_hat = tree.predict(X)
    
    print(f"\n--- Tree Plot for criterion: {criteria} ---")
    tree.plot()
    
    print("\nCriteria :", criteria)
    print("Accuracy: ", accuracy(y_hat, y))
    for cls in y.unique():
        print(f"Precision for class {cls}: ", precision(y_hat, y, cls))
        print(f"Recall for class {cls}: ", recall(y_hat, y, cls))



# Test case 4: Discrete Input and Real Output

print("\n" + "="*50)
print("     Test Case 4: Discrete Input, Real Output")
print("="*50)
N = 30
P = 5
X = pd.DataFrame({i: pd.Series(np.random.randint(P, size=N), dtype="category") for i in range(5)})
y = pd.Series(np.random.randn(N))

for criteria in ["information_gain", "gini_index"]:
    tree = DecisionTree(criterion=criteria, max_depth=5)
    tree.fit(X, y)
    y_hat = tree.predict(X)
    
    print(f"\n--- Tree Plot for criterion: {criteria} ---")
    tree.plot()
    
    print("\nCriteria :", criteria)
    print("RMSE: ", rmse(y_hat, y))
    print("MAE: ", mae(y_hat, y))