import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import *
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, KFold


np.random.seed(42)

# Generate the dataset 
X, y = make_classification(
    n_features=2, 
    n_redundant=0, 
    n_informative=2, 
    random_state=1, 
    n_clusters_per_class=2, 
    class_sep=0.5
)

# to dataframe
X = pd.DataFrame(X, columns=['Feature_1', 'Feature_2'])
y = pd.Series(y, name='Target')

# For plotting the initial data
print("Visualizing the generated dataset:")
plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y)
plt.title("Generated Classification Data")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()



# a) 70/30 Split, Training, and Evaluation
print("\n--- Part (a): Single Train-Test Split Evaluation ---")

# Split data into 70% training and 30% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Initialize and train the Decision Tree
# Using a default max_depth of 5 for this part
tree = DecisionTree(criterion='information_gain', max_depth=5)
tree.fit(X_train, y_train)

# Make predictions on the test set
y_hat = tree.predict(X_test)

# Calculate and display metrics
acc = accuracy(y_hat, y_test)
print(f"Accuracy on test set: {acc:.4f}")

unique_classes = sorted(y.unique())
for cls in unique_classes:
    # Calculate precision and recall for each class
    prec = precision(y_hat, y_test, cls)
    rec = recall(y_hat, y_test, cls)
    print(f"Class {cls}:")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall: {rec:.4f}")



# b) 5-Fold Nested Cross-Validation for Optimal Depth
print("\n--- Part (b): 5-Fold Nested Cross-Validation ---")

# Define the hyperparameter grid for max_depth
hyperparameter_grid = {'max_depth': list(range(2, 10))}

# Outer cross-validation for model evaluation (K=5)
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)
# Inner cross-validation for hyperparameter tuning (J=5)
inner_cv = KFold(n_splits=5, shuffle=True, random_state=42)

outer_scores = []
optimal_depths = []

# Outer loop
for i, (train_idx, test_idx) in enumerate(outer_cv.split(X, y)):
    print(f"\nOuter Fold {i+1}/5:")
    X_outer_train, X_outer_test = X.iloc[train_idx], X.iloc[test_idx]
    y_outer_train, y_outer_test = y.iloc[train_idx], y.iloc[test_idx]

    best_hyperparam = None
    best_score = -1

    # Inner loop for finding the best max_depth
    for depth in hyperparameter_grid['max_depth']:
        inner_fold_scores = []
        for inner_train_idx, inner_val_idx in inner_cv.split(X_outer_train, y_outer_train):
            X_inner_train, X_inner_val = X_outer_train.iloc[inner_train_idx], X_outer_train.iloc[inner_val_idx]
            y_inner_train, y_inner_val = y_outer_train.iloc[inner_train_idx], y_outer_train.iloc[inner_val_idx]
            
            # Train the model on the inner fold
            dt = DecisionTree(criterion='information_gain', max_depth=depth)
            dt.fit(X_inner_train, y_inner_train)
            
            # Evaluate on the inner validation set
            y_inner_hat = dt.predict(X_inner_val)
            score = accuracy(y_inner_hat, y_inner_val)
            inner_fold_scores.append(score)
        
        # Average accuracy for the current depth
        average_score = np.mean(inner_fold_scores)
        
        # If this depth is the best so far, save it
        if average_score > best_score:
            best_score = average_score
            best_hyperparam = depth

    print(f"  Best depth found in inner loop: {best_hyperparam} (with avg. accuracy: {best_score:.4f})")
    optimal_depths.append(best_hyperparam)

    # Train the final model for this outer fold on all its training data using the best depth
    final_model = DecisionTree(criterion='information_gain', max_depth=best_hyperparam)
    final_model.fit(X_outer_train, y_outer_train)
    
    # Evaluate on the outer test fold
    y_outer_hat = final_model.predict(X_outer_test)
    outer_fold_score = accuracy(y_outer_hat, y_outer_test)
    print(f"  Score on outer test fold: {outer_fold_score:.4f}")
    outer_scores.append(outer_fold_score)


# Final Results
mean_performance = np.mean(outer_scores)
std_performance = np.std(outer_scores)
# Find the most frequently chosen depth as the optimal one
optimum_depth = max(set(optimal_depths), key=optimal_depths.count)

print("\n--- Nested Cross-Validation Final Results ---")
print(f"The optimum depth for the tree is: {optimum_depth}")
print(f"Mean model accuracy from outer folds: {mean_performance:.4f}")
print(f"Standard deviation of model accuracy: {std_performance:.4f}")