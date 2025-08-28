
from dataclasses import dataclass
from typing import Literal
import pandas as pd
from tree.utils import *


@dataclass
class DecisionTree:
    criterion: Literal["information_gain", "gini_index"]
    max_depth: int

    def __init__(self, criterion, max_depth=5):
        self.criterion = criterion
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """
        Function to train and construct the decision tree
        """
        task_type = 'regression' if check_ifreal(y) else 'classification'
        
        # --- KEY MODIFICATION ---
        # Map the public-facing criterion name to the internal implementation name.
        if self.criterion == "information_gain":
            build_criterion = "entropy"
        elif self.criterion == "gini_index":
            build_criterion = "gini"
        else:
            # Fallback for any other case
            build_criterion = self.criterion

        # For regression tasks, the only valid criterion is variance reduction (MSE).
        if task_type == 'regression':
            build_criterion = 'mse'
        
        # Start the recursive tree building process with the correct criterion.
        self.tree = self._grow_tree(X, y, build_criterion, depth=0)

    def _grow_tree(self, X: pd.DataFrame, y: pd.Series, criterion: str, depth: int):
        """
        Recursive helper function to build the tree.
        """
        if check_ifreal(y): # Regression
             leaf_value = y.mean()
        else: # Classification
             leaf_value = y.mode()[0]

        # Stopping conditions
        if (depth >= self.max_depth or
                y.nunique() == 1 or
                len(X.columns) == 0 or
                len(y) < 2):
            return leaf_value

        features = list(X.columns)
        
        best_feature, best_split_point = opt_split_attribute(X, y, criterion, features)

        if best_feature is None:
            return leaf_value

        node = {"feature": best_feature, "split_point": best_split_point, "branches": {}}
        
        branches = split_data(X, y, best_feature, best_split_point)
        
        for branch_value, (X_sub, y_sub) in branches.items():
            if X_sub.empty:
                node["branches"][branch_value] = leaf_value
            else:
                node["branches"][branch_value] = self._grow_tree(X_sub, y_sub, criterion, depth + 1)
        
        return node

    def _traverse_tree(self, row: pd.Series, node: dict):
        """Recursively traverses the tree to find a prediction for a single row."""
        if not isinstance(node, dict):
            return node
        
        feature = node["feature"]
        value = row[feature]
        
        if node["split_point"] is not None:  # Real-valued split
            branch_key = f"<= {node['split_point']:.2f}" if value <= node["split_point"] else f"> {node['split_point']:.2f}"
        else:  # Discrete split
            branch_key = value
        
        if branch_key not in node["branches"]:
            first_branch = list(node["branches"].values())[0]
            return self._traverse_tree(row, first_branch)

        return self._traverse_tree(row, node["branches"][branch_key])

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """Runs the decision tree on test inputs."""
        if self.tree is None:
            raise RuntimeError("The tree has not been fitted yet. Call fit() first.")
        return X.apply(self._traverse_tree, axis=1, node=self.tree)

    def _plot_tree(self, node, indent="", is_last=True):

        # Determine the connector for the current line
        connector = "└── " if is_last else "├── "

        # Base case: if the node is a leaf, print its prediction
        if not isinstance(node, dict):
            # For floats, format to 4 decimal places for readability
            if isinstance(node, float):
                print(f"{indent}{connector}Predict: {node:.4f}")
            else:
                print(f"{indent}{connector}Predict: {node}")
            return

        feature = node['feature']
        if node['split_point'] is not None:
            # Logic for real-valued (continuous) features
            print(f"{indent}{connector}?({feature} <= {node['split_point']:.2f})")
            
            # Get the branches (guaranteed to be 'Y' and 'N' in a specific order)
            yes_branch_key = f"<= {node['split_point']:.2f}"
            no_branch_key = f"> {node['split_point']:.2f}"
            
            # Plot the 'Yes' branch
            print(f"{indent}    ├── Y:")
            self._plot_tree(node['branches'][yes_branch_key], indent + "    │   ")
            
            # Plot the 'No' branch
            print(f"{indent}    └── N:")
            self._plot_tree(node['branches'][no_branch_key], indent + "        ")

        else:
            # Logic for discrete (categorical) features
            print(f"{indent}{connector}?({feature})")
            
            branches = list(node['branches'].items())
            for i, (value, subtree) in enumerate(branches):
                is_branch_last = (i == len(branches) - 1)
                # Corrected recursive call: pass the subtree directly
                self._plot_tree(subtree, indent + ("    " if is_last else "│   "), is_last=is_branch_last)


    def plot(self) -> None:

        if self.tree is None:
            print("Tree has not been fitted.")
        else:
            self._plot_tree(self.tree)
