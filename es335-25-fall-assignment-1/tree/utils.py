import pandas as pd
import numpy as np

def one_hot_encoding(X: pd.DataFrame) -> pd.DataFrame:
    """
    Function to perform one hot encoding on the input data
    """
    X_encoded = X.copy()
    categorical_cols = X_encoded.select_dtypes(include=['object', 'category']).columns
    X_encoded = pd.get_dummies(X_encoded, columns=categorical_cols, prefix=categorical_cols, drop_first=True)
    return X_encoded

def check_ifreal(y: pd.Series) -> bool:
    """
    Function to check if the given series has real or discrete values
    """
    return y.dtype.kind in ['f', 'c']

def entropy(Y: pd.Series) -> float:
    """
    Function to calculate the entropy.
    """
    if Y.empty:
        return 0.0
        
    probabilities = Y.value_counts() / len(Y)
    
    non_zero_probabilities = probabilities[probabilities > 0]
    
    return -np.sum(non_zero_probabilities * np.log2(non_zero_probabilities))


def gini_index(Y: pd.Series) -> float:
    """
    Function to calculate the gini index
    """
    if Y.empty:
        return 0.0
    probabilities = Y.value_counts() / len(Y)
    return 1 - np.sum(probabilities**2)

def information_gain(Y: pd.Series, attr: pd.Series, criterion: str) -> float:
    """
    Function to calculate information gain (for classification) or variance reduction (for regression).
    """
    if criterion == 'entropy':
        impurity_func = entropy
    elif criterion == 'gini':
        impurity_func = gini_index
    elif criterion == 'mse':
        impurity_func = lambda s: s.var(ddof=0)
    else:
        raise ValueError("Criterion must be 'entropy', 'gini', or 'mse'")

    impurity_parent = impurity_func(Y)
    weighted_impurity_children = 0

    for value, count in attr.value_counts().items():
        subset_Y = Y[attr == value]
        weight = count / len(Y)
        weighted_impurity_children += weight * impurity_func(subset_Y)

    gain = impurity_parent - weighted_impurity_children
    return gain

def opt_split_attribute(X: pd.DataFrame, y: pd.Series, criterion: str, features: list) -> tuple:
    """
    Function to find the optimal attribute and its split point to split upon.
    """
    max_gain = -1
    best_feature = None
    best_split_point = None

    for feature in features:
        attr = X[feature]
        current_gain = 0
        current_split_point = None

        if check_ifreal(attr):
            unique_sorted_values = sorted(attr.unique())
            best_gain_for_feature = -1

            if len(unique_sorted_values) > 1:
                for i in range(len(unique_sorted_values) - 1):
                    split_point = (unique_sorted_values[i] + unique_sorted_values[i + 1]) / 2
                    binary_attr = attr <= split_point
                    gain = information_gain(y, binary_attr, criterion)
                    if gain > best_gain_for_feature:
                        best_gain_for_feature = gain
                        current_split_point = split_point
                current_gain = best_gain_for_feature
            else:
                current_gain = 0
        else:
            current_gain = information_gain(y, attr, criterion)

        if current_gain > max_gain:
            max_gain = current_gain
            best_feature = feature
            best_split_point = current_split_point

    return best_feature, best_split_point

def split_data(X: pd.DataFrame, y: pd.Series, attribute: str, split_point: float = None) -> dict:
    """
    Function to split the data according to an attribute.
    """
    splitted_data = {}
    attr_series = X[attribute]

    if check_ifreal(attr_series):
        if split_point is None:
            raise ValueError("A split point must be provided for real valued inputs")

        left_mask = attr_series <= split_point
        right_mask = attr_series > split_point

        splitted_data[f'<= {split_point:.2f}'] = (X[left_mask], y[left_mask])
        splitted_data[f'> {split_point:.2f}'] = (X[right_mask], y[right_mask])
    else:
        for value in attr_series.unique():
            mask = attr_series == value
            splitted_data[value] = (X[mask], y[mask])

    return splitted_data