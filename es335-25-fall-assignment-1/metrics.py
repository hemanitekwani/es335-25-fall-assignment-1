from typing import Union
import pandas as pd
import numpy as np


def accuracy(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Function to calculate the accuracy
    """
    if len(y_hat) != len(y):
        raise ValueError("Input series must have the same length.")
    return (y_hat == y).mean()

def precision(y_hat: pd.Series, y: pd.Series, cls) -> float:
    """
    Function to calculate the precision for a specific class.
    """
    if len(y_hat) != len(y):
        raise ValueError("Input series must have the same length.")
        
    true_positives = ((y_hat == cls) & (y == cls)).sum()
    
    predicted_positives = (y_hat == cls).sum()
    
    if predicted_positives == 0:
        return 0.0
        
    return true_positives / predicted_positives

def recall(y_hat: pd.Series, y: pd.Series, cls) -> float:
    """
    Function to calculate the recall for a specific class.
    """
    if len(y_hat) != len(y):
        raise ValueError("Input series must have the same length.")

    true_positives = ((y_hat == cls) & (y == cls)).sum()
    
    actual_positives = (y == cls).sum()
    
    if actual_positives == 0:
        return 0.0
        
    return true_positives / actual_positives


def rmse(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Function to calculate the Root Mean Squared Error.
    """

    if len(y_hat) != len(y):
        raise ValueError("Input series must have the same length.")
        
    return np.sqrt(((y_hat - y) ** 2).mean())


def mae(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Function to calculate the Mean Absolute Error.
    """

    if len(y_hat) != len(y):
        raise ValueError("Input series must have the same length.")
    

    return (y_hat - y).abs().mean()
    


