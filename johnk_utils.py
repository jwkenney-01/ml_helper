""""
This file will contain helper functions used accross both the k-nn algo as well as the Decision tree algo
"""
import pandas as pd
from pathlib import Path



def load_dataset(filepath: str, header=None) -> pd.DataFrame:
    """
    Description: This function will load in the dataset from a csv in the datasets/ folder.
    It will load it into a pandas df.
    
    :param filepath: The filepath of the dataset
    :type filepath: str
    """
    df = pd.read_csv(filepath, header=header)
    return df

def randomize_data_set(dataset: pd.DataFrame) -> pd.DataFrame:
    """
    Description: This function will randomize the dataset to prevent a bias training behavior
    
    :param dataset: raw dataset
    :type dataset: pd.DataFrame
    """
    new_ordered_df = dataset.sample(frac=1).reset_index(drop=True)
    return new_ordered_df

def split_dataset_to_training_and_testing(dataset: pd.DataFrame):
    """
    This function will take the raw randomized dataset and split 80% into a training set and 20%
    into a testing set and return both.
    
    :param dataset: Pandas Df of the raw dataset
    """
    train_percent = 0.8
    test_percent = 0.2
    split = int(0.8 * len(dataset))
    training_df = dataset[:split]
    test_df = dataset[split:]
    return training_df, test_df

def normalize_columns(clss):
    """
    Description: This function will take in either the decision tree class or the knn class
    it will take the training dataset and testing datatset and get the min max for each column to apply normalization further down in the process.

    For each column we will extract: 
    min = lowest value in the column for all instances (This will represent 0)
    max = highest value in the column for all instances (This will represent 1)

    :param clss: Description
    :type clss: k_nn_classifier | None
    """

    # First we get the min and max of each, we will extract just the features and also create a dictionary to store the normalization params for each column from the training set to apply to the test set
    tmp_training_features = clss.training_set
    tmp_training_norm_params = {}

    # This loop will normalize the training data set as well as store the normalization params of each column to apply later to the test set    
    for column in tmp_training_features.columns:
        # Get the min and max of this column
        column_min = tmp_training_features[column].min()
        column_max = tmp_training_features[column].max()
        # Store the min and max of this column
        tmp_training_norm_params[column] = (column_min, column_max)
        # Preventing from dividing by 0 + Normalizing
        if column_max != column_min:    
            tmp_training_features[column] = ((tmp_training_features[column] - column_min) / (column_max - column_min))
        else: 
             tmp_training_features[column] = 0
    # Now we will normalize the test set with the params of the training set
    tmp_testing_features = clss.testing_set
    
    for column in tmp_testing_features.columns:
        # Min and Max from the training column
        column_min = tmp_training_norm_params[column][0]
        column_max = tmp_training_norm_params[column][-1]

        # Preventing from dividing by 0 + Normalizing with the params from the training set
        if column_max != column_min:
            tmp_testing_features[column] = ((tmp_testing_features[column] - column_min) / (column_max - column_min))
        else:
            tmp_testing_features[column] = 0

    return tmp_training_features, tmp_training_norm_params, tmp_testing_features