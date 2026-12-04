import numpy as np

def relu(feature_map):
     """
    Apply ReLU activation element-wise.

    Parameters:
        feature_map: NumPy array

    Returns:
        Activated NumPy array
    """

     return np.maximum(0, feature_map)