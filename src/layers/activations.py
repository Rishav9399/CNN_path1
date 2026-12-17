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

def relu_backward(dL_doutput, x):

    # [x] will be the input of the relu and [dL_doutput] is the incoming gradient bfrom the next layer.

    relu_derivative = (x > 0).astype(float)

    dL_dx = dL_doutput * relu_derivative

    return dL_dx