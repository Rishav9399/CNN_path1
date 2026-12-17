import numpy as np
from src.layers.activations import relu_backward

def test_relu_backward():

    x = np.array([-5, -1, 0, 2, 8])
    dL_doutput = np.array([10, 20, 30, 40, 50])

    actual = relu_backward(dL_doutput, x)
    expected = np.array([0, 0, 0, 40, 50])

    np.testing.assert_array_equal(actual, expected)

def test_relu_backward_3d():
    x = np.array([
        [[-1, 2], [3, -4]],
        [[5, -6], [-7, 8]]
    ])

    dL_doutput = np.ones_like(x) * 10

    actual = relu_backward(dL_doutput, x)

    expected = np.array([
        [[0, 10], [10, 0]],
        [[10, 0], [0, 10]]
    ])

    np.testing.assert_array_equal(actual, expected)