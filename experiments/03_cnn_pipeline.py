import numpy as np

from src.layers.convolution import convolution
from src.layers.activations import relu

"""
image = np.array([
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200],
    [10, 10, 10, 200, 200]
])

kernel = np.array([
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1]
]) 

image = np.ones((8, 8))

kernel = np.ones((3, 3))
"""

image = np.ones((5, 5, 3)) * 2
filters = np.ones((4, 3, 3, 3))

filters[0] = 1
filters[1] = 2
filters[2] = 3
filters[3] = 4

biases = np.array([1, 2, 3, 4])
print(f"Biases Shape: {biases.shape}")

"""
result = convolution(image, kernel, stride=2, padding=1)

print(result)
print("Shape:", result.shape)
"""

feature_map = convolution(image, filters, biases, stride=1, padding=0)
activated_map = relu(feature_map)

print(f"\nConvolution Output:\n {feature_map}")
print(f"\nAfter Activation (ReLU) Output:\n {activated_map}")
