# Imports
import numpy as np

from src.layers.convolution import convolution
from src.layers.activations import relu
from src.layers.pooling import max_pool

# Creating an input image
image = np.random.randint(
    0, 256,
    size=(32, 32, 3)
).astype(np.float32)

print(f"Input image: {image.shape}")

# Creating the convolution filters
filters = np.random.randn(16, 3, 3, 3).astype(np.float32)
biases = np.zeros(16, dtype=np.float32)

feature_map = convolution(
    image,
    filters,
    biases,
    stride=1,
    padding=1
)

print(f"After convolution: {feature_map.shape}")

activated_map = relu(feature_map)

print(f"After Relu: {activated_map.shape}")

pooled_map = max_pool(
    activated_map,
    pool_size=2,
    stride=2
)

print(f"After max pooling: {pooled_map.shape}")