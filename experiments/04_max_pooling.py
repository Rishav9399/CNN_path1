import numpy as np

from src.layers.pooling import max_pool
"""
# 2D feature map
feature_map = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [7, 2, 9, 3],
    [1, 8, 4, 5]
])
"""

# 3D feature map.
feature_map = np.array([
    [
        [1,  8,  2],
        [3,  2,  9],
        [2,  4,  1],
        [4,  3,  5]
    ],
    [
        [5,  4,  1],
        [6,  3,  7],
        [1,  8,  2],
        [2,  6,  4]
    ],
    [
        [7,  2,  3],
        [2,  9,  5],
        [9,  1,  6],
        [3,  4,  8]
    ],
    [
        [1,  5,  4],
        [8,  6,  2],
        [4,  7,  9],
        [5,  3,  1]
    ]
])

print(f"Feature map shape: {feature_map.shape}")



down_sampled_feature_map = max_pool(feature_map, pool_size=2, stride=2)
print(f"After max Pooling down sampled feature map:\n {down_sampled_feature_map}")