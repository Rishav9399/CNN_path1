import numpy as np

# Create the matrix A above.
A = np.array([
    [1, 3],
    [5, 2]
])

# 2. Calculate its maximum.
maximum = np.max(A)
print(f"Maximum: {maximum}")

# Calculated its flattened maximum index
flattened_max_index = np.argmax(A)
print(f"Flattened Maximum Index: {flattened_max_index}")

# Convert that index into 2D position using np.unravle_index().
original_index = np.unravel_index(np.argmax(A), A.shape)
print(f"Original Position: {original_index}")

# Incoming gradinet coming from next layer is 7.
dP = 7

# We want to create a gradient matrix of the original Input shape.
dA = np.zeros_like(A, dtype=np.float32)

dA[original_index] = dP

print(dA)

from src.layers.pooling import max_pool

feature_map = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [7, 2, 9, 3],
    [1, 8, 4, 5]
], dtype=np.float32)

"""
## Stride = 2 and pool_size = 2.
pool_windows = max_pool(feature_map, pool_size=2, stride=2)
print(f"Pooled Output Shape: {pool_windows.shape}")
"""

pool_size = 2
stride = 2

max_positions = np.zeros(
    (2, 2, 2),
    dtype=np.int32
)

dP1 = np.array([
    [2, 3],
    [5, 7]
], dtype=np.float32)

# Now we need to construct a Gradient Matrix matching the original Feature map's shape: (4, 4)
d_feature_map = np.zeros_like(feature_map)

for i in range(2):
    for j in range(2):

        start_row = i * stride
        start_col = j * stride

        region = feature_map[
            start_row : start_row + pool_size,
            start_col : start_col + pool_size
        ]

        maximum = np.max(region)

        flat_index_region = np.argmax(region)

        local_max_position = np.unravel_index(flat_index_region, region.shape)

        max_positions[i, j] = local_max_position

        local_row, local_col = max_positions[i, j]

        global_row = start_row + local_row
        global_col = start_col + local_col

        d_feature_map[global_row, global_col] = dP1[i, j]


print(f"Max_positions:\n {max_positions}")    

print(f"The gradient for the feature_map: {d_feature_map}")