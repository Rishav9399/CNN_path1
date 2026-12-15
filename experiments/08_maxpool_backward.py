

"""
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
"""

## IMPLEMENTING THE max pool 2d backward.
import numpy as np

feature_map = np.array([
    [1, 3, 2],
    [5, 6, 7],
    [9, 2, 1]
])


dL_doutput = np.array([
    [10, 20],
    [30, 40]
])

"""
def max_pool_2d_backward(dL_doutput, feature_map, pool_size=2, stride=2):

    gradient_array = np.zeros_like(feature_map)

    # Output dimensions calculation:
    output_height = (feature_map.shape[0] - pool_size) // stride + 1
    output_width = (feature_map.shape[1] - pool_size) // stride + 1

    local_max_positions_per_region = np.zeros(
        (output_height, output_width, 2),
        dtype=np.int32
    )

    for i in range(output_height):
        for j in range(output_width):

            start_row = i * stride
            start_col = j * stride

            region = feature_map[
                start_row : start_row + pool_size,
                start_col : start_col + pool_size
            ]

            local_flat_index_region = np.argmax(region)

            local_max_position = np.unravel_index(local_flat_index_region, region.shape)

            local_max_positions_per_region[i, j] = local_max_position

            local_row, local_col = local_max_positions_per_region[i, j]

            global_row = start_row + local_row
            global_col = start_col + local_col

            gradient_array[global_row, global_col] += dL_doutput[i, j]

    return gradient_array, local_max_positions_per_region

global_grad_array, local_position_array = max_pool_2d_backward(dL_doutput, feature_map, pool_size=2, stride=1)

print(f"Local Max Positions are:\n {local_position_array}")
print(f"Global Gradient Array:\n {global_grad_array}")
"""

from src.layers.pooling import max_pool_2d


## [ FORWARD_CACHE ==> BACKWARD-GRADIENT ] WORKFLOW.
def max_pool_2d_backward(dL_doutput, max_positions, input_shape):

    gradient_array = np.zeros(input_shape)

    output_height = (dL_doutput.shape[0])
    output_width = (dL_doutput.shape[1])

    for i in range(output_height):
        for j in range(output_width):
            # += for the overlapping cases where Gradiuent will be added if the input position is same.

            # gradient_array[tuple(max_positions[i, j])] += dL_doutput[i, j]

            global_row, global_col = max_positions[i, j]
            gradient_array[global_row, global_col] += dL_doutput[i, j]

    return gradient_array


# Forward function Call
pooled_output, max_positions = max_pool_2d(
    feature_map,
    pool_size=2,
    stride=1
)

# Backward Function call.
gradient = max_pool_2d_backward(
    dL_doutput,
    max_positions,
    input_shape=feature_map.shape
)

print(f"The Gradient is:\n {gradient}")