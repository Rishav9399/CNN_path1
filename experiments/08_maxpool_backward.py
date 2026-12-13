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