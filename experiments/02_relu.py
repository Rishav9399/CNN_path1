import numpy as np

# Simulated convolution output
feature_map = np.array([
    [-760, 0, 760],
    [-200, 100, 300],
    [-50, -20, 80]
])

print(f"Original Feature Map: {feature_map}")

# Apply ReLU
relu_output = np.maximum(0, feature_map)

print(f"After ReLU Output: {relu_output}")
