import numpy as np

# Input features.
X = np.array([[2, 3, 1, 4]], dtype=np.float32)

# Weight Matrix
W = np.array([
    [0.2, 0.5],
    [0.3, 0.1],
    [0.4, 0.2],
    [0.1, 0.6]
], dtype=np.float32)

# Biases
b = np.zeros((1, 2), dtype=np.float32)

# Forward pass through dense layer
Z = X @ W + b

print("Input shape:", X.shape)
print("Weight shape:", W.shape)
print("Bias shape:", b.shape)
print("Output shape:", Z.shape)
print("Logits:", Z)