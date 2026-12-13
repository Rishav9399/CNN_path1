import numpy as np

# Simulate the output of the max pooling
pooled_map = np.random.randn(16, 16, 16)

# Forward pass through flatten.
flattened = pooled_map.reshape(-1)

print(f"Pooled map shape: {pooled_map.shape}")
print(f"Flattened shape: {flattened.shape}")

# Simulate the gradient arriving from dense layer.
d_flattened = np.random.randn(4096)

print(f"Icoming gradinet shape: {d_flattened.shape}")

# Backward pass through flatten.
d_pooled_map = d_flattened.reshape(pooled_map.shape)

print(f"Gradient after flattened backward: {d_pooled_map.shape}")
