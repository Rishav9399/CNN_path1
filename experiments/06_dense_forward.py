# pyrefly: ignore [missing-import]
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

# Let's implement the Softmax function to convert raw logit scores into probabilities.
def softmax(logits):

    # Find nthe maximum logit for numerical stability
    max_logits = np.max(logits, axis=1, keepdims=True)

    # Compute the exponentials of the logits after subtracting the max logit for numerical stability
    exp_logits = np.exp(logits - max_logits) # Subtract for max numerical stability

    # Compute the sum of the exponentials along the classes axis
    exp_logits_sum = np.sum(exp_logits, axis=1, keepdims=True)

    # Compute the probabilities by dividing the exponentials by their sum
    probabilities = exp_logits/exp_logits_sum

    return probabilities


# ==========================================
#  SOFTMAX - FORWARD PASS
# ==========================================

probabilities = softmax(Z)

print("\n--- SOFTMAX ---")
print(f"Probabilities: {probabilities}")
print(f"Probability shape: {probabilities.shape}")
print(f"Probability sum: {np.sum(probabilities, axis=1)}")



## ======  DEMO TEST FOR SOFT MAX FUNCTION  ======

"""

# Checking the softmax function with a sample input
logits1 = np.array([[2.1, 3.9]], dtype=np.float32)
print(f"Logits1 Shape: {logits1.shape}")

max_logits1 = np.max(logits1, axis=1, keepdims=True)
print(f"Max Logits1 and its Shape: {max_logits1}, {max_logits1.shape}")

exp_logits1 = np.exp(logits1 - max_logits1)
print(f"Exp_logits1 and its Shape:  {exp_logits1}, {exp_logits1.shape}")

exp_logits1_sum = np.sum(
    exp_logits1,
    axis=1,
    keepdims=True
)
print(f"Exp_logits1_sum and its shape: {exp_logits1_sum}, {exp_logits1_sum.shape}")

probabilities1 = exp_logits1 / exp_logits1_sum
print(f"Probabilities1 and its shape: {probabilities1}, {probabilities1.shape}")

"""

## ===== IMPLWEMENTING THE CROSS ENTROPY LOSS FUNCTION ======

# Actual label: Dog
true_labels = np.array([[0,1]], dtype=np.float32)

# Cross Entropy Loss Function
def cross_entropy_loss(probabilities, true_labels):

    log_probabilities = np.log(probabilities + 1e-15)  # Adding a small value to avoid log(0). As log(0) is undefined, we add a small value to avoid numerical instability.

    each_sample_loss = true_labels * log_probabilities

    # Compute the mean loss across all samples
    # When we have a batch of images, say 32 images, we will generally average their individual losses:
    loss = -np.mean(
    np.sum(each_sample_loss, axis=1)
    )

    return loss

loss = cross_entropy_loss(probabilities, true_labels)

print("\n--- CROSS ENTROPY LOSS ---")
print(f"Actual label: {true_labels}")
print(f"Predictions: {probabilities}")
print(f"Loss: {loss}")


# ==========================================
# BACKPROPAGATION THROUGH DENSE LAYER
# ==========================================

# Gradient with respect to logits.
delta = probabilities - true_labels

# Gradient of loss with respect to weights.
dW = X.T @ delta

# Gradient of loss with respect to biases.
db = delta

print("\n--- DENSE LAYER GRADIENTS ---")
print(f"Delta: {delta}")
print(f"Delta shape: {delta.shape}")

print("\nWeight gradients:")
print(dW)
print(f"Weight gradient shape: {dW.shape}")

print("\nBias gradients:")
print(db)
print(f"Bias gradient shape: {db.shape}")

learning_rate = 0.1
# Update weights and biases.

W -= (learning_rate) * dW
b -= (learning_rate) * db

print("\nUpdated weights:")
print(W)

print("\nUpdated biases:")
print(b)


# ==========================================
# SECOND FORWARD PASS
# ==========================================

Z_new = X @ W + b

probabilities_new = softmax(Z_new)

loss_new = cross_entropy_loss(
    probabilities_new,
    true_labels
)

print("\n--- AFTER GRADIENT DESCENT ---")
print(f"New logits: {Z_new}")
print(f"New probabilities: {probabilities_new}")
print(f"New loss: {loss_new}")

print("\n--- LOSS COMPARISON ---")
print(f"Old loss: {loss}")
print(f"New loss: {loss_new}")