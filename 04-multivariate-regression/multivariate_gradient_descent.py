import numpy as np
import matplotlib.pyplot as plt


# -------------------------------
# 1. Gradient Descent (Matrix Form)
# -------------------------------
def multivariate_gradient_descent(X, y, lr=0.01, epochs=1000):
    n_samples, n_features = X.shape

    W = np.zeros(n_features)
    b = 0

    losses = []

    for epoch in range(epochs):

        # Prediction (matrix multiplication)
        y_pred = np.dot(X, W) + b

        # Loss
        loss = np.mean((y - y_pred) ** 2)
        losses.append(loss)

        # Gradients
        dW = (-2 / n_samples) * np.dot(X.T, (y - y_pred))
        db = (-2 / n_samples) * np.sum(y - y_pred)

        # Update
        W -= lr * dW
        b -= lr * db

    return W, b, losses


# -------------------------------
# 2. Standardization
# -------------------------------
def standardize(X):
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0)

    X_scaled = (X - means) / stds
    return X_scaled, means, stds


# -------------------------------
# 3. Convert back to original scale
# -------------------------------
def convert_to_original(W, b, means, stds):
    W_orig = W / stds
    b_orig = b - np.sum((W * means) / stds)
    return W_orig, b_orig


# -------------------------------
# 4. Data
# -------------------------------
X = np.array([
    [1, 2],
    [2, 1],
    [3, 4],
    [4, 3],
    [5, 6],
    [6, 5]
])

y = np.array([8, 7, 18, 17, 28, 27])


# -------------------------------
# 5. Training
# -------------------------------
X_scaled, means, stds = standardize(X)

W, b, losses = multivariate_gradient_descent(X_scaled, y, lr=0.01, epochs=5000)

W_orig, b_orig = convert_to_original(W, b, means, stds)


# -------------------------------
# 6. Results
# -------------------------------
print("Scaled Weights:", W)
print("Scaled Bias:", b)

print("\nOriginal Weights:", W_orig)
print("Original Bias:", b_orig)

print("\nFinal Loss:", losses[-1])


# -------------------------------
# 7. Loss Graph
# -------------------------------
plt.plot(losses)
plt.title("Loss vs Epochs (Multivariate GD)")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.grid()
plt.show()