"""Train with mini-batch gradient descent and save the weights."""

import numpy as np
import data
import nn

# Load MNIST dataset
X, y, X_test, y_test = data.load()

# Split training data into training and validation sets
X_train, y_train = X[:50000], y[:50000]
X_val, y_val = X[50000:], y[50000:]

# Initialise neural network parameters
params = nn.init()

rng = np.random.default_rng(1)

lr, batch = 0.1, 64

# Training loop
for epoch in range(1, 16):
    order = rng.permutation(len(X_train))

    for start in range(0, len(order), batch):
        i = order[start:start + batch]

        grads = nn.backward(params, X_train[i], y_train[i])

        # Update weights and biases
        for k in params:
            params[k] -= lr * grads[k]

    # Validation
    val_loss = nn.loss(nn.forward(params, X_val)[2], y_val)
    val_acc = np.mean(nn.predict(params, X_val) == y_val)

    print(f"epoch {epoch:2d} val loss {val_loss:.4f} val acc {val_acc:.4f}")

# Evaluate on test set
print(f"test accuracy {np.mean(nn.predict(params, X_test) == y_test):.4f}")

# Save trained parameters
np.savez("model.npz", **params)