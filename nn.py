"""A 784 -> 128 -> 10 neural network using only NumPy."""

import numpy as np


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)  # Avoid overflow in exp
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def init(n_in=784, n_hidden=128, n_out=10, seed=0):
    rng = np.random.default_rng(seed)

    return {
        "W1": rng.normal(0, np.sqrt(2 / n_in), (n_in, n_hidden)),
        "b1": np.zeros(n_hidden),
        "W2": rng.normal(0, np.sqrt(1 / n_hidden), (n_hidden, n_out)),
        "b2": np.zeros(n_out),
    }


def forward(p, X):
    Z1 = X @ p["W1"] + p["b1"]
    A1 = relu(Z1)
    P = softmax(A1 @ p["W2"] + p["b2"])

    return Z1, A1, P


def loss(P, y):
    return -np.mean(np.log(P[np.arange(len(y)), y] + 1e-12))


def backward(p, X, y):
    Z1, A1, P = forward(p, X)
    n = len(y)

    D2 = P.copy()
    D2[np.arange(n), y] -= 1  # P - one_hot(y)
    D2 /= n

    D1 = (D2 @ p["W2"].T) * (Z1 > 0)

    return {
        "W1": X.T @ D1,
        "b1": D1.sum(axis=0),
        "W2": A1.T @ D2,
        "b2": D2.sum(axis=0),
    }


def predict(p, X):
    return forward(p, X)[2].argmax(axis=1)