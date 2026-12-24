"""Compare backprop gradients with finite differences."""

import numpy as np
import nn

rng = np.random.default_rng(0)

X = rng.random((5, 6))
y = rng.integers(0, 3, 5)

p = nn.init(6, 4, 3)
grads = nn.backward(p, X, y)

eps = 1e-6

for name, w in p.items():
    num = np.zeros_like(w)

    for idx in np.ndindex(w.shape):
        old = w[idx]

        w[idx] = old + eps
        up = nn.loss(nn.forward(p, X)[2], y)

        w[idx] = old - eps
        down = nn.loss(nn.forward(p, X)[2], y)

        w[idx] = old

        num[idx] = (up - down) / (2 * eps)

    err = np.abs(num - grads[name]).max()

    print(f"{name}: max error {err:.1e}")