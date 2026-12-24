"""
Usage:
    python predict.py my_digit.png
"""

import sys
import numpy as np
from PIL import Image, ImageOps
import nn


def preprocess(path):
    """Make a photo or drawing look like an MNIST image."""

    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    a = np.array(img, dtype=np.float32)

    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])

    if np.median(border) > 127:  # dark ink on light paper
        a = 255 - a

    a = a - np.median(a)  # remove the background level
    a[a < 0.3 * a.max()] = 0  # remove faint noise

    rows, cols = np.nonzero(a)

    if len(rows) == 0:
        sys.exit("No digit found in the image.")

    a = a[
        rows.min():rows.max() + 1,
        cols.min():cols.max() + 1
    ]

    a = a * (255 / a.max())

    # Longest side becomes 20 pixels
    h, w = a.shape
    s = 20 / max(h, w)

    size = (
        max(1, round(w * s)),
        max(1, round(h * s))
    )

    small = Image.fromarray(a.astype(np.uint8)).resize(
        size, Image.LANCZOS
    )

    d = np.array(small, dtype=np.float32) / 255

    # Put the centre of mass in the middle of a 28x28 canvas
    r, c = np.indices(d.shape)

    top = int(np.clip(
        round(14 - (r * d).sum() / d.sum()),
        0,
        28 - d.shape[0]
    ))

    left = int(np.clip(
        round(14 - (c * d).sum() / d.sum()),
        0,
        28 - d.shape[1]
    ))

    canvas = np.zeros((28, 28), np.float32)

    canvas[
        top:top + d.shape[0],
        left:left + d.shape[1]
    ] = d

    return canvas


if __name__ == "__main__":

    if len(sys.argv) != 2:
        sys.exit(__doc__)

    params = dict(np.load("model.npz"))

    x = preprocess(sys.argv[1])

    # ASCII preview of what the model sees
    for row in x[::2]:
        print("".join(
            "#" if v > 0.5 else "." if v > 0.1 else " "
            for v in row
        ))

    probs = nn.forward(params, x.reshape(1, 784))[2][0]

    print("prediction:", probs.argmax())

    for k in probs.argsort()[::-1][:3]:
        print(f" {k}: {probs[k]:.3f}")