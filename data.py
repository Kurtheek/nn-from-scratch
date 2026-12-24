"""Download MNIST once and load it as NumPy arrays."""

import gzip
import urllib.request
from pathlib import Path
import numpy as np

URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
DATA = Path(__file__).parent / "data"


def fetch(name):
    DATA.mkdir(exist_ok=True)
    path = DATA / name

    if not path.exists():
        print("downloading", name)
        urllib.request.urlretrieve(URL + name, path)

    with gzip.open(path, "rb") as f:
        return f.read()


def images(name):
    raw = fetch(name)

    # 16-byte header, then pixels
    pixels = np.frombuffer(raw, np.uint8, offset=16)

    return pixels.reshape(-1, 784).astype(np.float32) / 255.0


def labels(name):
    return np.frombuffer(fetch(name), np.uint8, offset=8)


def load():
    return (
        images("train-images-idx3-ubyte.gz"),
        labels("train-labels-idx1-ubyte.gz"),
        images("t10k-images-idx3-ubyte.gz"),
        labels("t10k-labels-idx1-ubyte.gz")
    )