"""MNIST loader without torchvision.

Downloads the four IDX files once into ``data/mnist`` and returns tensors.
"""
from __future__ import annotations

import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch

MIRRORS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def _download(name: str, root: Path) -> Path:
    path = root / name
    if path.exists():
        return path
    root.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for base in MIRRORS:
        try:
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(base + name, tmp)
            tmp.replace(path)
            return path
        except Exception as err:  # noqa: BLE001 - try the next mirror
            last_err = err
    raise RuntimeError(f"could not download {name}: {last_err}")


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    magic = struct.unpack(">I", data[:4])[0]
    ndim = magic & 0xFF
    dims = struct.unpack(">" + "I" * ndim, data[4 : 4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load_mnist(root: str | Path = "data/mnist"):
    """Return (x_train, y_train, x_test, y_test); x is float in [0, 1], shape (n, 28, 28)."""
    root = Path(root)
    arrays = {k: _read_idx(_download(v, root)) for k, v in FILES.items()}
    to_x = lambda a: torch.from_numpy(a.astype(np.float32) / 255.0)  # noqa: E731
    to_y = lambda a: torch.from_numpy(a.astype(np.int64))  # noqa: E731
    return (
        to_x(arrays["train_images"]),
        to_y(arrays["train_labels"]),
        to_x(arrays["test_images"]),
        to_y(arrays["test_labels"]),
    )


def synthetic_digits(n: int = 512, seed: int = 0):
    """A tiny stand-in for MNIST used by the tests: each class lights a different
    patch of a 28x28 image, so the task is learnable in a few steps."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(0, 10, (n,), generator=g)
    x = 0.1 * torch.rand(n, 28, 28, generator=g)
    for c in range(10):
        r, col = divmod(c, 4)
        x[y == c, r * 7 : r * 7 + 7, col * 7 : col * 7 + 7] += 0.9
    return x, y
