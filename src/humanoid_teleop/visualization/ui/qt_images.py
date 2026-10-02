"""Conversions between numpy images and Qt."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PySide6.QtGui import QImage


def to_qimage(image: NDArray[np.uint8]) -> QImage:
    """An RGB (height, width, 3) array as a QImage that owns its pixels."""
    height, width, _ = image.shape
    contiguous = np.ascontiguousarray(image)
    # QImage borrows the buffer; copy() detaches it before the array is reused.
    return QImage(contiguous.data, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
