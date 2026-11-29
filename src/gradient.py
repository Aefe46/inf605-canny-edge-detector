# Step 2 of Canny: gradient magnitude and direction

import cv2
import numpy as np


def sobel_kernels():
    # 3x3 Sobel kernels for the horizontal and vertical derivatives
    # kx is positive to the right, ky is positive downwards
    kx = np.array([
        [-1.0, 0.0, 1.0],
        [-2.0, 0.0, 2.0],
        [-1.0, 0.0, 1.0],
    ], dtype=np.float64)

    ky = np.array([
        [-1.0, -2.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0],
    ], dtype=np.float64)

    return kx, ky


def compute_gradient(smoothed):
    if smoothed.ndim != 2:
        raise ValueError("a 2D grayscale image is expected")

    img_float = smoothed.astype(np.float64)
    kx, ky = sobel_kernels()

    # same border mirroring as in gaussian.py, so the image border does not create fake edges
    gx = cv2.filter2D(img_float, -1, kx, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.filter2D(img_float, -1, ky, borderType=cv2.BORDER_REFLECT_101)

    magnitude = np.sqrt(gx * gx + gy * gy)
    direction = np.arctan2(gy, gx)

    return magnitude, direction
