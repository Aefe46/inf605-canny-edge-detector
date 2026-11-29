# Step 1 of Canny: loading the image and Gaussian smoothing

import cv2
import numpy as np


def load_image(path):
    img = cv2.imread(str(path))

    if img is None:
        raise FileNotFoundError("Image not found: " + str(path))

    # convert color images to grayscale
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return img


def gaussian_kernel(sigma):
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    r = int(np.ceil(3 * sigma))
    size = 2 * r + 1

    kernel = np.zeros((size, size))

    for i in range(size):
        for j in range(size):
            x = j - r
            y = i - r
            kernel[i, j] = np.exp(-(x * x + y * y) / (2 * sigma * sigma))

    # the weights should add up to 1 so the brightness does not change
    kernel = kernel / np.sum(kernel)

    return kernel


def gaussian_smooth(img, sigma):
    if len(img.shape) != 2:
        raise ValueError("a grayscale image is expected")

    kernel = gaussian_kernel(sigma)
    img_float = img.astype(np.float64)

    # mirror the image at the borders so the size stays the same
    result = cv2.filter2D(img_float, -1, kernel, borderType=cv2.BORDER_REFLECT_101)

    return result
