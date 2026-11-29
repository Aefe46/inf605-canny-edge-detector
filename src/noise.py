# Adding noise to an image and calculating PSNR for the experiments

import numpy as np


def add_gaussian_noise(img, std, seed=0):
    if std < 0:
        raise ValueError("std cannot be negative")

    # the same seed gives the same noise on every run
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, std, img.shape)

    noisy = img.astype(np.float64) + noise
    noisy = np.clip(noisy, 0, 255)

    return noisy


def psnr(reference, img):
    if reference.shape != img.shape:
        raise ValueError("both images must have the same size")

    mse = np.mean((reference.astype(np.float64) - img.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")

    return 10 * np.log10(255 * 255 / mse)
