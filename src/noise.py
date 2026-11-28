# Deneyler için görüntüye gürültü ekleme ve PSNR hesabı

import numpy as np


def add_gaussian_noise(img, std, seed=0):
    if std < 0:
        raise ValueError("std negatif olamaz")

    # aynı seed ile her çalıştırmada aynı gürültü çıksın
    rng = np.random.default_rng(seed)
    gurultu = rng.normal(0, std, img.shape)

    noisy = img.astype(np.float64) + gurultu
    noisy = np.clip(noisy, 0, 255)

    return noisy


def psnr(reference, img):
    if reference.shape != img.shape:
        raise ValueError("iki görüntü aynı boyutta olmalı")

    mse = np.mean((reference.astype(np.float64) - img.astype(np.float64)) ** 2)
    if mse == 0:
        return float("inf")

    return 10 * np.log10(255 * 255 / mse)
