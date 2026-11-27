# Canny'nin 2. adımı: gradyan büyüklüğü ve yönünün hesaplanması

import cv2
import numpy as np


def sobel_kernels():
    # Yatay ve dikey  yönde türev alan 3x3 Sobel çekirdekleri
    # Sağ ve aşağı yönde pozitif kendileri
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
        raise ValueError("2 boyutlu gri tonlamalı görüntü bekleniyor")

    img_float = smoothed.astype(np.float64)
    kx, ky = sobel_kernels()

    # Sınır piksellerinde yapay kenar oluşmaması için gaussian.py ile aynı yansıtma kullanılıyor
    gx = cv2.filter2D(img_float, -1, kx, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.filter2D(img_float, -1, ky, borderType=cv2.BORDER_REFLECT_101)

    magnitude = np.sqrt(gx * gx + gy * gy)
    direction = np.arctan2(gy, gx)

    return magnitude, direction