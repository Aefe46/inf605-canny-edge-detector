# İki kenar haritasını karşılaştırma (bizim sonucumuz ile cv2.Canny gibi)

import numpy as np


def to_binary(edges1, edges2):
    # kenar haritaları 0/255 (uint8) ya da True/False olabilir, ikisini de kabul ediyoruz
    a = np.asarray(edges1) > 0
    b = np.asarray(edges2) > 0

    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("iki boyutlu ve aynı boyutta kenar haritaları bekleniyor")

    return a, b


def difference_map(edges1, edges2):
    a, b = to_binary(edges1, edges2)

    # ikisinde de kenar -> beyaz, sadece birincide -> kırmızı, sadece ikincide -> mavi
    diff = np.zeros((a.shape[0], a.shape[1], 3), dtype=np.uint8)
    diff[a & b] = [255, 255, 255]
    diff[a & ~b] = [255, 0, 0]
    diff[~a & b] = [0, 120, 255]

    return diff


def overlap_ratio(edges1, edges2):
    a, b = to_binary(edges1, edges2)

    total = np.count_nonzero(a | b)
    if total == 0:
        return 1.0  # ikisinde de hiç kenar yoksa aynı sayıyoruz

    # 1: haritalar birebir aynı, 0: hiç common kenar yok
    return np.count_nonzero(a & b) / total


def matched_ratio(edges1, edges2, tolerance=1):
    # birinci haritadaki kenarların kaçta kaçının
    # ikinci haritada en fazla "tolerance" piksel uzakta bir karşılığı var?
    a, b = to_binary(edges1, edges2)

    if int(tolerance) != tolerance or tolerance < 0:
        raise ValueError("tolerance negatif olmayan bir tam sayı olmalı")
    if np.count_nonzero(a) == 0:
        return 1.0

    # b'deki her kenarı (2t+1) x (2t+1) büyüklüğünde bir kareye genişletiyoruz
    t = int(tolerance)
    padded = np.pad(b, t)
    dilated = np.zeros(b.shape, dtype=bool)
    for di in range(2 * t + 1):
        for dj in range(2 * t + 1):
            dilated |= padded[di:di + b.shape[0], dj:dj + b.shape[1]]

    return np.count_nonzero(a & dilated) / np.count_nonzero(a)
