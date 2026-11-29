# Comparing two edge maps (for example our result and cv2.Canny)

import numpy as np


def to_binary(edges1, edges2):
    # edge maps can be 0/255 (uint8) or True/False, both are accepted
    a = np.asarray(edges1) > 0
    b = np.asarray(edges2) > 0

    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("two 2D edge maps of the same size are expected")

    return a, b


def difference_map(edges1, edges2):
    a, b = to_binary(edges1, edges2)

    # edge in both -> white, only in the first -> red, only in the second -> blue
    diff = np.zeros((a.shape[0], a.shape[1], 3), dtype=np.uint8)
    diff[a & b] = [255, 255, 255]
    diff[a & ~b] = [255, 0, 0]
    diff[~a & b] = [0, 120, 255]

    return diff


def overlap_ratio(edges1, edges2):
    a, b = to_binary(edges1, edges2)

    total = np.count_nonzero(a | b)
    if total == 0:
        return 1.0  # if neither map has edges, we count them as the same

    # 1: the maps are identical, 0: no common edge pixel
    return np.count_nonzero(a & b) / total


def matched_ratio(edges1, edges2, tolerance=1):
    # what share of the edges in the first map have an edge in the second map
    # at most "tolerance" pixels away?
    a, b = to_binary(edges1, edges2)

    if int(tolerance) != tolerance or tolerance < 0:
        raise ValueError("tolerance must be a non-negative integer")
    if np.count_nonzero(a) == 0:
        return 1.0

    # grow every edge pixel of b into a (2t+1) x (2t+1) square
    t = int(tolerance)
    padded = np.pad(b, t)
    dilated = np.zeros(b.shape, dtype=bool)
    for di in range(2 * t + 1):
        for dj in range(2 * t + 1):
            dilated |= padded[di:di + b.shape[0], dj:dj + b.shape[1]]

    return np.count_nonzero(a & dilated) / np.count_nonzero(a)
