# Step 4 of Canny: hysteresis thresholding

import numpy as np


def hysteresis_threshold(thin, low, high):
    if thin.ndim != 2:
        raise ValueError("a 2D array is expected")
    if low < 0 or high < 0:
        raise ValueError("thresholds cannot be negative")
    if low > high:
        raise ValueError("low cannot be larger than high")

    height, width = thin.shape

    # Zero means background after NMS, even when low is zero.
    candidates = thin > 0
    strong = candidates & (thin >= high)
    weak = candidates & (thin >= low) & (thin < high)

    edges = np.zeros((height, width), dtype=np.uint8)
    edges[strong] = 255

    # start from the strong pixels and follow the weak pixels connected to them
    stack = list(zip(*np.nonzero(strong)))

    while len(stack) > 0:
        row, col = stack.pop()

        # check the 8 neighbors
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r = row + dr
                c = col + dc

                if r < 0 or r >= height or c < 0 or c >= width:
                    continue

                if weak[r, c] and edges[r, c] == 0:
                    edges[r, c] = 255
                    stack.append((r, c))

    return edges
