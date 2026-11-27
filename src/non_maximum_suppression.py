
import numpy as np


def non_maximum_suppression(magnitude, direction):
    if magnitude.ndim != 2 or magnitude.shape != direction.shape:
        raise ValueError("Magnitude and direction must be 2D arrays of the same shape.")

    height, width = magnitude.shape
    result = np.zeros((height, width), dtype=np.float64)

    angles = np.rad2deg(direction) % 180

    for row in range(1, height - 1):
        for col in range(1, width - 1):
            angle = angles[row, col]

            if angle < 22.5 or angle >= 157.5:
                neighbor1 = magnitude[row, col - 1]
                neighbor2 = magnitude[row, col + 1]

            elif angle < 67.5:
                neighbor1 = magnitude[row - 1, col - 1]
                neighbor2 = magnitude[row + 1, col + 1]

            elif angle < 112.5:
                neighbor1 = magnitude[row - 1, col]
                neighbor2 = magnitude[row + 1, col]

            else:
                neighbor1 = magnitude[row - 1, col + 1]
                neighbor2 = magnitude[row + 1, col - 1]

            current = magnitude[row, col]

            if current >= neighbor1 and current > neighbor2:
                result[row, col] = current

    return result
