from .gaussian import gaussian_smooth
from .gradient import compute_gradient
from .non_maximum_suppression import non_maximum_suppression
from .hysteresis import hysteresis_threshold


def canny(image, sigma, low, high):
    """Return the binary Canny edge map of a grayscale image."""
    if image.ndim != 2:
        raise ValueError("Image must be a 2D grayscale array.")

    smoothed = gaussian_smooth(image, sigma)
    magnitude, direction = compute_gradient(smoothed)
    thin = non_maximum_suppression(magnitude, direction)
    edges = hysteresis_threshold(thin, low, high)

    return edges
