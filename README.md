# Canny Edge Detector

This is our Group 10 project for the INF605 Fundamentals of Image Processing course.

We implement the Canny edge detector step by step in Python, based on John Canny's 1986 paper. We also study the effect of noise and smoothing, explore the detection–localization trade-off, and compare our results with OpenCV's `cv2.Canny`.

## Algorithm Steps

Our implementation has four main stages:

1. **Gaussian smoothing:** Reduces noise before edge detection.
2. **Gradient calculation:** Uses Sobel kernels to estimate the gradient magnitude and direction.
3. **Non-maximum suppression:** Keeps local maxima along the gradient direction to make edges thinner.
4. **Hysteresis thresholding:** Keeps strong edges and weak edges connected to them.

All four stages are combined in `src/canny.py`. We use `cv2.Canny` only for comparison, not in our implementation.

## Project Structure

- `src/gaussian.py` – Image loading and Gaussian smoothing
- `src/gradient.py` – Gradient magnitude and direction
- `src/non_maximum_suppression.py` – Non-maximum suppression
- `src/hysteresis.py` – Hysteresis thresholding
- `src/canny.py` – Complete Canny pipeline
- `src/noise.py` – Gaussian noise and PSNR calculation
- `src/experiments.py` – One-dimensional detection and localization experiment
- `src/comparison.py` – Edge-map comparison helpers
- `notebooks/canny.ipynb` – Explanations, tests, experiments, and visualizations
- `images/` – Grayscale test images
- `requirements.txt` – Required Python packages

## Setup

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

Open the notebook from the project folder:

```bash
jupyter notebook notebooks/canny.ipynb
```

You can also use the Canny function directly:

```python
from src.gaussian import load_image
from src.canny import canny

image = load_image("images/cameraman.png")
edges = canny(image, sigma=1, low=50, high=100)
```

The input must be a grayscale image. The result is a `uint8` edge map with values 0 and 255. The thresholds refer to Sobel gradient magnitudes, which are not normalized to the 0–255 range.

## Team Members

| Name | GitHub |
|---|---|
| Ahmet Efe Kazıcı | [Aefe46](https://github.com/Aefe46) |
| Celal Gürlek | [celalgurlek0](https://github.com/celalgurlek0) |
| Emre Kayabaşı | [emrekayabs](https://github.com/emrekayabs) |
| Mücahid Eren Koç | [Eren1511](https://github.com/Eren1511) |
| Kayra Görgeç | [kyr234](https://github.com/kyr234) |

## Reference

Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence, PAMI-8*(6), 679–698.

https://doi.org/10.1109/TPAMI.1986.4767851
