# Canny Edge Detector

This is our Group 10 project for the INF605 Fundamentals of Image Processing course.

Our goal is to implement the Canny edge detection algorithm step by step using Python. We are following John Canny's 1986 paper and will compare our results with OpenCV's `cv2.Canny`.

## Algorithm Steps

The Canny edge detector consists of four main steps:

1. **Gaussian Smoothing:** Reduces noise in the image before detecting edges.
2. **Gradient Calculation:** Uses Sobel filters to calculate the gradient magnitude and direction for each pixel.
3. **Non-Maximum Suppression:** Removes pixels that are not local maxima along the gradient direction to make the edges thinner.
4. **Hysteresis Thresholding:** Uses two thresholds to keep strong edges and connect relevant weak edges.

The Gaussian smoothing, gradient calculation, and non-maximum suppression steps are implemented. The full pipeline is still in progress.

## Project Structure

- `src/gaussian.py` – Image loading and Gaussian smoothing
- `src/gradient.py` – Gradient magnitude and direction calculation
- `src/non_maximum_suppression.py` – Non-maximum suppression
- `notebooks/canny.ipynb` – Main Jupyter notebook
- `images/` – Test images
- `requirements.txt` – Required Python packages

## Setup

Install the required packages:

`python -m pip install -r requirements.txt`

To open the notebook:

`jupyter notebook notebooks/canny.ipynb`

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