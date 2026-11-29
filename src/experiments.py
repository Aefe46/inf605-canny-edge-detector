# Reproducing the detection-localization trade-off from the paper (Canny 1986, 1D analysis)
# We apply a derivative of Gaussian operator to a noisy step edge and
# measure Sigma (detection) and Lambda (localization) with a simulation.

import numpy as np


def gaussian_derivative_1d(sigma):
    if sigma <= 0:
        raise ValueError("sigma must be positive")

    r = int(np.ceil(4 * sigma))
    x = np.arange(-r, r + 1)
    f = -x / sigma ** 2 * np.exp(-x ** 2 / (2 * sigma ** 2))

    return x, f


def step_signal_1d(amplitude, half_length):
    # the edge is exactly at 0: 0 on the left, A/2 at 0, A on the right
    i = np.arange(-half_length, half_length + 1)
    signal = np.where(i < 0, 0.0, amplitude)
    signal[half_length] = amplitude / 2

    return signal


def operator_response(signal, x, f, positions, half_length):
    # for every position j: r[j] = sum of f[k] * signal[j - k]
    idx = positions[:, None] - x[None, :] + half_length
    return signal[..., idx] @ f


def simulate_detection_localization(sigma, amplitude=1.0, noise_std=0.02, trials=20000, seed=0):
    x, f = gaussian_derivative_1d(sigma)
    half_length = len(x) // 2 + 6
    positions = np.arange(-4, 5)
    center = 4

    clean = step_signal_1d(amplitude, half_length)
    clean_resp = operator_response(clean, x, f, positions, half_length)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0, noise_std, (trials, len(clean)))
    noise_resp = operator_response(noise, x, f, positions, half_length)

    # detection: response at the edge divided by the noise response
    detection = abs(clean_resp[center]) / noise_resp[:, center].std()

    # localization: position of the largest response (refined with a parabola)
    r = np.abs(clean_resp[None, :] + noise_resp)
    k = np.argmax(r, axis=1)
    k = np.clip(k, 1, len(positions) - 2)
    rows = np.arange(trials)
    a = r[rows, k - 1]
    b = r[rows, k]
    c = r[rows, k + 1]
    estimate = positions[k] + 0.5 * (a - c) / (a - 2 * b + c)

    localization = 1 / np.sqrt(np.mean(estimate ** 2))

    return detection, localization


def theory_detection_localization(sigma, amplitude=1.0, noise_std=0.02):
    # values from the paper's formulas for the derivative of Gaussian
    ratio = amplitude / noise_std
    detection = ratio * np.sqrt(2 * sigma / np.sqrt(np.pi))
    localization = ratio / np.sqrt(sigma) / np.sqrt(3 * np.sqrt(np.pi) / 4)

    return detection, localization
