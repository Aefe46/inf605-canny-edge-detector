# Makaledeki tespit-konumlama dengesinin tekrarı (Canny 1986, 1 boyutlu analiz)
# Gürültülü bir basamak kenarına Gauss türevi operatörü uyguluyoruz ve
# Sigma (tespit) ile Lambda (konumlama) değerlerini simülasyonla ölçüyoruz.

import numpy as np


def gaussian_derivative_1d(sigma):
    if sigma <= 0:
        raise ValueError("sigma pozitif olmalı")

    r = int(np.ceil(4 * sigma))
    x = np.arange(-r, r + 1)
    f = -x / sigma ** 2 * np.exp(-x ** 2 / (2 * sigma ** 2))

    return x, f


def step_signal_1d(amplitude, half_length):
    # kenar tam 0 noktasında: solda 0, 0'da A/2, sağda A
    i = np.arange(-half_length, half_length + 1)
    signal = np.where(i < 0, 0.0, amplitude)
    signal[half_length] = amplitude / 2

    return signal


def operator_response(signal, x, f, positions, half_length):
    # her pozisyon j için: r[j] = toplam f[k] * signal[j - k]
    idx = positions[:, None] - x[None, :] + half_length
    return signal[..., idx] @ f


def simulate_detection_localization(sigma, amplitude=1.0, noise_std=0.02, trials=20000, seed=0):
    x, f = gaussian_derivative_1d(sigma)
    half_length = len(x) // 2 + 6
    positions = np.arange(-4, 5)
    merkez = 4

    clean = step_signal_1d(amplitude, half_length)
    clean_resp = operator_response(clean, x, f, positions, half_length)

    rng = np.random.default_rng(seed)
    noise = rng.normal(0, noise_std, (trials, len(clean)))
    noise_resp = operator_response(noise, x, f, positions, half_length)

    # tespit: kenardaki cevabın gürültü cevabına oranı
    detection = abs(clean_resp[merkez]) / noise_resp[:, merkez].std()

    # konumlama: en büyük cevabın yeri (parabol ile piksel altı hassasiyet)
    r = np.abs(clean_resp[None, :] + noise_resp)
    k = np.argmax(r, axis=1)
    k = np.clip(k, 1, len(positions) - 2)
    satir = np.arange(trials)
    a = r[satir, k - 1]
    b = r[satir, k]
    c = r[satir, k + 1]
    tahmin = positions[k] + 0.5 * (a - c) / (a - 2 * b + c)

    localization = 1 / np.sqrt(np.mean(tahmin ** 2))

    return detection, localization


def theory_detection_localization(sigma, amplitude=1.0, noise_std=0.02):
    # Gauss türevi için makaledeki formüllerden çıkan değerler
    oran = amplitude / noise_std
    detection = oran * np.sqrt(2 * sigma / np.sqrt(np.pi))
    localization = oran / np.sqrt(sigma) / np.sqrt(3 * np.sqrt(np.pi) / 4)

    return detection, localization
