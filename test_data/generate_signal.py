"""Воспроизводимый учебный сигнал с восемью комплексами QRS."""

from pathlib import Path

import numpy as np

FS = 250
R_TIMES = [0.4, 1.21, 2.0, 2.82, 3.64, 4.41, 5.2, 6.0]


def generate_signal():
    t = np.arange(1600) / FS
    drift = 0.1 * t - 0.025 * t**2
    noise = 0.06 * np.sin(2 * np.pi * 50 * t) + 0.01 * np.cos(2 * np.pi * 83 * t)
    ecg = drift + noise
    for i, center in enumerate(R_TIMES):
        # Для каждого зубца задаём смещение от R, ширину и амплитуду.
        waves = [
            (-0.17, 0.025, 0.13),            # P
            (-0.04, 0.009, -0.19),           # Q
            (0.0, 0.012, 1.0 + 0.02 * i),    # R
            (0.032 + 0.004 * (i % 3), 0.010, -0.28),  # S
            (0.24, 0.045, 0.29),             # T
        ]
        for offset, width, amplitude in waves:
            ecg += amplitude * np.exp(-0.5 * ((t - center - offset) / width) ** 2)
    return ecg


if __name__ == "__main__":
    np.savetxt(Path(__file__).with_name("raw_signal.txt"), generate_signal(), fmt="%.7f")
