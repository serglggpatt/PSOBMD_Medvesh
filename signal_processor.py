"""Обработка ЭКГ без привязки к файлам и веб-серверу."""

import numpy as np
from numpy.polynomial import Polynomial
from scipy.signal import butter, detrend, find_peaks, sosfiltfilt

import config


def filter_signal(raw_data: np.ndarray, fs: float) -> np.ndarray:
    """Убрать дрейф изолинии и подавить частоты выше 35 Гц без сдвига пиков."""
    if not np.isfinite(fs) or fs <= 2 * config.CUTOFF_HZ:
        raise ValueError(f"Частота fs должна быть конечной и выше {2 * config.CUTOFF_HZ:g} Гц.")
    if raw_data.ndim != 1 or raw_data.size <= config.PAD_LENGTH:
        raise ValueError(f"Нужно минимум {config.PAD_LENGTH + 1} отсчёта одного канала.")
    if not np.isfinite(raw_data).all():
        raise ValueError("Сигнал содержит NaN или бесконечность.")

    # detrend удаляет прямую, а аппроксимация остатка учитывает изгиб изолинии.
    linear_corrected = detrend(raw_data, type="linear")
    time = np.linspace(-1, 1, raw_data.size)
    trend = Polynomial.fit(time, linear_corrected, deg=config.TREND_DEGREE)
    corrected = linear_corrected - trend(time)
    # На постоянной или полиномиальной записи остаются лишь ошибки округления.
    tolerance = config.ROUNDING_FACTOR * np.finfo(float).eps * np.max(np.abs(raw_data))
    if np.max(np.abs(corrected)) <= tolerance:
        return np.zeros_like(raw_data, dtype=float)

    sos = butter(config.FILTER_ORDER, config.CUTOFF_HZ, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, corrected, padlen=config.PAD_LENGTH)


def detect_events(filtered_data: np.ndarray, fs: float) -> list[dict[str, int]]:
    """Для каждого положительного R найти ближайшие локальные минимумы Q и S."""
    baseline = np.median(filtered_data)
    scale = np.max(filtered_data) - baseline
    if scale <= 0:
        return []

    r_peaks, _ = find_peaks(
        filtered_data,
        height=baseline + config.R_HEIGHT_RATIO * scale,
        prominence=config.R_PROMINENCE_RATIO * scale,
        distance=config.MIN_RR_SEC * fs,
    )
    minima, _ = find_peaks(-filtered_data)
    radius = config.QS_RADIUS_SEC * fs
    events = []
    for r in r_peaks:
        pos = np.searchsorted(minima, r)
        if pos == 0 or pos == len(minima):
            continue
        q, s = minima[pos - 1], minima[pos]
        if r - q <= radius and s - r <= radius:
            events.append({"q": int(q), "r": int(r), "s": int(s)})
    return events


def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float) -> dict:
    """Усреднить размах и временную асимметрию по полным комплексам."""
    amplitudes = []
    asymmetries = []
    for event in event_indices:
        q, r, s = event["q"], event["r"], event["s"]
        amplitudes.append(filtered_data[r] - (filtered_data[q] + filtered_data[s]) / 2)
        qr = (r - q) / fs
        rs = (s - r) / fs
        asymmetries.append((qr - rs) / (qr + rs))

    return {
        "qrs_count": len(event_indices),
        "mean_qrs_amplitude": float(np.mean(amplitudes)) if amplitudes else None,
        "qrs_asymmetry_index": float(np.mean(asymmetries)) if asymmetries else None,
    }


def process_biosignal(raw_signal_list: list, fs: float = config.DEFAULT_FS) -> dict:
    """Обработать одно отведение и вернуть данные в стандартных типах Python."""
    raw = np.asarray(raw_signal_list, dtype=float)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            filtered = filter_signal(raw, fs)
            if not np.isfinite(filtered).all():
                raise ValueError("Не удалось отфильтровать сигнал. Проверьте fs и амплитуды.")
            events = detect_events(filtered, fs)
            features = extract_features(filtered, events, fs)
    except (FloatingPointError, np.linalg.LinAlgError, OverflowError) as exc:
        raise ValueError("Проверьте диапазон амплитуд и частоту fs.") from exc
    return {
        "raw_signal": raw.tolist(),
        "filtered_signal": filtered.tolist(),
        "detected_events": events,
        "calculated_features": features,
    }
