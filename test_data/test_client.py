"""Загрузка учебной ЭКГ на локальный сервер и проверка его ответа."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import requests

SAMPLE = Path(__file__).with_name("raw_signal.txt")
URL = "http://127.0.0.1:8000/analyze"


def analyze():
    with SAMPLE.open("rb") as file:
        response = requests.post(URL, files={"file": file}, params={"fs": 250}, timeout=15)
    if not response.ok:
        raise RuntimeError(f"Сервер вернул {response.status_code}: {response.text}")
    result = response.json()
    assert result["status"] == "success" and result["fs"] == 250
    np.testing.assert_allclose(result["raw_signal"], np.loadtxt(SAMPLE))
    signal = np.asarray(result["filtered_signal"])
    assert signal.shape == (len(result["raw_signal"]),) and np.isfinite(signal).all()

    events = result["detected_events"]
    features = result["calculated_features"]
    assert features["qrs_count"] == len(events) == 8
    for event in events:
        q, r, s = event["q"], event["r"], event["s"]
        assert 0 < q < r < s < len(signal) - 1
        for idx in (q, s):
            assert signal[idx] < min(signal[idx - 1], signal[idx + 1])
    print(f'Найдено комплексов QRS: {features["qrs_count"]}')
    print(f'Средний размах: {features["mean_qrs_amplitude"]:.6f}')
    print(f'Индекс асимметрии: {features["qrs_asymmetry_index"]:.6f}')
    return result


def check_api():
    """Проверить выбор канала и сообщения об ошибках на работающем сервере."""
    table = "".join(f"{i};{value}\n" for i, value in enumerate(SAMPLE.read_text().splitlines()))
    response = requests.post(
        URL, files={"file": ("ecg.csv", table)}, params={"column": 1}, timeout=15
    )
    response.raise_for_status()
    np.testing.assert_allclose(response.json()["raw_signal"], np.loadtxt(SAMPLE))

    for name, body, params, code in [
        ("empty.txt", "", {}, 400),
        ("short.txt", "1\n2", {}, 400),
        ("bad.csv", "0;NaN", {"column": 1}, 400),
        ("bad.bin", "1", {}, 400),
        ("ecg.txt", "1", {"fs": 70}, 422),
        ("ecg.txt", "1", {"column": -1}, 422),
    ]:
        response = requests.post(URL, files={"file": (name, body)}, params=params, timeout=15)
        assert response.status_code == code and response.json()["status"] == "error"
    print("Проверки CSV и ответов об ошибках пройдены.")


def plot_signals(result, save):
    time = np.arange(len(result["raw_signal"])) / result["fs"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True, layout="constrained")
    for ax, key, title, color in [
        (axes[0], "raw_signal", "Исходная ЭКГ", "#536478"),
        (axes[1], "filtered_signal", "ЭКГ после удаления тренда и фильтрации", "#145873"),
    ]:
        signal = np.asarray(result[key])
        ax.plot(time, signal, color=color, linewidth=1.1)
        for name, marker, shade in [("q", "v", "#bc411c"), ("r", "o", "#008364"), ("s", "^", "#7241ba")]:
            indices = [event[name] for event in result["detected_events"]]
            ax.scatter(time[indices], signal[indices], marker=marker, color=shade,
                       s=38, label=name.upper(), zorder=3)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Амплитуда, усл. ед.")
        ax.grid(alpha=0.2)
        ax.margins(x=0.01, y=0.15)
        ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0.79, 1), frameon=False)
    axes[1].set_xlabel("Время, с")
    if save:
        output = SAMPLE.with_name("analysis.png")
        fig.savefig(output, dpi=150)
        print(f"Графики сохранены в {output}")
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Сохранить PNG без открытия окна")
    args = parser.parse_args()
    result = analyze()
    check_api()
    plot_signals(result, args.save)
