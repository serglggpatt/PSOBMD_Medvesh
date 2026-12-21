import unittest
from pathlib import Path

import numpy as np

from signal_processor import detect_events, extract_features, filter_signal, process_biosignal

SAMPLE = Path(__file__).resolve().parents[1] / "test_data" / "raw_signal.txt"


class SignalTests(unittest.TestCase):
    def test_quadratic_baseline(self):
        t = np.linspace(-1, 1, 500)
        result = process_biosignal(3 + 2 * t - t**2)
        np.testing.assert_allclose(result["filtered_signal"], 0, atol=1e-12)
        self.assertEqual(result["detected_events"], [])
        self.assertIsNone(result["calculated_features"]["mean_qrs_amplitude"])
        self.assertIsNone(result["calculated_features"]["qrs_asymmetry_index"])

    def test_reject_noise_without_shifting_wave(self):
        fs = 500
        t = np.arange(4 * fs) / fs
        wave = np.sin(2 * np.pi * 10 * t)
        noisy = wave + np.sin(2 * np.pi * 80 * t) + 1 + t**2
        filtered = filter_signal(noisy, fs)
        np.testing.assert_allclose(filtered[fs:-fs], wave[fs:-fs], atol=0.03)

    def test_nearest_minima_instead_of_deepest(self):
        wave = np.array([0, -4, 0, -1, 1, 6, 1, 0, -2, 0, -5, 0], dtype=float)
        self.assertEqual(detect_events(wave, 100), [{"q": 3, "r": 5, "s": 8}])

    def test_incomplete_complex(self):
        self.assertEqual(detect_events(np.array([0, 5, -1, 0]), 250), [])

    def test_amplitude_and_signed_asymmetry(self):
        wave = np.array([-1, 3, 0, -3, 0, 2, -2], dtype=float)
        events = [{"q": 0, "r": 1, "s": 3}, {"q": 3, "r": 5, "s": 6}]
        single = extract_features(wave, events[:1], 250)
        self.assertAlmostEqual(single["qrs_asymmetry_index"], -1 / 3)
        both = extract_features(wave, events, 250)
        self.assertAlmostEqual(both["mean_qrs_amplitude"], 4.75)
        self.assertAlmostEqual(both["qrs_asymmetry_index"], 0)

    def test_reference_signal(self):
        raw = np.loadtxt(SAMPLE)
        result = process_biosignal(raw)
        self.assertEqual(result["raw_signal"], raw.tolist())
        self.assertEqual(len(result["filtered_signal"]), len(raw))
        peaks = [event["r"] for event in result["detected_events"]]
        np.testing.assert_allclose(peaks, [100, 302.5, 500, 705, 910, 1102.5, 1300, 1500], atol=1)
        self.assertEqual(result["calculated_features"]["qrs_count"], 8)

    def test_invalid_input(self):
        for fs in (0, 70, float("nan"), float("inf")):
            with self.subTest(fs=fs), self.assertRaises(ValueError):
                process_biosignal(np.zeros(100), fs)
        for data in ([], [1] * 21, [float("inf")] * 100, [float("nan")] * 100):
            with self.subTest(length=len(data)), self.assertRaises(ValueError):
                process_biosignal(data)
