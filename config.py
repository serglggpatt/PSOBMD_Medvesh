"""Настройки сервера и обработки ЭКГ для варианта 8."""

HOST = "127.0.0.1"
PORT = 8000
MAX_FILE_BYTES = 5 * 1024 * 1024

DEFAULT_FS = 250.0  # Гц
CUTOFF_HZ = 35.0
FILTER_ORDER = 6
TREND_DEGREE = 2
ROUNDING_FACTOR = 100
# Длина дополнения по краям для sosfiltfilt и ФНЧ чётного порядка.
PAD_LENGTH = 3 * (FILTER_ORDER + 1)

R_HEIGHT_RATIO = 0.45
R_PROMINENCE_RATIO = 0.35
MIN_RR_SEC = 0.25
QS_RADIUS_SEC = 0.10
