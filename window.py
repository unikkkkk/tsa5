from collections.abc import Callable

import numpy as np

from config import WINDOW_MIN
from lsm import fit_polynomial
from metrics import tuning_rmse

WindowForecaster = Callable[[np.ndarray, int, int], np.ndarray]


def moving_average(y: np.ndarray, w: int) -> np.ndarray:
    smooth = np.full(len(y), np.nan)
    smooth[w - 1:] = np.convolve(y, np.ones(w) / w, mode="valid")
    return smooth


def window_lsm(y: np.ndarray, w: int) -> np.ndarray:
    smooth = np.full(len(y), np.nan)
    t = np.arange(w, dtype=float)
    for k in range(w - 1, len(y)):
        intercept, slope = fit_polynomial(t, y[k - w + 1:k + 1], 1)
        smooth[k] = intercept + slope * (w - 1)
    return smooth


def ma_forecast(y: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.full(h, y[-w:].mean())


def window_lsm_forecast(y: np.ndarray, w: int, h: int) -> np.ndarray:
    intercept, slope = fit_polynomial(np.arange(w, dtype=float), y[-w:], 1)
    return intercept + slope * np.arange(w, w + h)


def optimize_window(y_obs: np.ndarray,
                    forecaster: WindowForecaster) -> tuple[int, dict[int, float]]:
    curve = {w: tuning_rmse(y_obs, lambda history, h: forecaster(history, w, h))
             for w in range(WINDOW_MIN, len(y_obs) // 2 + 1)}
    return min(curve, key=curve.get), curve
