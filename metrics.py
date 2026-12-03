from collections.abc import Callable

import numpy as np

from config import HORIZONS, TUNE_HORIZONS

Forecaster = Callable[[np.ndarray, int], np.ndarray]


def rmse(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def mae(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(np.mean(np.abs(y - y_hat)))


def r2(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float(1.0 - np.sum((y - y_hat) ** 2) / np.sum((y - np.mean(y)) ** 2))


def horizon_kpis(actual: np.ndarray, forecast: np.ndarray,
                 n_obs: int) -> dict[str, dict[str, float]]:
    result = {}
    for share in HORIZONS:
        h = int(round(share * n_obs))
        result[str(share)] = {
            "steps": h,
            "rmse":  round(rmse(actual[:h], forecast[:h]), 4),
            "mae":   round(mae(actual[:h], forecast[:h]), 4),
            "r2":    round(r2(actual[:h], forecast[:h]), 4),
        }
    return result


def rolling_rmse(y: np.ndarray, forecaster: Forecaster, h: int, origins: list[int]) -> float:
    return float(np.mean([rmse(y[k:k + h], forecaster(y[:k], h)) for k in origins]))


def tuning_rmse(y_obs: np.ndarray, forecaster: Forecaster) -> float:
    n = len(y_obs)
    errors = []
    for share in TUNE_HORIZONS:
        h = int(round(share * n))
        errors.append(rolling_rmse(y_obs, forecaster, h, list(range(n // 2, n - h + 1))))
    return float(np.mean(errors))
