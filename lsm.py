import numpy as np

from metrics import tuning_rmse


def fit_polynomial(t: np.ndarray, y: np.ndarray, degree: int) -> np.ndarray:
    scale = float(np.max(np.abs(t)))
    F = np.vander(t / scale, degree + 1, increasing=True)
    c_unit = np.linalg.inv(F.T @ F) @ F.T @ y
    return c_unit / scale ** np.arange(degree + 1)


def predict_polynomial(coeffs: np.ndarray, t: np.ndarray) -> np.ndarray:
    return np.polynomial.polynomial.polyval(t, coeffs)


def polynomial_forecast(y: np.ndarray, degree: int, h: int) -> np.ndarray:
    t = np.arange(len(y) + h, dtype=float)
    return predict_polynomial(fit_polynomial(t[:len(y)], y, degree), t[len(y):])


def optimize_degree(y_obs: np.ndarray, degrees: tuple[int, ...]) -> tuple[int, dict[int, float]]:
    curve = {d: tuning_rmse(y_obs, lambda history, h: polynomial_forecast(history, d, h))
             for d in degrees}
    return min(curve, key=curve.get), curve
