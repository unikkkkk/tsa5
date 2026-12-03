import numpy as np
from statsmodels.tsa.stattools import acf, adfuller, pacf

from config import TEST_ACF_LAGS, TEST_ADF_ALPHA, TEST_T_CRITICAL


def adf_test(y: np.ndarray, regression: str) -> dict[str, float]:
    stat, p_value, *_ = adfuller(y, regression=regression, autolag="AIC")
    return {"stat": round(float(stat), 4), "p_value": round(float(p_value), 4)}


def choose_differencing(y: np.ndarray) -> tuple[int, dict[str, dict]]:
    tests = {f"diff{d}": {reg: adf_test(np.diff(y, n=d), reg) for reg in ("c", "ct")}
             for d in range(3)}
    d = next((i for i in range(3) if min(tests[f"diff{i}"]["c"]["p_value"],
                                          tests[f"diff{i}"]["ct"]["p_value"]) < TEST_ADF_ALPHA), 2)
    return d, tests


def trend_test(y: np.ndarray) -> dict[str, float | bool]:
    t = np.arange(len(y), dtype=float) - (len(y) - 1) / 2
    slope = float(t @ (y - y.mean()) / (t @ t))
    residuals = y - y.mean() - slope * t
    se = float(np.sqrt(residuals @ residuals / (len(y) - 2) / (t @ t)))
    return {"slope": round(slope, 6), "t_stat": round(slope / se, 3),
            "significant": bool(abs(slope / se) > TEST_T_CRITICAL)}


def seasonal_check(y: np.ndarray, d: int, period: int | None) -> dict[str, float | bool]:
    if period is None:
        return {"period": None, "acf": None, "bound": None, "seasonal": False}
    z = np.diff(y, n=d)
    value = float(acf(z, nlags=period)[period])
    bound = 1.96 / np.sqrt(len(z))
    return {"period": period, "acf": round(value, 4), "bound": round(float(bound), 4),
            "seasonal": bool(abs(value) > bound)}


def moments(x: np.ndarray) -> dict[str, float]:
    centered = x - x.mean()
    std = float(x.std())
    return {
        "mean":            round(float(x.mean()), 4),
        "std":             round(std, 4),
        "skewness":        round(float(np.mean(centered ** 3) / std ** 3), 4),
        "excess_kurtosis": round(float(np.mean(centered ** 4) / std ** 4 - 3), 4),
    }


def describe_series(y: np.ndarray, n_obs: int, period: int | None,
                    ideal: np.ndarray | None) -> dict:
    obs = y[:n_obs]
    d, tests = choose_differencing(obs)
    result = {
        "n_total": int(len(y)),
        "n_obs":   int(n_obs),
        "obs":     moments(obs),
        "adf_obs": tests,
        "d":       d,
        "trend":   trend_test(obs),
        "season":  seasonal_check(obs, d, period),
    }
    if ideal is not None:
        result["noise_obs"] = moments(obs - ideal[:n_obs])
    return result


def correlograms(y: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
    z = np.diff(y, n=d)
    lags = min(TEST_ACF_LAGS, len(z) // 2 - 1)
    return acf(z, nlags=lags), pacf(z, nlags=lags)
