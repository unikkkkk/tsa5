import itertools
import warnings
from dataclasses import dataclass

import numpy as np
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.arima.model import ARIMA, ARIMAResults

from config import ARIMA_MAX_PQ, TEST_LJUNG_LAGS, TREND_TITLES

TRENDS_BY_D   = {0: ("c",), 1: ("n", "t"), 2: ("n",)}
TREND_DEGREES = {"ct": 1, "ctt": 2}
DEGREE_TRENDS = {1: "ct", 2: "ctt"}


@dataclass(frozen=True)
class ArimaSpec:
    order:    tuple[int, int, int]
    seasonal: tuple[int, int, int, int]
    trend:    str

    @property
    def n_arma(self) -> int:
        return self.order[0] + self.order[2] + self.seasonal[0] + self.seasonal[2]


def time_exog(spec: ArimaSpec, t: np.ndarray, scale: int) -> np.ndarray | None:
    degree = TREND_DEGREES.get(spec.trend, 0)
    return np.column_stack([(t / scale) ** k for k in range(1, degree + 1)]) if degree else None


def fit_arima(y: np.ndarray, spec: ArimaSpec) -> ARIMAResults:
    exog = time_exog(spec, np.arange(len(y), dtype=float), len(y))
    trend = "c" if spec.trend in TREND_DEGREES else spec.trend
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.filterwarnings("ignore", message="Non-(stationary|invertible) starting")
        model = ARIMA(y, exog=exog, order=spec.order, seasonal_order=spec.seasonal, trend=trend)
        return model.fit()


def forecast_arima(model: ARIMAResults, spec: ArimaSpec, history: np.ndarray, h: int) -> np.ndarray:
    scale, n = model.nobs, len(history)
    applied = model.apply(history, exog=time_exog(spec, np.arange(n, dtype=float), scale))
    future = time_exog(spec, np.arange(n, n + h, dtype=float), scale)
    return np.asarray(applied.forecast(h, exog=future))


def candidate_specs(d: int, period: int | None, trend_degree: int) -> list[ArimaSpec]:
    trends = (DEGREE_TRENDS[min(trend_degree, 2)],) if trend_degree else TRENDS_BY_D[d]
    seasonal_pq = (0, 1) if period else (0,)
    specs = []
    for p, q, sp, sq, trend in itertools.product(range(ARIMA_MAX_PQ + 1), range(ARIMA_MAX_PQ + 1),
                                                 seasonal_pq, seasonal_pq, trends):
        seasonal = (sp, 0, sq, period) if sp or sq else (0, 0, 0, 0)
        specs.append(ArimaSpec((p, d, q), seasonal, trend))
    return specs


def select_arima(y_obs: np.ndarray, d: int, period: int | None,
                 trend_degree: int) -> tuple[ArimaSpec, list[dict]]:
    grid = []
    for spec in candidate_specs(d, period, trend_degree):
        model = fit_arima(y_obs, spec)
        grid.append({"order": list(spec.order), "seasonal": list(spec.seasonal),
                     "trend": spec.trend,
                     "aic": round(float(model.aic), 3),
                     "converged": bool(model.mle_retvals["converged"])})
    grid.sort(key=lambda row: row["aic"])
    best = next(row for row in grid if row["converged"])
    return ArimaSpec(tuple(best["order"]), tuple(best["seasonal"]), best["trend"]), grid


def describe_spec(spec: ArimaSpec) -> str:
    text = "ARIMA({},{},{})".format(*spec.order)
    if spec.seasonal[3]:
        text += "({},{},{}){}".format(*spec.seasonal)
    return text + TREND_TITLES[spec.trend]


def ljung_box_p(residuals: np.ndarray, model_df: int = 0) -> float:
    table = acorr_ljungbox(residuals, lags=[TEST_LJUNG_LAGS], model_df=model_df)
    return float(table["lb_pvalue"].iloc[0])
