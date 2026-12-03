from dataclasses import dataclass

import numpy as np

from arima import ArimaSpec, describe_spec, fit_arima, forecast_arima, ljung_box_p, select_arima
from config import (ARIMA_DEFAULT_ORDER, EVAL_HORIZONS, EVAL_ORIGINS, HORIZONS, LSM_DEGREES,
                    OBS_SHARE, SYNTH_COEFFS, WINDOW_DEFAULT_LS, WINDOW_DEFAULT_MA)
from data import Series
from lsm import fit_polynomial, optimize_degree, polynomial_forecast
from metrics import Forecaster, horizon_kpis, r2, rmse, rolling_rmse
from properties import describe_series
from window import ma_forecast, optimize_window, window_lsm_forecast


@dataclass(frozen=True)
class Experiment:
    series:       Series
    n_obs:        int
    props:        dict
    optimization: dict
    forecasters:  dict[str, Forecaster]
    forecasts:    dict[str, np.ndarray]
    in_sample:    dict[str, np.ndarray]
    arima_df:     dict[str, int]


def _optimize(y_obs: np.ndarray, props: dict, period: int | None) -> tuple[dict, ArimaSpec]:
    w_ma, ma_curve = optimize_window(y_obs, ma_forecast)
    w_lsm, wlsm_curve = optimize_window(y_obs, window_lsm_forecast)
    degree, degree_curve = optimize_degree(y_obs, LSM_DEGREES)
    seasonal_period = period if props["season"]["seasonal"] else None
    trend_degree = degree if props["d"] == 0 and props["trend"]["significant"] else 0
    spec, grid = select_arima(y_obs, props["d"], seasonal_period, trend_degree)
    optimization = {
        "ma_window":       w_ma,
        "wlsm_window":     w_lsm,
        "lsm_degree":      degree,
        "arima":           describe_spec(spec),
        "arima_spec":      {"order": list(spec.order), "seasonal": list(spec.seasonal),
                            "trend": spec.trend},
        "arima_converged": sum(row["converged"] for row in grid),
        "arima_fits":      len(grid),
        "ma_curve":        {w: round(v, 4) for w, v in ma_curve.items()},
        "wlsm_curve":      {w: round(v, 4) for w, v in wlsm_curve.items()},
        "degree_curve":    {d: round(v, 4) for d, v in degree_curve.items()},
        "arima_grid":      grid,
    }
    return optimization, spec


def _build_forecasters(y_obs: np.ndarray, optimization: dict,
                       spec: ArimaSpec) -> tuple[dict[str, Forecaster], dict]:
    default_spec = ArimaSpec(ARIMA_DEFAULT_ORDER, (0, 0, 0, 0), "n")
    arima_models = {"arima_default": (fit_arima(y_obs, default_spec), default_spec),
                    "arima_opt": (fit_arima(y_obs, spec), spec)}
    windows = {"ma_default": (ma_forecast, WINDOW_DEFAULT_MA),
               "ma_opt": (ma_forecast, optimization["ma_window"]),
               "wlsm_default": (window_lsm_forecast, WINDOW_DEFAULT_LS),
               "wlsm_opt": (window_lsm_forecast, optimization["wlsm_window"])}
    forecasters = {key: (lambda hist, h, f=f, w=w: f(hist, w, h))
                   for key, (f, w) in windows.items()}
    for key, (model, model_spec) in arima_models.items():
        forecasters[key] = lambda hist, h, m=model, s=model_spec: forecast_arima(m, s, hist, h)
    degree = optimization["lsm_degree"]
    forecasters["lsm"] = lambda hist, h: polynomial_forecast(hist, degree, h)
    return forecasters, arima_models


def run_experiment(series: Series, period: int | None) -> Experiment:
    n_obs = int(round(len(series.y) * OBS_SHARE))
    y_obs = series.y[:n_obs]
    h = int(round(max(HORIZONS) * n_obs))
    start = n_obs // 2
    props = describe_series(series.y, n_obs, period, series.ideal)
    optimization, spec = _optimize(y_obs, props, period)
    forecasters, arima_models = _build_forecasters(y_obs, optimization, spec)
    optimization["arima_default"] = describe_spec(arima_models["arima_default"][1])
    forecasts = {key: f(y_obs, h) for key, f in forecasters.items()}
    in_sample = {key: np.array([f(y_obs[:k], 1)[0] for k in range(start, n_obs)])
                 for key, f in forecasters.items() if key not in arima_models}
    for key, (model, _) in arima_models.items():
        in_sample[key] = np.asarray(model.fittedvalues)[start:]
    arima_df = {key: model_spec.n_arma for key, (_, model_spec) in arima_models.items()}
    return Experiment(series, n_obs, props, optimization, forecasters, forecasts, in_sample,
                      arima_df)


def _rolling_kpis(exp: Experiment) -> dict[str, dict[str, float]]:
    y, n = exp.series.y, exp.n_obs
    result = {}
    for share in EVAL_HORIZONS:
        h = int(round(share * n))
        origins = np.unique(np.linspace(n, len(y) - h, EVAL_ORIGINS).astype(int)).tolist()
        result[str(share)] = {key: round(rolling_rmse(y, f, h, origins), 4)
                              for key, f in exp.forecasters.items()}
        result[str(share)]["origins"] = len(origins)
    return result


def _verification(exp: Experiment) -> dict:
    y, ideal, n = exp.series.y, exp.series.ideal, exp.n_obs
    t = np.arange(len(y), dtype=float)
    steps = {str(s): int(round(s * n)) for s in HORIZONS}
    ideal_rmse = {key: {s: round(rmse(ideal[n:n + h], f[:h]), 4) for s, h in steps.items()}
                  for key, f in exp.forecasts.items()}
    return {
        "target_coeffs":  list(SYNTH_COEFFS),
        "quadratic_full": fit_polynomial(t, y, 2).tolist(),
        "lsm_obs":        fit_polynomial(t[:n], y[:n], exp.optimization["lsm_degree"]).tolist(),
        "ideal_line_obs": fit_polynomial(t[:n], ideal[:n], 1).tolist(),
        "rmse_vs_ideal":  ideal_rmse,
    }


def quality_report(exp: Experiment) -> dict:
    y = exp.series.y
    actual = y[exp.n_obs:]
    fit_part = y[exp.n_obs // 2:exp.n_obs]
    report = {}
    for key, forecast in exp.forecasts.items():
        residuals = fit_part - exp.in_sample[key]
        report[key] = {
            "fit": {"rmse": round(rmse(fit_part, exp.in_sample[key]), 4),
                    "r2": round(r2(fit_part, exp.in_sample[key]), 4),
                    "ljung_box_p": round(ljung_box_p(residuals, exp.arima_df.get(key, 0)), 4)},
            "forecast": horizon_kpis(actual, forecast, exp.n_obs),
        }
    result = {"n_obs": exp.n_obs, "methods": report, "rolling": _rolling_kpis(exp)}
    if exp.series.ideal is not None:
        result["verification"] = _verification(exp)
    return result
