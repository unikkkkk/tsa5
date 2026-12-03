import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import pandas as pd

from config import (EVAL_HORIZONS, HORIZONS, METHOD_TITLES, OUTPUT_DIR, OUTPUT_FILES,
                    SEASON_PERIOD, SEED, SERIES_NAMES, SERIES_TITLES)
from data import build_synthetic, load_inflation
from arima import ArimaSpec, describe_spec
from forecast import Experiment, quality_report, run_experiment
from properties import correlograms
from window import moving_average, window_lsm

METHOD_STYLES = {
    "ma_default":    ("#ffb74d", "--", 1.5),
    "ma_opt":        ("#4caf50", "-.", 1.5),
    "wlsm_default":  ("#ce93d8", "--", 1.5),
    "wlsm_opt":      ("#8e24aa", "-", 1.5),
    "arima_default": ("#90caf9", ":", 1.8),
    "arima_opt":     ("#3a7bd5", "-", 3.5),
    "lsm":           ("#e53935", (0, (6, 3)), 1.5),
}

ARIMA_LABELS = {"arima_default": ("arima_default", ""), "arima_opt": ("arima", " за AIC")}


def _method_label(exp: Experiment, method: str) -> str:
    if method in ARIMA_LABELS:
        key, suffix = ARIMA_LABELS[method]
        return exp.optimization[key] + suffix
    return METHOD_TITLES[method]


def _save_json(payload: dict, key: str) -> None:
    OUTPUT_FILES[key].write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES[key]}")


def _save_csv(df: pd.DataFrame, key: str) -> None:
    df.to_csv(str(OUTPUT_FILES[key]), sep=";", index=False, encoding="utf-8")
    print(f"[OK] Saved {OUTPUT_FILES[key]} ({len(df)} rows)")


def _save_plot(fig: plt.Figure, key: str) -> None:
    fig.tight_layout()
    fig.savefig(str(OUTPUT_FILES[key]), dpi=150)
    plt.close(fig)
    print(f"[OK] Saved {OUTPUT_FILES[key]}")


def _xlabel(exp: Experiment) -> str:
    return "t" if exp.series.key == "synthetic" else "дата"


def _save_series(experiments: list[Experiment]) -> None:
    frames = [pd.DataFrame({"series": e.series.key, "x": e.series.x, "y": e.series.y.round(4),
                            "ideal": None if e.series.ideal is None else e.series.ideal.round(4),
                            "observed": np.arange(len(e.series.y)) < e.n_obs})
              for e in experiments]
    _save_csv(pd.concat(frames, ignore_index=True), "series")


def _plot_properties(experiments: list[Experiment]) -> None:
    fig, axes = plt.subplots(len(experiments), 3, figsize=(14, 7.5),
                             gridspec_kw={"width_ratios": [2, 1, 1]})
    for row, exp in zip(axes, experiments):
        s, d = exp.series, exp.props["d"]
        row[0].plot(s.x, s.y, color="#9e9e9e", linewidth=0.7)
        row[0].axvspan(s.x[0], s.x[exp.n_obs - 1], color="#3a7bd5", alpha=0.1,
                       label="інтервал спостереження")
        row[0].set_title(SERIES_TITLES[s.key], fontsize=10)
        row[0].set_xlabel(_xlabel(exp)); row[0].set_ylabel("y"); row[0].legend(loc="upper left")
        bound = 1.96 / np.sqrt(exp.n_obs - d)
        for ax, values, name in zip(row[1:], correlograms(s.y[:exp.n_obs], d), ("ACF", "PACF")):
            ax.bar(np.arange(len(values)), values, color="#3a7bd5", width=0.6)
            ax.axhline(bound, color="#e53935", linestyle="--", linewidth=0.8)
            ax.axhline(-bound, color="#e53935", linestyle="--", linewidth=0.8)
            ax.set_title(f"{name}, різниця порядку d = {d}", fontsize=10)
            ax.set_xlabel("лаг"); ax.set_ylabel(name)
    _save_plot(fig, "properties_chart")


def _plot_smoothing(experiments: list[Experiment]) -> None:
    fig, axes = plt.subplots(len(experiments), 1, figsize=(12, 7.5))
    for ax, exp in zip(axes, experiments):
        x, y = exp.series.x[:exp.n_obs], exp.series.y[:exp.n_obs]
        w_ma, w_lsm = exp.optimization["ma_window"], exp.optimization["wlsm_window"]
        ax.plot(x, y, color="#9e9e9e", linewidth=0.8, label="дані")
        ax.plot(x, moving_average(y, w_ma), color="#4caf50", linewidth=1.6,
                label=f"MA, вікно {w_ma}")
        ax.plot(x, window_lsm(y, w_lsm), color="#8e24aa", linewidth=1.4,
                label=f"ковзне вікно МНК, вікно {w_lsm}")
        if exp.series.ideal is not None:
            ax.plot(x, exp.series.ideal[:exp.n_obs], color="#e53935", linewidth=1.2,
                    linestyle="--", label="ідеальний тренд")
        ax.set_title(f"Згладжування в інтервалі спостереження, {SERIES_NAMES[exp.series.key]}",
                     fontsize=10)
        ax.set_xlabel(_xlabel(exp)); ax.set_ylabel("y"); ax.legend(fontsize=8)
    _save_plot(fig, "smoothing_chart")


def _save_optimization(experiments: list[Experiment]) -> None:
    payload = {}
    for exp in experiments:
        opt = dict(exp.optimization)
        opt["arima_grid"] = opt["arima_grid"][:10]
        payload[exp.series.key] = opt
    _save_json(payload, "optimization")


def _plot_optimization(experiments: list[Experiment]) -> None:
    fig, axes = plt.subplots(len(experiments), 3, figsize=(14, 7.5))
    for row, exp in zip(axes, experiments):
        opt, name = exp.optimization, SERIES_NAMES[exp.series.key].capitalize()
        for key, color, label in (("ma_curve", "#4caf50", "MA"),
                                  ("wlsm_curve", "#8e24aa", "ковзне вікно МНК")):
            row[0].plot(list(opt[key]), list(opt[key].values()), color=color, label=label)
        row[0].set_ylim(0, 4 * min(min(opt["ma_curve"].values()), min(opt["wlsm_curve"].values())))
        row[0].set_title(f"{name}: RMSE ковзної валідації від вікна", fontsize=10)
        row[0].set_xlabel("розмір вікна w"); row[0].set_ylabel("RMSE"); row[0].legend()
        degrees = list(opt["degree_curve"])
        row[1].plot(degrees, list(opt["degree_curve"].values()), "o-", color="#e53935")
        row[1].set_xticks(degrees)
        row[1].set_title(f"{name}: RMSE валідації від ступеня МНК", fontsize=10)
        row[1].set_xlabel("ступінь полінома"); row[1].set_ylabel("RMSE")
        top = [r for r in opt["arima_grid"] if r["converged"]][:8]
        labels = [describe_spec(ArimaSpec(tuple(r["order"]), tuple(r["seasonal"]), r["trend"]))[5:]
                  for r in top]
        row[2].barh(labels[::-1], [r["aic"] for r in top][::-1], color="#3a7bd5")
        row[2].set_xlim(top[0]["aic"] - 5, top[-1]["aic"] + 3)
        row[2].xaxis.set_major_locator(MaxNLocator(5, integer=True))
        row[2].set_title(f"{name}: 8 кращих ARIMA", fontsize=10)
        row[2].set_xlabel("AIC (вісь не з нуля)"); row[2].tick_params(axis="y", labelsize=7)
    _save_plot(fig, "optimization_chart")


def _save_forecasts(experiments: list[Experiment]) -> None:
    frames = []
    for exp in experiments:
        h = len(next(iter(exp.forecasts.values())))
        df = pd.DataFrame({"series": exp.series.key, "step": np.arange(1, h + 1),
                           "x": exp.series.x[exp.n_obs:exp.n_obs + h],
                           "actual": exp.series.y[exp.n_obs:exp.n_obs + h].round(4)})
        for key, values in exp.forecasts.items():
            df[key] = values.round(4)
        frames.append(df)
    _save_csv(pd.concat(frames, ignore_index=True), "forecasts")


def _plot_forecast(exp: Experiment, key: str) -> None:
    s, n = exp.series, exp.n_obs
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.plot(s.x[:n], s.y[:n], color="#616161", linewidth=0.8, label="інтервал спостереження")
    ax.plot(s.x[n:], s.y[n:], color="#bdbdbd", linewidth=0.8, label="фактичні дані (контроль)")
    for method, values in exp.forecasts.items():
        color, style, width = METHOD_STYLES[method]
        ax.plot(s.x[n:n + len(values)], values, color=color, linestyle=style, linewidth=width,
                label=_method_label(exp, method))
    low, high = s.y.min(), s.y.max()
    margin = 0.15 * (high - low)
    ax.set_ylim(low - margin, high + margin)
    for share in HORIZONS:
        x_line = s.x[min(n + int(round(share * n)) - 1, len(s.x) - 1)]
        ax.axvline(x_line, color="#9e9e9e", linestyle=":", linewidth=0.9)
        ax.text(x_line, high + 0.5 * margin, f"{share:.1f}n ".replace(".", ","), ha="right",
                fontsize=8, color="#616161")
    ax.set_title(f"Екстраполяція на 0,5-2,0 інтервалу спостереження n, {SERIES_NAMES[s.key]}",
                 fontsize=11)
    ax.set_xlabel(_xlabel(exp)); ax.set_ylabel("y"); ax.legend(fontsize=8, loc="upper left")
    _save_plot(fig, key)


def _format_log_axis(ax: plt.Axes) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _plot_kpi(experiments: list[Experiment], kpis: dict) -> None:
    fig, axes = plt.subplots(2, len(experiments), figsize=(13, 9.5))
    for col, exp in enumerate(experiments):
        kpi, top, bottom = kpis[exp.series.key], axes[0, col], axes[1, col]
        curves = {m: [item["forecast"][str(s)]["rmse"] for s in HORIZONS]
                  for m, item in kpi["methods"].items()}
        for method, values in curves.items():
            color, style, _ = METHOD_STYLES[method]
            top.plot(HORIZONS, values, marker="o", color=color, linestyle=style,
                     label=_method_label(exp, method))
        top.set_xticks(HORIZONS, [f"{s:.1f}".replace(".", ",") for s in HORIZONS])
        all_values = np.concatenate(list(curves.values()))
        if all_values.max() / all_values.min() > 10:
            _format_log_axis(top)
        top.set_title(f"{SERIES_NAMES[exp.series.key].capitalize()}: прогноз з кінця вікна",
                      fontsize=10)
        top.set_xlabel("горизонт, частка n"); top.set_ylabel("RMSE"); top.legend(fontsize=7)
        methods = list(kpi["methods"])
        x = np.arange(len(methods))
        for offset, share, color in zip((-0.2, 0.2), EVAL_HORIZONS, ("#9e9e9e", "#3a7bd5")):
            heights = [kpi["rolling"][str(share)][m] for m in methods]
            bottom.bar(x + offset, heights, width=0.4, color=color,
                       label=f"горизонт {share:.1f}n".replace(".", ","))
        bottom.set_xticks(x, [_method_label(exp, m) for m in methods], rotation=30, ha="right",
                          fontsize=7)
        _format_log_axis(bottom)
        origins = kpi["rolling"][str(EVAL_HORIZONS[0])]["origins"]
        bottom.set_title(f"Середня RMSE за {origins} ковзними початками прогнозу", fontsize=10)
        bottom.set_ylabel("RMSE, логарифмічна шкала"); bottom.legend(fontsize=8)
    _save_plot(fig, "kpi_chart")


def _print_summary(experiments: list[Experiment], kpis: dict) -> None:
    print("\nSummary")
    for exp in experiments:
        opt, methods = exp.optimization, kpis[exp.series.key]["methods"]
        best = min(methods, key=lambda m: methods[m]["forecast"]["2.0"]["rmse"])
        print(f"  {exp.series.key}: n_obs={exp.n_obs} d={exp.props['d']} "
              f"MA w={opt['ma_window']} window LSM w={opt['wlsm_window']} "
              f"LSM degree={opt['lsm_degree']} ARIMA {opt['arima_spec']} "
              f"({opt['arima_converged']}/{opt['arima_fits']} converged)")
        rolling = kpis[exp.series.key]["rolling"]["0.5"]
        best_rolling = min(methods, key=lambda m: rolling[m])
        print(f"    best at 2n: {best} RMSE={methods[best]['forecast']['2.0']['rmse']}, "
              f"best rolling 0.5n: {best_rolling} RMSE={rolling[best_rolling]}")
    print("Output files:")
    for path in OUTPUT_FILES.values():
        if isinstance(path, Path) and path.exists():
            print(f"  [OK] {path}")


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("[INFO] Fitting synthetic series")
    experiments = [run_experiment(build_synthetic(rng), None)]
    print("[INFO] Fitting inflation series")
    experiments.append(run_experiment(load_inflation(), SEASON_PERIOD))

    _save_series(experiments)
    _save_json({e.series.key: e.props for e in experiments}, "properties")
    _plot_properties(experiments)
    _plot_smoothing(experiments)
    _save_optimization(experiments)
    _plot_optimization(experiments)

    kpis = {e.series.key: quality_report(e) for e in experiments}
    _save_forecasts(experiments)
    _plot_forecast(experiments[0], "forecast_synthetic")
    _plot_forecast(experiments[1], "forecast_inflation")
    rows = [{"series": key, "scheme": "single", "method": method, "horizon": float(share), **values}
            for key, kpi in kpis.items() for method, item in kpi["methods"].items()
            for share, values in item["forecast"].items()]
    rows += [{"series": key, "scheme": "rolling", "method": method, "horizon": float(share),
              "steps": int(round(float(share) * kpi["n_obs"])), "rmse": value}
             for key, kpi in kpis.items() for share, item in kpi["rolling"].items()
             for method, value in item.items() if method != "origins"]
    _save_csv(pd.DataFrame(rows), "kpi_table")
    _save_json(kpis, "kpi")
    _plot_kpi(experiments, kpis)

    _print_summary(experiments, kpis)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
