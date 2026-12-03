from pathlib import Path

LAB_DIR    = Path(__file__).parent
DATA_DIR   = LAB_DIR / "data"
OUTPUT_DIR = LAB_DIR / "output"

INFLATION_FILE = DATA_DIR / "minfin_inflation.csv"

SEED = 42

SYNTH_LAB1_SIZE = 10000
SYNTH_LAB1_A2   = 5e-7
SYNTH_SIZE      = 1500
SYNTH_SIGMA     = 5.0
SYNTH_COEFFS    = (10.0, 0.0, SYNTH_LAB1_A2 * (SYNTH_LAB1_SIZE / SYNTH_SIZE) ** 2)

OBS_SHARE     = 1 / 3
HORIZONS      = (0.5, 1.0, 1.5, 2.0)
SEASON_PERIOD = 12

TUNE_HORIZONS = (0.125, 0.25, 0.375, 0.5)

EVAL_HORIZONS = (0.5, 1.0)
EVAL_ORIGINS  = 20

TEST_ADF_ALPHA  = 0.05
TEST_T_CRITICAL = 1.96
TEST_ACF_LAGS   = 36
TEST_LJUNG_LAGS = 12

WINDOW_MIN        = 3
WINDOW_DEFAULT_MA = 5
WINDOW_DEFAULT_LS = 20

LSM_DEGREES = (0, 1, 2, 3, 4)

ARIMA_MAX_PQ        = 3
ARIMA_DEFAULT_ORDER = (1, 1, 1)

SERIES_TITLES = {
    "synthetic": "Синтетичний ряд: квадратичний тренд + нормальна похибка",
    "inflation": "Місячна інфляція в Україні, %",
}

SERIES_NAMES = {
    "synthetic": "синтетичний ряд",
    "inflation": "місячна інфляція",
}

METHOD_TITLES = {
    "ma_default":    "MA, вікно 5",
    "ma_opt":        "MA, оптимальне вікно",
    "wlsm_default":  "ковзне вікно МНК, вікно 20",
    "wlsm_opt":      "ковзне вікно МНК, оптимальне вікно",
    "arima_default": "ARIMA(1,1,1)",
    "arima_opt":     "ARIMA за AIC",
    "lsm":           "поліном МНК",
}

TREND_TITLES = {
    "n":   "",
    "c":   " з константою",
    "t":   " з дрейфом",
    "ct":  " з лінійним трендом",
    "ctt": " з квадратичним трендом",
}

OUTPUT_FILES = {
    "series":             OUTPUT_DIR / "01_series.csv",
    "properties":         OUTPUT_DIR / "02_properties.json",
    "properties_chart":   OUTPUT_DIR / "03_properties.png",
    "smoothing_chart":    OUTPUT_DIR / "04_smoothing.png",
    "optimization":       OUTPUT_DIR / "05_optimization.json",
    "optimization_chart": OUTPUT_DIR / "06_optimization.png",
    "forecasts":          OUTPUT_DIR / "07_forecasts.csv",
    "forecast_synthetic": OUTPUT_DIR / "08_forecast_synthetic.png",
    "forecast_inflation": OUTPUT_DIR / "09_forecast_inflation.png",
    "kpi_table":          OUTPUT_DIR / "10_kpi.csv",
    "kpi":                OUTPUT_DIR / "11_kpi.json",
    "kpi_chart":          OUTPUT_DIR / "12_kpi.png",
}
