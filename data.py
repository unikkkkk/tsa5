from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import INFLATION_FILE, SYNTH_COEFFS, SYNTH_SIGMA, SYNTH_SIZE


@dataclass(frozen=True)
class Series:
    key:   str
    x:     np.ndarray
    y:     np.ndarray
    ideal: np.ndarray | None


def build_synthetic(rng: np.random.Generator) -> Series:
    t = np.arange(SYNTH_SIZE, dtype=float)
    ideal = np.polynomial.polynomial.polyval(t, SYNTH_COEFFS)
    y = ideal + rng.normal(0.0, SYNTH_SIGMA, SYNTH_SIZE)
    return Series("synthetic", t, y, ideal)


def load_inflation() -> Series:
    if not INFLATION_FILE.exists():
        raise FileNotFoundError(f"{INFLATION_FILE} missing, copy it from lab1/data")
    df = pd.read_csv(INFLATION_FILE, sep=";")
    dates = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1)).to_numpy()
    return Series("inflation", dates, df["cpi_mom"].to_numpy(dtype=float) - 100.0, None)
