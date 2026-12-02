"""Data layer: sanitisation, feature engineering and chronological splits.

The pipeline reproduces the cleaning decisions documented in the Energies
article (deduplication of the historian exports, plausibility filters, daily
aggregation) but keeps the native 30-min cadence, because the first PINN
version models the thermal transient instead of the daily steady state.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DataConfig

# Tag -> role mapping.  Only tags used by the model are read from the CSV.
GAS_FLOW = "GR-11-FIT-SOMA_FT_GAS-01"  # Nm3/h, general gas line
GAS_LHV = "GR-11-AIT-NG_PCI_SENS-01"  # kcal/Nm3
PULL = "extraction_ton"  # t/day
BOOST_ME = "GR-11-JIT-ME-Power-01"  # kW
BOOST_HS = "GR-11-JIT-HS-Power-01"  # kW
CEGN = "CEGN_Kcal_kgVF"  # kcal/kgVF, plant official tag
TEMPERATURE_PREFIX = "GR-11-TIT-0410TE"  # 22 crown/wall/bath thermocouples

KCAL_TO_KJ = 4.1868  # 1 kcal = 4.1868 kJ

FEATURES = ["t_hours", "pull_tph", "p_b_mw", "t_crown_c", "t_bath_c"]
TARGETS = ["q_ng_mw"]

# Regime descriptors (v0.7.0): slow state of the furnace, aggregated over the
# same causal window the backbone reads.  Appended as constant channels, they
# give the model a way to condition the level on the operating regime (booster
# duty cycle, pull and bath temperature relative to the recent past) without any
# future information and without a hand-crafted lag per input.
REGIME_FEATURES = ["boost_fraction", "pull_relative", "t_bath_relative_10k"]
BOOST_ON_MW = 0.5  # a booster circuit reading above this is considered on

COLUMN_FRIENDLY = {
    "q_ng_mw": "Natural gas power Q_NG (MW)",
    "p_b_mw": "Electric boosting power P_B (MW)",
    "pull_tph": "Glass pull (t/h)",
    "t_crown_c": "Crown temperature (degC)",
    "t_bath_c": "Bath temperature proxy (degC)",
}


@dataclass
class Standardizer:
    """Z-score scaler stored as plain numbers (no sklearn dependency)."""

    mean: dict[str, float]
    std: dict[str, float]

    def transform(self, df: pd.DataFrame, columns: list[str]) -> np.ndarray:
        return np.column_stack(
            [(df[c].to_numpy(dtype=np.float64) - self.mean[c]) / self.std[c] for c in columns]
        )

    def inverse(self, values: np.ndarray, column: str) -> np.ndarray:
        return values * self.std[column] + self.mean[column]

    @classmethod
    def fit(cls, df: pd.DataFrame, columns: list[str]) -> "Standardizer":
        mean, std = {}, {}
        for c in columns:
            values = df[c].to_numpy(dtype=np.float64)
            mean[c] = float(np.nanmean(values))
            # Guard against a constant column producing a division by zero.
            std[c] = float(np.nanstd(values)) or 1.0
        return cls(mean=mean, std=std)

    def to_json(self) -> dict[str, dict[str, float]]:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_json(cls, payload: dict[str, dict[str, float]]) -> "Standardizer":
        return cls(mean=dict(payload["mean"]), std=dict(payload["std"]))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2), encoding="utf-8")


def _temperature_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith(TEMPERATURE_PREFIX) and not c.endswith((".1", ".2"))]
    if len(cols) < 6:
        raise RuntimeError(f"Expected the {TEMPERATURE_PREFIX}* thermocouple family, found {len(cols)} columns")
    return cols


def _bands(df: pd.DataFrame, temp_cols: list[str]) -> tuple[pd.Series, pd.Series]:
    """Empirical crown / bath bands, as in the article.

    The tag dictionary does not map a thermocouple to crown, wall or bath, so the
    22 tags are ordered by their observed median and split into thirds.  The
    hottest third is the crown, the coldest third is used as the bath proxy.
    This is the same convention as the article and is explicitly *not* a
    confirmed tag-by-tag mapping.
    """
    medians = df[temp_cols].median().sort_values()
    n = len(medians)
    third = max(1, n // 3)
    bath_cols = list(medians.index[:third])
    crown_cols = list(medians.index[-third:])
    # Require at least half of each band to be present for a row to be valid.
    t_bath = df[bath_cols].mean(axis=1, skipna=True)
    t_crown = df[crown_cols].mean(axis=1, skipna=True)
    t_bath[df[bath_cols].notna().sum(axis=1) < len(bath_cols) / 2] = np.nan
    t_crown[df[crown_cols].notna().sum(axis=1) < len(crown_cols) / 2] = np.nan
    return t_crown, t_bath


def load_raw(cfg: DataConfig) -> pd.DataFrame:
    """Read the historian export and sanitise it (30-min cadence preserved)."""
    header = pd.read_csv(cfg.raw_path, nrows=0)
    temp_cols = [c for c in header.columns if c.startswith(TEMPERATURE_PREFIX)]
    usecols = ["Tempo", GAS_FLOW, GAS_LHV, PULL, BOOST_ME, BOOST_HS, CEGN, *temp_cols]
    df = pd.read_csv(cfg.raw_path, usecols=usecols, low_memory=False)
    df["Tempo"] = pd.to_datetime(df["Tempo"], errors="coerce")
    df = df.dropna(subset=["Tempo"])

    # (i) deduplication: keep the most complete record for each timestamp.
    df["_completeness"] = df.notna().sum(axis=1)
    df = (
        df.sort_values(["Tempo", "_completeness"])
        .drop_duplicates(subset=["Tempo"], keep="last")
        .drop(columns="_completeness")
        .sort_values("Tempo")
        .reset_index(drop=True)
    )

    df = df.rename(
        columns={
            GAS_FLOW: "gas_nm3h",
            GAS_LHV: "lhv_kcal_nm3",
            PULL: "pull_tpd",
            BOOST_ME: "boost_me_kw",
            BOOST_HS: "boost_hs_kw",
            CEGN: "cegn_official",
        }
    )

    # (ii) physically implausible readings -> missing.
    lo, hi = cfg.lhv_bounds
    df.loc[~df["lhv_kcal_nm3"].between(lo, hi), "lhv_kcal_nm3"] = np.nan
    df.loc[df["gas_nm3h"] < 0, "gas_nm3h"] = np.nan
    lo, hi = cfg.pull_bounds
    df.loc[~df["pull_tpd"].between(lo, hi), "pull_tpd"] = np.nan
    lo, hi = cfg.temp_bounds
    df[temp_cols] = df[temp_cols].mask(~df[temp_cols].apply(lambda s: s.between(lo, hi)))
    for c in ["boost_me_kw", "boost_hs_kw"]:
        df.loc[df[c] < 0, c] = np.nan
    return df, temp_cols


def build_frame(cfg: DataConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return the model-ready frame plus a small diagnostics dictionary."""
    df, temp_cols = load_raw(cfg)

    # Regular 30-min grid so that dT/dt is well defined.
    df = df.set_index("Tempo").sort_index()
    df = df[~df.index.duplicated(keep="last")].resample("30min").mean()

    diagnostics: dict[str, object] = {
        "rows_raw_window": int(len(df)),
        "band_assignment": {},
    }

    t_crown, t_bath = _bands(df, temp_cols)
    df["t_crown_c"] = t_crown
    df["t_bath_c"] = t_bath
    medians = df[temp_cols].median().sort_values()
    third = max(1, len(medians) // 3)
    diagnostics["band_assignment"] = {
        "crown": list(medians.index[-third:]),
        "bath": list(medians.index[:third]),
    }

    # Physical quantities.
    df["q_ng_mw"] = df["gas_nm3h"] * df["lhv_kcal_nm3"] * KCAL_TO_KJ / 3600.0 / 1000.0
    # Missing boosting readings mean the circuit is off (it is off ~70% of the
    # time); interpolation is not meaningful for a switching load.
    df[["boost_me_kw", "boost_hs_kw"]] = df[["boost_me_kw", "boost_hs_kw"]].fillna(0.0)
    df["p_b_mw"] = (df["boost_me_kw"] + df["boost_hs_kw"]) / 1000.0
    df["pull_tph"] = df["pull_tpd"] / 24.0

    # Slowly varying signals: bridge short sensor gaps only.
    limit = int(round(cfg.interp_limit_hours * 2))
    for c in ["pull_tph", "t_crown_c", "t_bath_c"]:
        df[c] = df[c].interpolate(method="time", limit=limit, limit_area="inside")

    # Temperature smoothing: a 5-sample (2.5 h) rolling median removes
    # thermocouple noise without touching the diurnal/multi-day trend that the
    # physics term needs.
    if cfg.temp_smooth_samples > 1:
        df["t_bath_c"] = df["t_bath_c"].rolling(cfg.temp_smooth_samples, center=True, min_periods=1).median()
        df["t_crown_c"] = df["t_crown_c"].rolling(cfg.temp_smooth_samples, center=True, min_periods=1).median()

    df = df.replace([np.inf, -np.inf], np.nan)
    # A firing furnace cannot consume (almost) no gas: near-zero readings are
    # historian dropouts, not operation.
    df.loc[df["q_ng_mw"] < cfg.min_q_ng_mw, "q_ng_mw"] = np.nan
    required = ["q_ng_mw", "pull_tph", "p_b_mw", "t_crown_c", "t_bath_c"]
    n_before = len(df)
    df = df.dropna(subset=required).copy()
    diagnostics["rows_complete"] = int(len(df))
    diagnostics["rows_dropped_missing"] = int(n_before - len(df))

    t0 = df.index.min()
    df["t_hours"] = (df.index - t0).total_seconds() / 3600.0
    df = df.reset_index().rename(columns={"Tempo": "ts"})

    if len(df) < 500:
        raise RuntimeError(f"Only {len(df)} usable 30-min samples after cleaning; check the input file")

    # Recomputed specific gas consumption, for comparison with the official tag.
    df["sngc_kcal_kg"] = df["q_ng_mw"] * 3600.0 * 1000.0 / KCAL_TO_KJ / (df["pull_tph"] * 1000.0)
    diagnostics["median_q_ng_mw"] = float(df["q_ng_mw"].median())
    diagnostics["median_pull_tph"] = float(df["pull_tph"].median())
    diagnostics["median_p_b_mw"] = float(df["p_b_mw"].median())
    diagnostics["median_t_bath_c"] = float(df["t_bath_c"].median())
    diagnostics["median_t_crown_c"] = float(df["t_crown_c"].median())
    diagnostics["start"] = str(df["ts"].min())
    diagnostics["end"] = str(df["ts"].max())
    return df, diagnostics


def finite_difference_per_hour(
    values: np.ndarray,
    t_hours: np.ndarray | None = None,
    dt_hours: float = 0.5,
) -> np.ndarray:
    """``d/dt`` of a measured series, in units per hour.

    Central differences on the sampled series (one-sided at the ends), i.e. the
    same stencil used by ``np.gradient``.  It replaces the autograd branch of
    v0.1.0, which differentiated the network's *reconstructed* bath temperature
    and therefore mixed the reconstruction error into the energy balance.

    The truncation error is O(dt^2), so refining the cadence must make it
    converge; ``tests/test_data.py`` checks exactly that on a known sinusoid.
    """
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2:
        return np.zeros_like(values)
    if t_hours is None:
        t_hours = np.arange(values.size, dtype=np.float64) * dt_hours
    else:
        t_hours = np.asarray(t_hours, dtype=np.float64)
    return np.gradient(values, t_hours)


def regime_window_features(
    p_b_mw: np.ndarray,
    pull_tph: np.ndarray,
    t_bath_c: np.ndarray,
    window_length: int,
) -> np.ndarray:
    """Slow regime descriptors of every causal window, shape ``(N, 3)``.

    Row ``k`` describes the window that *ends* at sample ``k + window_length - 1``:

    * ``boost_fraction`` -- share of the window with ``P_B > 0.5 MW``, in [0, 1];
    * ``pull_relative`` -- ``pull(end) / mean(pull in window) - 1``, clipped to
      [-1, 1]; how hard the furnace is pulling compared with its own recent past;
    * ``t_bath_relative_10k`` -- ``(T_bath(end) - mean(T_bath in window)) / 10 K``,
      clipped to [-3, 3]; whether the bath is heating or cooling.

    All three are dimensionless and already O(1), so they are appended to the
    standardised features without a second scaler.  Every aggregate uses only
    samples at or before the window end (the prediction target), so the
    descriptors stay causal even though they are broadcast over the window.
    """
    if window_length < 1:
        raise ValueError("window_length must be >= 1")
    arrays = [np.asarray(v, dtype=np.float64) for v in (p_b_mw, pull_tph, t_bath_c)]
    if any(a.size < window_length for a in arrays):
        raise ValueError("series shorter than window_length")
    p_b, pull, t_bath = (np.lib.stride_tricks.sliding_window_view(a, window_length) for a in arrays)
    boost_fraction = np.mean(p_b > BOOST_ON_MW, axis=1)
    pull_mean = pull.mean(axis=1)
    pull_relative = np.clip(pull[:, -1] / np.maximum(pull_mean, 1e-6) - 1.0, -1.0, 1.0)
    t_relative = np.clip((t_bath[:, -1] - t_bath.mean(axis=1)) / 10.0, -3.0, 3.0)
    return np.column_stack([boost_fraction, pull_relative, t_relative])


def temporal_split(df: pd.DataFrame, cfg: DataConfig) -> dict[str, pd.DataFrame]:
    """Chronological split with a small embargo to avoid leakage.

    Adjacent 30-min samples are strongly autocorrelated, so the rows right at
    each boundary are dropped from the following split (embargo).
    """
    n = len(df)
    n_train = int(n * cfg.train_frac)
    n_val = int(n * cfg.val_frac)
    embargo = 6  # 3 h
    train = df.iloc[:n_train]
    val = df.iloc[n_train + embargo : n_train + n_val]
    test = df.iloc[n_train + n_val + embargo :]
    return {"train": train.copy(), "val": val.copy(), "test": test.copy()}
