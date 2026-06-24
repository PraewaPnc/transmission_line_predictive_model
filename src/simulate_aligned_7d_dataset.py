"""Simulate an aligned 7-day fault-to-failure dataset.

The original generated data had labels that were not tied to maintenance dates.
This script rebuilds the aligned dataset in a reproducible way:

1. Estimate each asset's degradation pressure from component lifetime, age,
   health index, fault history, environment, and weather stress.
2. Select failure events using that pressure while calibrating to a requested
   positive-row rate.
3. Set maintenance_date, event_occurred, maintenance_period_days, and
   fault_to_failure_flag so they are internally consistent.

The result is still synthetic. It is intended to make the ML workflow coherent,
not to replace real maintenance/failure records.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
TABLES_DIR = ROOT / "outputs" / "tables"

SOURCE_PATH = DATA_DIR / "training_dataset.csv"
ALIGNED_TRAINING_PATH = DATA_DIR / "training_dataset_aligned_7d.csv"
ALIGNED_MAINTENANCE_PATH = DATA_DIR / "transmission_line_maintenance_data_aligned_7d.csv"
SUMMARY_PATH = TABLES_DIR / "aligned_7d_dataset_summary.csv"
LIFETIME_ASSUMPTIONS_PATH = TABLES_DIR / "component_lifetime_assumptions.csv"

TARGET = "fault_to_failure_flag"
HORIZON_DAYS = 7
TARGET_POSITIVE_RATE = 0.10
RANDOM_STATE = 42
OBSERVATION_END = pd.Timestamp("2025-03-31")
ASSET_KEYS = ["span_id", "component"]

# User-provided typical lifetimes. Insulator range combines polymer and
# porcelain/glass behavior into a broad transmission-component assumption.
COMPONENT_LIFETIMES = {
    "Conductor": {"min_years": 40, "mode_years": 60, "max_years": 80},
    "Damper": {"min_years": 15, "mode_years": 22, "max_years": 30},
    "Spacer": {"min_years": 20, "mode_years": 30, "max_years": 40},
    "Insulator": {"min_years": 30, "mode_years": 50, "max_years": 80},
    "Fittings": {"min_years": 25, "mode_years": 38, "max_years": 50},
    "Arrester": {"min_years": 10, "mode_years": 15, "max_years": 20},
}

FAILURE_MODES_BY_COMPONENT = {
    "Conductor": ["corrosion", "overload", "physical_damage", "end_of_life"],
    "Damper": ["mechanical_fatigue", "wind_damage", "end_of_life"],
    "Spacer": ["mechanical_fatigue", "wind_damage", "physical_damage"],
    "Insulator": ["contamination_flashover", "lightning_damage", "end_of_life"],
    "Fittings": ["corrosion", "mechanical_fatigue", "physical_damage"],
    "Arrester": ["lightning_damage", "moisture_ingress", "end_of_life"],
}


def _minmax(series: pd.Series) -> pd.Series:
    """Scale a numeric series to 0-1, returning 0 when the range is empty."""
    values = pd.to_numeric(series, errors="coerce").fillna(0)
    span = values.max() - values.min()
    if span == 0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - values.min()) / span


def _component_lifetime_table() -> pd.DataFrame:
    """Return component lifetime assumptions as a table."""
    return (
        pd.DataFrame.from_dict(COMPONENT_LIFETIMES, orient="index")
        .rename_axis("component")
        .reset_index()
    )


def _attach_lifetime_and_risk(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Attach sampled asset lifetimes and row-level failure pressure."""
    work = df.copy()
    work["installation_date"] = pd.to_datetime(work["installation_date"])
    work["forecast_date"] = pd.to_datetime(work["forecast_date"])
    work["age_at_forecast_years"] = (
        (work["forecast_date"] - work["installation_date"]).dt.days / 365.25
    ).clip(lower=0)

    asset = work.sort_values("forecast_date").drop_duplicates(ASSET_KEYS).copy()
    lifetime = _component_lifetime_table()
    asset = asset.merge(lifetime, on="component", how="left")

    missing = asset["min_years"].isna()
    if missing.any():
        asset.loc[missing, ["min_years", "mode_years", "max_years"]] = [20, 35, 50]

    hi_norm = (asset["HI_score_last"] / 5).clip(0, 1)
    trend_norm = _minmax(asset["HI_trend_per_year"])
    fault_norm = _minmax(
        asset["permanent_faults"] + 0.4 * asset["transient_faults"] + asset["total_outage_events"]
    )
    lightning_norm = _minmax(asset["lightning_flash_density"])
    corrosion_env = (
        asset["coastal_proximity"].astype(str).str.lower().eq("coastal").astype(float)
        + asset["pollution_severity"].astype(str).str.lower().isin(["c", "d", "high", "severe"]).astype(float)
    ) / 2

    stress = (
        0.35 * hi_norm
        + 0.20 * trend_norm
        + 0.20 * fault_norm
        + 0.15 * lightning_norm
        + 0.10 * corrosion_env
    ).clip(0, 1)

    sampled_life = [
        rng.triangular(row.min_years, row.mode_years, row.max_years)
        for row in asset.itertuples(index=False)
    ]
    asset["design_life_years"] = sampled_life
    asset["stress_index"] = stress
    asset["effective_life_years"] = asset["design_life_years"] * (1.08 - 0.55 * stress)
    asset["effective_life_years"] = asset["effective_life_years"].clip(
        lower=asset["min_years"] * 0.45,
        upper=asset["max_years"] * 1.05,
    )

    work = work.merge(
        asset[[*ASSET_KEYS, "design_life_years", "effective_life_years", "stress_index"]],
        on=ASSET_KEYS,
        how="left",
    )

    life_used = (work["age_at_forecast_years"] / work["effective_life_years"]).clip(0, 1.5)
    hi_norm_row = (work["HI_score_last"] / 5).clip(0, 1)
    fault_norm_row = _minmax(
        work["permanent_faults"] + 0.4 * work["transient_faults"] + work["total_outage_events"]
    )
    vegetation_norm = _minmax(work["vegetation_encroachment"] + work["encroachment_events_total"])
    lightning_norm_row = _minmax(work["lightning_flash_density"])

    wind_norm = _minmax(work["forecast_wind_max"])
    rain_norm = _minmax(work["forecast_rain_total"])
    pressure_stress = 1 - _minmax(work["forecast_pressure_min"])
    heat_norm = _minmax(work["forecast_temp_max"])
    weather_stress = (
        0.35 * wind_norm + 0.30 * rain_norm + 0.20 * pressure_stress + 0.15 * heat_norm
    ).clip(0, 1)

    work["lifetime_usage_ratio"] = life_used
    work["weather_stress_index"] = weather_stress
    work["degradation_risk_score"] = (
        0.42 * np.power(life_used, 1.7)
        + 0.22 * hi_norm_row
        + 0.14 * fault_norm_row
        + 0.10 * lightning_norm_row
        + 0.07 * vegetation_norm
        + 0.05 * weather_stress
    ).clip(lower=0)
    return work


def _draw_failures(
    risk_df: pd.DataFrame,
    rng: np.random.Generator,
    target_positive_rate: float,
) -> pd.DataFrame:
    """Sample one failure anchor per asset using degradation risk."""
    eligible = risk_df[
        (risk_df["forecast_date"] <= OBSERVATION_END - pd.Timedelta(days=HORIZON_DAYS))
        & (risk_df["age_at_forecast_years"] >= 0)
    ].copy()

    asset_risk = (
        eligible.sort_values("degradation_risk_score")
        .groupby(ASSET_KEYS, as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    weights = np.power(asset_risk["degradation_risk_score"].to_numpy(), 2.0) + 1e-6
    weights = weights / weights.sum()

    low, high = 1, len(asset_risk)
    best: tuple[float, pd.DataFrame] | None = None
    target_gap = float("inf")

    while low <= high:
        n_assets = (low + high) // 2
        chosen_idx = rng.choice(asset_risk.index.to_numpy(), size=n_assets, replace=False, p=weights)
        chosen_assets = asset_risk.loc[chosen_idx, ASSET_KEYS]
        candidate = _build_aligned_dataset(risk_df, chosen_assets, rng)
        positive_rate = candidate[TARGET].mean()
        gap = abs(positive_rate - target_positive_rate)
        if gap < target_gap:
            target_gap = gap
            best = (positive_rate, candidate)
        if positive_rate < target_positive_rate:
            low = n_assets + 1
        else:
            high = n_assets - 1

    if best is None:
        raise RuntimeError("Could not sample failure events")
    return best[1]


def _choose_anchor_rows(
    risk_df: pd.DataFrame,
    chosen_assets: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Pick a high-risk forecast row as each failed asset's failure anchor."""
    chosen = risk_df.merge(chosen_assets, on=ASSET_KEYS, how="inner").copy()
    anchors = []
    for _, group in chosen.groupby(ASSET_KEYS, sort=False):
        risk = np.power(group["degradation_risk_score"].to_numpy(), 2.5) + 1e-6
        risk = risk / risk.sum()
        anchors.append(group.iloc[int(rng.choice(np.arange(len(group)), p=risk))])
    return pd.DataFrame(anchors)


def _failure_mode(row: pd.Series, rng: np.random.Generator) -> str:
    """Choose a plausible failure mode for a component."""
    modes = FAILURE_MODES_BY_COMPONENT.get(row["component"], ["end_of_life"])
    if row["lifetime_usage_ratio"] >= 0.8 and "end_of_life" in modes:
        return "end_of_life"
    if row["weather_stress_index"] >= 0.75:
        weather_modes = [m for m in modes if m in {"wind_damage", "lightning_damage", "overload"}]
        if weather_modes:
            return str(rng.choice(weather_modes))
    return str(rng.choice(modes))


def _build_aligned_dataset(
    risk_df: pd.DataFrame,
    chosen_assets: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Build the final aligned rows for a selected set of failed assets."""
    work = risk_df.copy()
    anchors = _choose_anchor_rows(work, chosen_assets, rng)

    event_rows = []
    for row in anchors.itertuples(index=False):
        offset_days = int(rng.integers(0, HORIZON_DAYS + 1))
        maintenance_date = row.forecast_date + pd.Timedelta(days=offset_days)
        event_rows.append({
            "span_id": row.span_id,
            "component": row.component,
            "maintenance_date": maintenance_date,
            "failure_mode": _failure_mode(pd.Series(row._asdict()), rng),
        })
    events = pd.DataFrame(event_rows)

    original_cols = pd.read_csv(SOURCE_PATH, nrows=0).columns.tolist()
    work = work.drop(
        columns=[
            "maintenance_date",
            "maintenance_period_days",
            "event_occurred",
            "failure_mode",
            TARGET,
        ],
        errors="ignore",
    )
    work = work.merge(events, on=ASSET_KEYS, how="left")
    work["event_occurred"] = work["maintenance_date"].notna().astype(int)
    work["maintenance_period_days"] = (
        work["maintenance_date"] - work["installation_date"]
    ).dt.days
    work.loc[work["maintenance_date"].isna(), "maintenance_period_days"] = (
        OBSERVATION_END - work.loc[work["maintenance_date"].isna(), "installation_date"]
    ).dt.days

    # A pre-failure prediction dataset should not keep snapshots after a known
    # failure. They would be operationally invalid training examples.
    keep = work["maintenance_date"].isna() | (work["forecast_date"] <= work["maintenance_date"])
    work = work.loc[keep].copy()

    days_to_failure = (work["maintenance_date"] - work["forecast_date"]).dt.days
    work[TARGET] = days_to_failure.between(0, HORIZON_DAYS).fillna(False).astype(int)

    # Keep extra synthetic risk columns out of the ML dataset so the model does
    # not learn from the simulator's hidden answer key.
    work = work.drop(
        columns=[
            "design_life_years",
            "effective_life_years",
            "stress_index",
            "lifetime_usage_ratio",
            "weather_stress_index",
            "degradation_risk_score",
        ],
        errors="ignore",
    )

    return work[[c for c in original_cols if c in work.columns]]


def _write_maintenance_snapshot(aligned: pd.DataFrame) -> None:
    """Write one row per span-component with aligned maintenance fields."""
    forecast_cols = {
        "event_id",
        "event_type",
        "forecast_month",
        "age_at_forecast_days",
        "forecast_date",
        "forecast_wind_max",
        "forecast_wind_avg",
        "forecast_rain_total",
        "forecast_pressure_min",
        "forecast_humidity_max",
        "forecast_temp_max",
        "forecast_confidence_avg",
        "age_at_forecast_years",
        "failure_probability",
    }
    maintenance_cols = [c for c in aligned.columns if c not in forecast_cols]
    maintenance = (
        aligned.sort_values("forecast_date")
        .drop_duplicates(ASSET_KEYS, keep="last")[maintenance_cols]
        .copy()
    )
    maintenance.to_csv(ALIGNED_MAINTENANCE_PATH, index=False)


def _write_summary(aligned: pd.DataFrame) -> None:
    """Write dataset summary and validation metrics."""
    diff_days = (
        pd.to_datetime(aligned["maintenance_date"], errors="coerce")
        - pd.to_datetime(aligned["forecast_date"])
    ).dt.days
    positive = aligned[TARGET].eq(1)
    within_horizon = diff_days.between(0, HORIZON_DAYS)

    asset = aligned.groupby(ASSET_KEYS).agg(
        event=("event_occurred", "max"),
        positives=(TARGET, "sum"),
    )
    summary = pd.DataFrame(
        [
            ("horizon_days", HORIZON_DAYS),
            ("random_state", RANDOM_STATE),
            ("target_positive_rate_requested", TARGET_POSITIVE_RATE),
            ("training_rows_original", len(pd.read_csv(SOURCE_PATH, usecols=["span_id"]))),
            ("training_rows_aligned", len(aligned)),
            ("unique_span_components_aligned", len(asset)),
            ("failed_assets", int(asset["event"].sum())),
            ("assets_with_positive_rows", int((asset["positives"] > 0).sum())),
            ("positive_rows_7d", int(positive.sum())),
            ("positive_rate_7d", float(positive.mean())),
            ("post_failure_snapshots_remaining", int((diff_days < 0).sum())),
            ("positive_rows_not_within_7d", int((positive & ~within_horizon).sum())),
            ("negative_rows_with_failure_within_7d", int((~positive & within_horizon).sum())),
        ],
        columns=["metric", "value"],
    )
    summary.to_csv(SUMMARY_PATH, index=False)
    _component_lifetime_table().to_csv(LIFETIME_ASSUMPTIONS_PATH, index=False)


def simulate_aligned_dataset() -> pd.DataFrame:
    """Generate and save the lifetime-aware aligned 7-day dataset."""
    rng = np.random.default_rng(RANDOM_STATE)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    source = pd.read_csv(
        SOURCE_PATH,
        parse_dates=["installation_date", "forecast_date", "maintenance_date"],
    )
    risk_df = _attach_lifetime_and_risk(source, rng)
    aligned = _draw_failures(risk_df, rng, TARGET_POSITIVE_RATE)

    aligned.to_csv(ALIGNED_TRAINING_PATH, index=False)
    _write_maintenance_snapshot(aligned)
    _write_summary(aligned)
    return aligned


def main() -> None:
    """CLI entrypoint."""
    aligned = simulate_aligned_dataset()
    print(f"Wrote {ALIGNED_TRAINING_PATH}: {aligned.shape}")
    print(f"Positive rate: {aligned[TARGET].mean():.2%}")
    print(f"Wrote {ALIGNED_MAINTENANCE_PATH}")
    print(f"Wrote {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
