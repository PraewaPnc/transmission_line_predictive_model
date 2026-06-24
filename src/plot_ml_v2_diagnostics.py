"""Create diagnostic plots for the v2 aligned 7-day ML models."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.ml_pipeline_v2 import (
    CATEGORICAL_FEATURES,
    DATA_DIR,
    FIGURES_DIR,
    ID_OR_DATE_COLS,
    TARGET,
)


TRAIN_PATH = DATA_DIR / "train_v2_aligned_7d.csv"
TEST_PATH = DATA_DIR / "test_v2_aligned_7d.csv"
SOURCE_PATH = DATA_DIR / "training_dataset_aligned_7d.csv"
PREPROCESSOR_PATH = Path("models/preprocessor_v2_aligned_7d.pkl")
PRIMARY_MODEL_PATH = Path("models/rf_model_v2_aligned_7d.pkl")

TARGET_DISTRIBUTION_PATH = FIGURES_DIR / "ml_v2_target_distribution.png"
FEATURE_IMPORTANCE_HBAR_PATH = FIGURES_DIR / "ml_v2_feature_importance_hbar.png"
SHAP_BEESWARM_PATH = FIGURES_DIR / "ml_v2_shap_beeswarm.png"

RANDOM_STATE = 42
SHAP_SAMPLE_SIZE = 1200
TOP_N_FEATURES = 25

FEATURE_LABELS = {
    "span_id": "Span ID",
    "line_id": "Line ID",
    "tower_id": "Tower ID",
    "voltage_kv": "Voltage",
    "region": "Region",
    "component": "Component",
    "installation_date": "Installation Date",
    "HI_score_last": "Latest Health Index Score",
    "HI_class_last": "Latest Health Index Class",
    "HI_trend_per_year": "Health Index Trend Per Year",
    "lightning_strikes_1km_annual": "Annual Lightning Strikes Within 1 km",
    "lightning_strikes_5km_annual": "Annual Lightning Strikes Within 5 km",
    "max_peak_current_kA": "Maximum Lightning Peak Current",
    "lightning_flash_density": "Lightning Flash Density",
    "lightning_caused_trip": "Lightning-Caused Trip",
    "avg_rainfall_mm_year": "Average Annual Rainfall",
    "max_wind_speed_ms": "Maximum Historical Wind Speed",
    "avg_wind_speed_ms": "Average Historical Wind Speed",
    "avg_humidity_pct": "Average Humidity",
    "avg_temperature_c": "Average Temperature",
    "max_temperature_c": "Maximum Temperature",
    "temp_fluctuation_c": "Temperature Fluctuation",
    "pm25_annual_avg": "Annual Average PM2.5",
    "pm25_exceedance_days": "PM2.5 Exceedance Days",
    "coastal_proximity": "Coastal Proximity",
    "pollution_severity": "Pollution Severity",
    "row_width_m": "Right-of-Way Width",
    "encroachment_events_total": "Total Encroachment Events",
    "encroachment_severity": "Encroachment Severity",
    "vegetation_encroachment": "Vegetation Encroachment",
    "last_vegetation_cut_days": "Days Since Last Vegetation Cut",
    "total_outage_events": "Total Outage Events",
    "fault_type_most_common": "Most Common Fault Type",
    "transient_faults": "Transient Fault Count",
    "permanent_faults": "Permanent Fault Count",
    "mttr_hours": "Mean Time To Repair",
    "event_type": "Forecast Event Type",
    "forecast_month": "Forecast Month",
    "forecast_wind_max": "Forecast Maximum Wind",
    "forecast_wind_avg": "Forecast Average Wind",
    "forecast_rain_total": "Forecast Total Rainfall",
    "forecast_pressure_min": "Forecast Minimum Pressure",
    "forecast_humidity_max": "Forecast Maximum Humidity",
    "forecast_temp_max": "Forecast Maximum Temperature",
    "forecast_confidence_avg": "Forecast Confidence",
    "age_at_forecast_years": "Asset Age At Forecast",
}

CATEGORY_LABELS = {
    "a": "A",
    "b": "B",
    "c": "C",
    "d": "D",
    "none": "None",
    "inland": "Inland",
    "coastal": "Coastal",
    "high": "High",
    "severe": "Severe",
}


def _load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load source, train, and test splits."""
    source = pd.read_csv(SOURCE_PATH)
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    return source, train, test


def _feature_columns(df: pd.DataFrame) -> list[str]:
    """Resolve model feature columns using the same exclusions as v2."""
    exclude = set([TARGET, *ID_OR_DATE_COLS])
    return [col for col in df.columns if col not in exclude]


def _clean_transformed_name(name: str) -> str:
    """Make sklearn-transformed feature names readable."""
    if name.startswith("num__"):
        return name.removeprefix("num__")
    if name.startswith("cat__"):
        return name.removeprefix("cat__")
    return name


def _readable_base_feature(name: str) -> str:
    """Return a human-readable source feature label."""
    if name in FEATURE_LABELS:
        return FEATURE_LABELS[name]
    return name.replace("_", " ").title()


def _readable_category_value(value: str) -> str:
    """Return a human-readable categorical value label."""
    if value.lower().startswith("hi") and value[2:].isdigit():
        return value.upper()
    if value in CATEGORY_LABELS:
        return CATEGORY_LABELS[value]
    return value.replace("_", " ").title()


def _readable_transformed_feature(transformed_name: str) -> str:
    """Return a human-readable transformed feature label."""
    clean = _clean_transformed_name(transformed_name)
    for col in CATEGORICAL_FEATURES:
        prefix = f"{col}_"
        if clean.startswith(prefix):
            value = clean.removeprefix(prefix)
            return f"{_readable_base_feature(col)} = {_readable_category_value(value)}"
    return _readable_base_feature(clean)


def _original_feature_name(transformed_name: str) -> str:
    """Map a transformed one-hot feature name back to its source feature."""
    clean = _clean_transformed_name(transformed_name)
    for col in CATEGORICAL_FEATURES:
        prefix = f"{col}_"
        if clean.startswith(prefix):
            return col
    return clean


def plot_target_distribution(source: pd.DataFrame) -> None:
    """Plot target class counts for the full aligned dataset."""
    counts = source[TARGET].value_counts().reindex([0, 1], fill_value=0)
    total = counts.sum()
    labels = ["No Failure Within 7 Days", "Failure Within 7 Days"]
    colors = ["#2f6f9f", "#d95f02"]

    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    bars = ax.bar(labels, counts.to_numpy(), color=colors, width=0.56)

    for bar, count in zip(bars, counts):
        ax.annotate(
            f"{int(count):,}\n{count / total:.1%}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    ax.set_title("Overall Target Distribution")
    ax.set_ylabel("Number of Forecast Rows")
    ax.set_ylim(0, counts.max() * 1.16)
    fig.tight_layout()
    fig.savefig(TARGET_DISTRIBUTION_PATH, dpi=160)
    plt.close(fig)


def plot_feature_importance(model: object, feature_names: list[str]) -> None:
    """Plot horizontal bar chart of aggregated feature importance."""
    if not hasattr(model, "feature_importances_"):
        raise TypeError("Primary model does not expose feature_importances_")

    importance = pd.DataFrame({
        "transformed_feature": feature_names,
        "importance": model.feature_importances_,
    })
    importance["feature"] = importance["transformed_feature"].map(_original_feature_name)
    grouped = (
        importance.groupby("feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
        .head(TOP_N_FEATURES)
    )
    grouped["feature_label"] = grouped["feature"].map(_readable_base_feature)
    grouped = grouped.sort_values("importance")

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(grouped["feature_label"], grouped["importance"], color="#2f6f9f")
    ax.set_title("Most Important Predictors for 7-Day Failure Risk")
    ax.set_xlabel("Aggregated Feature Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FEATURE_IMPORTANCE_HBAR_PATH, dpi=160)
    plt.close(fig)


def _positive_class_shap_values(explainer: shap.TreeExplainer, x_sample: np.ndarray) -> np.ndarray:
    """Return SHAP values for the positive class across SHAP versions."""
    values = explainer.shap_values(x_sample)
    if isinstance(values, list):
        return values[1]
    values = np.asarray(values)
    if values.ndim == 3:
        return values[:, :, 1]
    return values


def plot_shap_beeswarm(model: object, x_test: np.ndarray, feature_names: list[str]) -> None:
    """Plot SHAP beeswarm for the positive class."""
    rng = np.random.default_rng(RANDOM_STATE)
    n_rows = min(SHAP_SAMPLE_SIZE, x_test.shape[0])
    sample_idx = rng.choice(x_test.shape[0], size=n_rows, replace=False)
    x_sample = x_test[sample_idx]
    readable_names = [_readable_transformed_feature(name) for name in feature_names]

    explainer = shap.TreeExplainer(model)
    shap_values = _positive_class_shap_values(explainer, x_sample)

    plt.figure()
    shap.summary_plot(
        shap_values,
        x_sample,
        feature_names=readable_names,
        max_display=TOP_N_FEATURES,
        show=False,
        plot_size=(10, 7),
    )
    plt.title("How Each Predictor Changes 7-Day Failure Risk", pad=16)
    plt.xlabel("Impact on Predicted 7-Day Failure Risk")
    plt.tight_layout()
    plt.savefig(SHAP_BEESWARM_PATH, dpi=160, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Create all requested v2 diagnostic plots."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    source, train, test = _load_frames()
    feature_cols = _feature_columns(train)

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    model = joblib.load(PRIMARY_MODEL_PATH)
    x_test = preprocessor.transform(test[feature_cols])
    feature_names = list(preprocessor.get_feature_names_out())

    plot_target_distribution(source)
    plot_feature_importance(model, feature_names)
    plot_shap_beeswarm(model, x_test, feature_names)

    print(f"Wrote {TARGET_DISTRIBUTION_PATH}")
    print(f"Wrote {FEATURE_IMPORTANCE_HBAR_PATH}")
    print(f"Wrote {SHAP_BEESWARM_PATH}")


if __name__ == "__main__":
    main()
