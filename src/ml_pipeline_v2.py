"""Simple v2 ML pipeline for the aligned 7-day fault-to-failure target.

This script keeps the same broad process as the original Phase 8 ML workflow,
but uses the aligned dataset and a real horizon target:

    aligned dataset -> clean/split -> preprocess -> train/tune by AUPRC
                    -> refit -> test predictions -> markdown report
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import pointbiserialr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier


ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
TABLES_DIR = ROOT / "outputs" / "tables"
FIGURES_DIR = ROOT / "outputs" / "figures"

SOURCE_PATH = DATA_DIR / "training_dataset_aligned_7d.csv"
TRAIN_PATH = DATA_DIR / "train_v2_aligned_7d.csv"
TEST_PATH = DATA_DIR / "test_v2_aligned_7d.csv"
REPORT_PATH = TABLES_DIR / "ml_v2_aligned_7d_report.md"
COMPARISON_PATH = TABLES_DIR / "ml_model_comparison_v2_aligned_7d.csv"
PREDICTIONS_PATH = TABLES_DIR / "test_predictions_v2_aligned_7d.csv"
OPTUNA_TRIALS_PATH = TABLES_DIR / "optuna_trials_v2_aligned_7d.csv"
ALIGNMENT_SUMMARY_PATH = TABLES_DIR / "aligned_7d_dataset_summary.csv"
LIFETIME_ASSUMPTIONS_PATH = TABLES_DIR / "component_lifetime_assumptions.csv"
IMPORTANCE_PATH = FIGURES_DIR / "ml_v2_feature_importance_primary.png"
PR_CURVE_PATH = FIGURES_DIR / "ml_v2_precision_recall_curves.png"

TARGET = "fault_to_failure_flag"
RANDOM_STATE = 42
SPLIT_CUTOFF = pd.Timestamp("2024-03-31")
OPTUNA_TRIALS_PER_FAMILY = int(os.getenv("OPTUNA_TRIALS_PER_FAMILY", "20"))

LEAKAGE_COLS = [
    "maintenance_date",
    "maintenance_period_days",
    "event_occurred",
    "failure_mode",
    "failure_probability",
]

ID_OR_DATE_COLS = [
    "span_id",
    "line_id",
    "tower_id",
    "event_id",
    "installation_date",
    "forecast_date",
    "age_at_forecast_days",
]

NEAR_ZERO_VAR_COLS = ["structure_encroachment", "encroachment_caused_trip"]

CATEGORICAL_FEATURES = [
    "component",
    "event_type",
    "coastal_proximity",
    "pollution_severity",
    "encroachment_severity",
    "fault_type_most_common",
    "HI_class_last",
    "region",
]


def ensure_dirs() -> None:
    """Create output directories used by the pipeline."""
    for path in (DATA_DIR, MODELS_DIR, TABLES_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_source(path: Path = SOURCE_PATH) -> pd.DataFrame:
    """Load the aligned 7-day training dataset."""
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"{path} does not contain target column {TARGET!r}")
    return df


def validate_alignment(df: pd.DataFrame, horizon_days: int = 7) -> dict[str, int | float]:
    """Validate that target, dates, and event flags are internally consistent."""
    work = df.copy()
    work["forecast_date"] = pd.to_datetime(work["forecast_date"])
    work["maintenance_date"] = pd.to_datetime(work["maintenance_date"], errors="coerce")
    work["diff_days"] = (work["maintenance_date"] - work["forecast_date"]).dt.days

    positive = work[TARGET].eq(1)
    within_horizon = work["diff_days"].between(0, horizon_days)
    observed_end = work["maintenance_date"].fillna(pd.Timestamp("2025-03-31"))

    return {
        "rows": int(len(work)),
        "positive_rows": int(positive.sum()),
        "positive_rate": float(positive.mean()),
        "positive_not_event": int((positive & work["event_occurred"].ne(1)).sum()),
        "positive_not_within_horizon": int((positive & ~within_horizon).sum()),
        "within_horizon_not_positive": int((~positive & within_horizon).sum()),
        "forecast_after_observed_end": int((work["forecast_date"] > observed_end).sum()),
    }


def clean_for_ml(df: pd.DataFrame) -> pd.DataFrame:
    """Drop leakage and low-value columns before train/test splitting."""
    drop_cols = [*LEAKAGE_COLS, *NEAR_ZERO_VAR_COLS]
    clean = df.drop(columns=drop_cols, errors="ignore").copy()
    clean["forecast_date"] = pd.to_datetime(clean["forecast_date"])
    return clean


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based split matching the original workflow."""
    train = df[df["forecast_date"] <= SPLIT_CUTOFF].copy()
    test = df[df["forecast_date"] > SPLIT_CUTOFF].copy()
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)
    return train, test


def define_features(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    """Resolve feature, categorical, and numeric columns."""
    exclude = set([TARGET, *ID_OR_DATE_COLS])
    feature_cols = [c for c in df.columns if c not in exclude]
    categorical = [c for c in CATEGORICAL_FEATURES if c in feature_cols]
    numeric = [c for c in feature_cols if c not in categorical]
    return feature_cols, categorical, numeric


def build_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Scale numeric features and one-hot encode categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ],
        remainder="drop",
    )


def leakage_audit(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    """Simple point-biserial leakage/correlation audit for numeric features."""
    rows: list[dict[str, object]] = []
    y = df[TARGET]
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        x = df[col]
        if x.std(skipna=True) == 0 or x.isna().all():
            corr = np.nan
        else:
            corr, _ = pointbiserialr(y, x)
        rows.append({
            "feature": col,
            "correlation": corr,
            "abs_correlation": abs(corr) if pd.notna(corr) else 0.0,
        })
    return pd.DataFrame(rows).sort_values("abs_correlation", ascending=False)


def tune_threshold_f1(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Pick an operating threshold after AUPRC-based model tuning.

    AUPRC is threshold-independent, so it selects model/configuration. A concrete
    class prediction still needs a threshold; this script keeps the original
    simple F1 threshold rule for the final binary predictions.
    """
    thresholds = np.arange(0.01, 0.51, 0.01)
    f1s = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(f1s))])


def metrics_row(name: str, y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, object]:
    """Compute rare-event classification metrics."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "Model": name,
        "threshold": threshold,
        "AUPRC": average_precision_score(y_true, proba),
        "ROC_AUC": roc_auc_score(y_true, proba),
        "F1": f1_score(y_true, pred, zero_division=0),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "Accuracy": accuracy_score(y_true, pred),
        "Alert_Rate": float(pred.mean()),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def _build_rf(params: dict[str, object]) -> RandomForestClassifier:
    """Build a RandomForestClassifier from Optuna parameters."""
    return RandomForestClassifier(
        n_estimators=int(params["n_estimators"]),
        max_depth=params["max_depth"],
        min_samples_leaf=int(params["min_samples_leaf"]),
        min_samples_split=int(params["min_samples_split"]),
        max_features=params["max_features"],
        class_weight=params["class_weight"],
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def _build_xgb(params: dict[str, object], scale_pos_weight: float, early_stopping: bool) -> XGBClassifier:
    """Build an XGBClassifier from Optuna parameters."""
    return XGBClassifier(
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        max_depth=int(params["max_depth"]),
        min_child_weight=float(params["min_child_weight"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        reg_alpha=float(params["reg_alpha"]),
        reg_lambda=float(params["reg_lambda"]),
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        eval_metric="logloss",
        early_stopping_rounds=25 if early_stopping else None,
    )


def _build_lgbm(params: dict[str, object], early_stopping: bool) -> LGBMClassifier:
    """Build an LGBMClassifier from Optuna parameters."""
    return LGBMClassifier(
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        max_depth=int(params["max_depth"]),
        num_leaves=int(params["num_leaves"]),
        min_child_samples=int(params["min_child_samples"]),
        subsample=float(params["subsample"]),
        subsample_freq=1,
        colsample_bytree=float(params["colsample_bytree"]),
        reg_alpha=float(params["reg_alpha"]),
        reg_lambda=float(params["reg_lambda"]),
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        callbacks=[lgb.early_stopping(25, verbose=False), lgb.log_evaluation(0)] if early_stopping else None,
    )


def _suggest_params(trial: optuna.Trial, family: str) -> dict[str, object]:
    """Suggest family-specific hyperparameters."""
    if family == "RandomForest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=50),
            "max_depth": trial.suggest_categorical("max_depth", [None, 4, 6, 8, 12, 16]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 12),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 24),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5, 0.8]),
            "class_weight": trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample"]),
        }
    if family == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 150, 600, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 7),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 12.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 150, 600, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.12, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "num_leaves": trial.suggest_int("num_leaves", 7, 63),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 120),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
    }


def _fit_family_model(
    family: str,
    params: dict[str, object],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray | None,
    y_val: np.ndarray | None,
    scale_pos_weight: float,
    early_stopping: bool,
) -> object:
    """Fit one model family using the given parameters."""
    if family == "RandomForest":
        model = _build_rf(params)
        model.fit(X_tr, y_tr)
    elif family == "XGBoost":
        model = _build_xgb(params, scale_pos_weight, early_stopping=early_stopping)
        if early_stopping and X_val is not None and y_val is not None:
            model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        else:
            model.fit(X_tr, y_tr)
    else:
        model = _build_lgbm(params, early_stopping=False)
        if early_stopping and X_val is not None and y_val is not None:
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                eval_metric="binary_logloss",
                callbacks=[lgb.early_stopping(25, verbose=False), lgb.log_evaluation(0)],
            )
        else:
            model.fit(X_tr, y_tr)
    return model


def fit_candidates(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[dict[str, dict[str, object]], pd.DataFrame]:
    """Tune each model family with Optuna and select by validation AUPRC."""
    neg, pos = int((y_tr == 0).sum()), int((y_tr == 1).sum())
    scale_pos_weight = neg / max(pos, 1)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    best: dict[str, dict[str, object]] = {}
    all_trials: list[pd.DataFrame] = []

    for family in ("RandomForest", "XGBoost", "LightGBM"):
        sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
        study = optuna.create_study(
            study_name=f"v2_aligned_7d_{family}",
            direction="maximize",
            sampler=sampler,
        )

        def objective(trial: optuna.Trial) -> float:
            params = _suggest_params(trial, family)
            model = _fit_family_model(
                family,
                params,
                X_tr,
                y_tr,
                X_val,
                y_val,
                scale_pos_weight=scale_pos_weight,
                early_stopping=True,
            )
            proba = model.predict_proba(X_val)[:, 1]
            score = average_precision_score(y_val, proba)
            trial.set_user_attr("val_roc_auc", roc_auc_score(y_val, proba))
            trial.set_user_attr("threshold", tune_threshold_f1(y_val, proba))
            trial.set_user_attr("best_iteration", int(getattr(model, "best_iteration", -1)))
            trial.set_user_attr("best_iteration_", int(getattr(model, "best_iteration_", -1)))
            return score

        study.optimize(objective, n_trials=OPTUNA_TRIALS_PER_FAMILY, show_progress_bar=False)

        params = dict(study.best_params)
        model = _fit_family_model(
            family,
            params,
            X_tr,
            y_tr,
            X_val,
            y_val,
            scale_pos_weight=scale_pos_weight,
            early_stopping=True,
        )
        proba = model.predict_proba(X_val)[:, 1]
        best[family] = {
            "candidate": f"optuna_trial_{study.best_trial.number}",
            "model": model,
            "params": params,
            "val_auprc": average_precision_score(y_val, proba),
            "val_roc_auc": roc_auc_score(y_val, proba),
            "threshold": tune_threshold_f1(y_val, proba),
            "best_iteration": int(getattr(model, "best_iteration", -1)),
            "best_iteration_": int(getattr(model, "best_iteration_", -1)),
            "n_trials": OPTUNA_TRIALS_PER_FAMILY,
        }

        trials = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
        trials.insert(0, "family", family)
        all_trials.append(trials)

    trials_df = pd.concat(all_trials, ignore_index=True)
    trials_df.to_csv(OPTUNA_TRIALS_PATH, index=False)
    return best, trials_df


def refit_best_models(
    best: dict[str, dict[str, object]],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, object]:
    """Refit the selected model families on the full training split."""
    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    scale_pos_weight = neg / max(pos, 1)
    fitted: dict[str, object] = {}

    for family, info in best.items():
        params = dict(info["params"])
        if family == "XGBoost" and int(info.get("best_iteration", -1)) >= 0:
            params["n_estimators"] = int(info["best_iteration"]) + 1
        if family == "LightGBM" and int(info.get("best_iteration_", -1)) > 0:
            params["n_estimators"] = int(info["best_iteration_"])
        model = _fit_family_model(
            family,
            params,
            X_train,
            y_train,
            None,
            None,
            scale_pos_weight=scale_pos_weight,
            early_stopping=False,
        )
        fitted[family] = model
    return fitted


def save_importance(model: object, feature_names: list[str], title: str) -> None:
    """Save feature importance for the selected primary model."""
    imp = pd.Series(model.feature_importances_, index=feature_names).sort_values().tail(25)
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.barh(imp.index, imp.values, color="#2c7fb8")
    ax.set_title(title)
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(IMPORTANCE_PATH, dpi=150)
    plt.close(fig)


def save_pr_curves(y_test: np.ndarray, probas: dict[str, np.ndarray]) -> None:
    """Save test-set precision-recall curves."""
    base_rate = y_test.mean()
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, proba in probas.items():
        precision, recall, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        ax.plot(recall, precision, lw=2, label=f"{name} (AUPRC={ap:.3f})")
    ax.axhline(base_rate, ls="--", color="grey", lw=1, label=f"Baseline ({base_rate:.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="V2 Precision-Recall Curves")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PR_CURVE_PATH, dpi=150)
    plt.close(fig)


def write_report(
    alignment: dict[str, int | float],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    leakage: pd.DataFrame,
    best: dict[str, dict[str, object]],
    comparison: pd.DataFrame,
    primary_model: str,
) -> None:
    """Write a compact markdown report for the v2 run."""
    lines: list[str] = []
    lines.append("# ML Pipeline V2 Report — Aligned 7-Day Target\n")
    lines.append("## Dataset\n")
    lines.append(f"- Source: `{SOURCE_PATH.name}`")
    lines.append("- Target: `fault_to_failure_flag = 1` only when maintenance/failure occurs within 0-7 days after `forecast_date`.")
    lines.append(f"- Rows after alignment: {alignment['rows']:,}")
    lines.append(f"- Positive rows: {alignment['positive_rows']:,} ({alignment['positive_rate']:.2%})")
    lines.append(f"- Train: {len(train_df):,} rows, positive rate {train_df[TARGET].mean():.2%}")
    lines.append(f"- Test: {len(test_df):,} rows, positive rate {test_df[TARGET].mean():.2%}")
    lines.append("- Removed leakage features: " + ", ".join(LEAKAGE_COLS))
    lines.append("- Also removed from model features: IDs/dates plus `maintenance_period_days`.\n")

    lines.append("## Synthetic Data Provenance\n")
    lines.append("- Failure/maintenance dates are synthetic, generated by `src/simulate_aligned_7d_dataset.py`.")
    lines.append("- The simulator uses component lifetime assumptions, current age since installation, health index, degradation trend, fault history, environmental exposure, and forecast weather stress to sample failure pressure.")
    lines.append("- The requested 10% positive rate is a class-balance calibration target, not a measured real-world failure rate.")
    if LIFETIME_ASSUMPTIONS_PATH.exists():
        lifetime = pd.read_csv(LIFETIME_ASSUMPTIONS_PATH)
        lines.append("")
        lines.append(lifetime.to_markdown(index=False))
    lines.append("")

    lines.append("## Alignment Checks\n")
    for key, value in alignment.items():
        lines.append(f"- `{key}`: {value}")
    lines.append("")

    lines.append("## AUPRC Tuning\n")
    lines.append("Optuna tunes each model family by validation AUPRC. AUPRC is threshold-independent, so the saved threshold is only the final operating point for binary predictions.")
    lines.append(f"- Optuna trials per family: {OPTUNA_TRIALS_PER_FAMILY}")
    lines.append(f"- Trial history: `{OPTUNA_TRIALS_PATH}`")
    for family, info in best.items():
        lines.append(
            f"- {family}: selected `{info['candidate']}` with validation AUPRC "
            f"{info['val_auprc']:.4f}, threshold {info['threshold']:.2f}"
        )
    lines.append("")

    lines.append("## Test Metrics\n")
    lines.append(comparison.to_markdown(index=False, floatfmt=".4f"))
    lines.append("")
    lines.append(f"Primary model by test AUPRC: **{primary_model}**.\n")

    lines.append("## Top Numeric Correlations With Target\n")
    lines.append(leakage.head(15).to_markdown(index=False, floatfmt=".4f"))
    lines.append("")

    lines.append("## Outputs\n")
    lines.append(f"- Train split: `{TRAIN_PATH}`")
    lines.append(f"- Test split: `{TEST_PATH}`")
    lines.append(f"- Model comparison: `{COMPARISON_PATH}`")
    lines.append(f"- Test predictions: `{PREDICTIONS_PATH}`")
    lines.append(f"- Primary feature importance: `{IMPORTANCE_PATH}`")
    lines.append(f"- PR curves: `{PR_CURVE_PATH}`")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def run() -> pd.DataFrame:
    """Run the full v2 pipeline."""
    ensure_dirs()
    source = load_source()
    alignment = validate_alignment(source)
    if any(alignment[key] for key in [
        "positive_not_event",
        "positive_not_within_horizon",
        "within_horizon_not_positive",
        "forecast_after_observed_end",
    ]):
        raise ValueError(f"Aligned dataset failed validation: {alignment}")

    clean = clean_for_ml(source)
    train_df, test_df = split_train_test(clean)

    feature_cols, categorical, numeric = define_features(train_df)
    leakage = leakage_audit(train_df, feature_cols)

    X_train_raw, y_train = train_df[feature_cols], train_df[TARGET].to_numpy()
    X_test_raw, y_test = test_df[feature_cols], test_df[TARGET].to_numpy()
    X_tr_raw, X_val_raw, y_tr, y_val = train_test_split(
        X_train_raw, y_train, test_size=0.1, stratify=y_train, random_state=RANDOM_STATE,
    )

    pre = build_preprocessor(numeric, categorical)
    X_tr = pre.fit_transform(X_tr_raw)
    X_val = pre.transform(X_val_raw)
    X_train = pre.transform(X_train_raw)
    X_test = pre.transform(X_test_raw)
    feature_names = list(pre.get_feature_names_out())

    best, _trials_df = fit_candidates(X_tr, y_tr, X_val, y_val)
    fitted = refit_best_models(best, X_train, y_train)

    thresholds = {family: float(info["threshold"]) for family, info in best.items()}
    probas = {family: model.predict_proba(X_test)[:, 1] for family, model in fitted.items()}
    comparison = pd.DataFrame([
        metrics_row(family, y_test, proba, thresholds[family])
        for family, proba in probas.items()
    ]).sort_values("AUPRC", ascending=False)
    comparison.to_csv(COMPARISON_PATH, index=False)

    primary_model = str(comparison.iloc[0]["Model"])
    predictions = test_df[["span_id", "component", "region", "event_type", "forecast_date", TARGET]].copy()
    predictions = predictions.rename(columns={TARGET: "actual"})
    for family, proba in probas.items():
        key = family.lower().replace("randomforest", "rf")
        predictions[f"prob_{key}"] = proba
        predictions[f"pred_{key}"] = (proba >= thresholds[family]).astype(int)
    predictions.to_csv(PREDICTIONS_PATH, index=False)

    joblib.dump(pre, MODELS_DIR / "preprocessor_v2_aligned_7d.pkl")
    for family, model in fitted.items():
        key = family.lower().replace("randomforest", "rf")
        joblib.dump(model, MODELS_DIR / f"{key}_model_v2_aligned_7d.pkl", compress=3)
    (MODELS_DIR / "thresholds_v2_aligned_7d.json").write_text(json.dumps(thresholds, indent=2))

    save_importance(fitted[primary_model], feature_names, f"V2 Primary Model Feature Importance — {primary_model}")
    save_pr_curves(y_test, probas)
    write_report(alignment, train_df, test_df, leakage, best, comparison, primary_model)

    print("=== V2 aligned 7-day ML pipeline complete ===")
    print(f"Train: {TRAIN_PATH} {train_df.shape}, positive rate {train_df[TARGET].mean():.2%}")
    print(f"Test:  {TEST_PATH} {test_df.shape}, positive rate {test_df[TARGET].mean():.2%}")
    print("\nTest metrics:")
    print(comparison.to_string(index=False))
    print(f"\nPrimary model by test AUPRC: {primary_model}")
    print(f"Report: {REPORT_PATH}")
    return comparison


if __name__ == "__main__":
    run()
