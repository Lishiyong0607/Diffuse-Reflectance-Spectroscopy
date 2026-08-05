#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run nested feature-panel and model selection for hemoglobin prediction."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import BayesianRidge, ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hb_model import (
    ALL_FEATURES,
    FEATURE_PANELS,
    SPECTRAL_BANDS,
    TARGET_COL,
    TEMP_COL,
    WAVE_COLS,
    HemoglobinFeatureBuilder,
    SafePCA,
    SafePLSRegression,
    build_all_features,
    feature_dictionary,
)


MODEL_NAMES = ("PLSR", "PCR_Ridge", "Ridge", "ElasticNet", "BayesianRidge")
DISPLAY_NAMES = {
    "PLSR": "PLSR",
    "PCR_Ridge": "PCR-Ridge",
    "Ridge": "Ridge",
    "ElasticNet": "Elastic Net",
    "BayesianRidge": "Bayesian Ridge",
    "nested_selected": "Nested selection",
    "Dummy_mean": "Mean baseline",
}
PANEL_DISPLAY_NAMES = {
    "raw18": "Raw 18",
    "raw_normalized36": "Raw + normalized 36",
    "full44": "Full 44",
}


@dataclass(frozen=True)
class Candidate:
    name: str
    estimator_kind: str
    param_grid: Dict[str, Sequence]
    description: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/model_input_samples.csv")
    parser.add_argument("--output-dir", default="outputs/model_results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--refit-bootstrap", type=int, default=500)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--error-score", choices=("raise", "nan"), default="raise")
    return parser.parse_args()


def validate_arguments(args: argparse.Namespace, n_samples: int) -> None:
    if args.outer_folds < 2 or args.inner_folds < 2:
        raise ValueError("Outer and inner fold counts must both be at least 2.")
    if args.repeats < 2:
        raise ValueError("At least two repeats are required to report between-repeat standard deviations.")
    if args.bootstrap < 1:
        raise ValueError("Bootstrap iterations must be at least 1.")
    if args.permutation_repeats < 1:
        raise ValueError("Permutation repeats must be at least 1.")
    if args.refit_bootstrap < 1:
        raise ValueError("Refitting bootstrap iterations must be at least 1.")
    if args.n_jobs == 0:
        raise ValueError("n_jobs cannot be zero.")
    if args.outer_folds > n_samples:
        raise ValueError("Outer folds cannot exceed the number of samples.")
    smallest_outer_train = n_samples - int(np.ceil(n_samples / args.outer_folds))
    if args.inner_folds > smallest_outer_train:
        raise ValueError("Inner folds cannot exceed the smallest outer-training sample count.")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_input(source: pd.DataFrame) -> pd.DataFrame:
    required = ["ID", *WAVE_COLS, TARGET_COL]
    missing = [column for column in required if column not in source.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    columns = ["ID", *WAVE_COLS, *([TEMP_COL] if TEMP_COL in source.columns else []), TARGET_COL]
    data = source[columns].copy()
    if len(data) < 10:
        raise ValueError("At least 10 samples are required.")
    if data["ID"].isna().any() or data["ID"].duplicated().any():
        raise ValueError("ID values must be non-missing and unique.")
    for column in [*WAVE_COLS, TARGET_COL, *([TEMP_COL] if TEMP_COL in data.columns else [])]:
        data[column] = pd.to_numeric(data[column], errors="raise")
    spectral = data[WAVE_COLS].to_numpy(dtype=float)
    if not np.isfinite(spectral).all():
        raise ValueError("Spectral values contain missing or non-finite entries.")
    if (spectral <= 0).any():
        raise ValueError("Spectral values must be positive.")
    target = data[TARGET_COL].to_numpy(dtype=float)
    if not np.isfinite(target).all() or len(np.unique(target)) < 2:
        raise ValueError("The target must contain at least two finite values.")
    if TEMP_COL in data.columns and not np.isfinite(data[TEMP_COL].to_numpy(dtype=float)).all():
        raise ValueError(f"{TEMP_COL} contains missing or non-finite entries.")
    if data.duplicated(subset=WAVE_COLS).any():
        duplicate_ids = data.loc[data.duplicated(subset=WAVE_COLS, keep=False), "ID"].tolist()
        raise ValueError(f"Duplicate 18-channel spectral rows were found for IDs: {duplicate_ids}")
    return data


def target_bins(y: np.ndarray, folds: int) -> np.ndarray | None:
    try:
        bins = np.asarray(pd.qcut(y, q=min(6, max(2, folds)), labels=False, duplicates="drop"))
    except ValueError:
        return None
    return bins if len(np.unique(bins)) >= 2 else None


def regression_splits(y: np.ndarray, folds: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    bins = target_bins(y, folds)
    if bins is not None and pd.Series(bins).value_counts().min() >= folds:
        return list(
            StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(np.zeros_like(y), bins)
        )
    return list(KFold(n_splits=folds, shuffle=True, random_state=seed).split(np.zeros_like(y)))


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def model_candidates() -> List[Candidate]:
    return [
        Candidate(
            "PLSR",
            "plsr",
            {"model__n_components": [2, 3, 4, 5, 6, 8, 10, 12]},
            "Partial least squares regression",
        ),
        Candidate(
            "PCR_Ridge",
            "pcr_ridge",
            {"pca__n_components": [3, 5, 8, 10, 12, 15, 20], "model__alpha": [1.0, 10.0, 100.0]},
            "Principal-component regression with Ridge",
        ),
        Candidate(
            "Ridge",
            "ridge",
            {"model__alpha": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0]},
            "Ridge regression",
        ),
        Candidate(
            "ElasticNet",
            "elastic_net",
            {"model__alpha": [0.003, 0.01, 0.03, 0.1], "model__l1_ratio": [0.1, 0.3, 0.6, 0.9]},
            "Elastic net regression",
        ),
        Candidate("BayesianRidge", "bayesian_ridge", {}, "Bayesian ridge regression"),
    ]


def build_pipeline(candidate: Candidate, panel: str, seed: int) -> Pipeline:
    common_steps = [
        ("features", HemoglobinFeatureBuilder(panel=panel)),
        ("variance", VarianceThreshold()),
        ("scaler", StandardScaler()),
    ]
    if candidate.estimator_kind == "plsr":
        return Pipeline([*common_steps, ("model", SafePLSRegression(scale=False, max_iter=1000))])
    if candidate.estimator_kind == "pcr_ridge":
        return Pipeline([*common_steps, ("pca", SafePCA(random_state=seed)), ("model", Ridge())])
    if candidate.estimator_kind == "ridge":
        return Pipeline([*common_steps, ("model", Ridge())])
    if candidate.estimator_kind == "elastic_net":
        return Pipeline([*common_steps, ("model", ElasticNet(max_iter=100000, random_state=seed))])
    if candidate.estimator_kind == "bayesian_ridge":
        return Pipeline([*common_steps, ("model", BayesianRidge())])
    raise ValueError(f"Unknown estimator kind: {candidate.estimator_kind}")


def adjusted_param_grid(candidate: Candidate, n_samples: int, n_features: int) -> Dict[str, Sequence]:
    maximum = max(1, min(n_samples - 1, n_features))
    result: Dict[str, Sequence] = {}
    for key, values in candidate.param_grid.items():
        if key.endswith("n_components"):
            valid = [value for value in values if int(value) <= maximum]
            result[key] = valid or [maximum]
        else:
            result[key] = values
    return result


def make_search(
    candidate: Candidate,
    panel: str,
    X: pd.DataFrame,
    y: np.ndarray,
    inner_folds: int,
    seed: int,
    n_jobs: int,
    error_score: str,
) -> GridSearchCV:
    inner = regression_splits(y, inner_folds, seed)
    min_train = min(len(train) for train, _ in inner)
    grid = adjusted_param_grid(candidate, min_train, len(FEATURE_PANELS[panel]))
    return GridSearchCV(
        build_pipeline(candidate, panel, seed),
        grid,
        cv=inner,
        scoring="neg_root_mean_squared_error",
        refit=True,
        n_jobs=n_jobs,
        error_score=np.nan if error_score == "nan" else "raise",
    )


def effective_complexity(estimator: Pipeline) -> tuple[str, float]:
    if "pca" in estimator.named_steps:
        return "PCA components", float(estimator.named_steps["pca"].effective_n_components_)
    model = estimator.named_steps["model"]
    if isinstance(model, SafePLSRegression):
        return "PLS components", float(model.effective_n_components_)
    coefficients = np.asarray(model.coef_).reshape(-1) if hasattr(model, "coef_") else np.array([])
    if isinstance(model, ElasticNet):
        return "nonzero coefficients", float(np.count_nonzero(np.abs(coefficients) > 1e-12))
    return "input coefficients", float(len(coefficients))


def input_permutation_rows(
    estimator: Pipeline,
    X_valid: pd.DataFrame,
    y_valid: np.ndarray,
    baseline_rmse: float,
    groups: Dict[str, Sequence[str]],
    item_label: str,
    selected_model: str,
    selected_panel: str,
    repeat: int,
    fold: int,
    repeats: int,
    seed: int,
) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for item, columns in groups.items():
        deltas = []
        for _ in range(repeats):
            permutation = rng.permutation(len(X_valid))
            permuted = X_valid.copy()
            permuted.loc[:, list(columns)] = X_valid.iloc[permutation][list(columns)].to_numpy()
            prediction = np.ravel(estimator.predict(permuted))
            deltas.append(metrics(y_valid, prediction)["rmse"] - baseline_rmse)
        rows.append(
            {
                "repeat": repeat,
                "fold": fold,
                "selected_model": selected_model,
                "selected_panel": selected_panel,
                item_label: item,
                "input_columns": "|".join(columns),
                "mean_rmse_increase": float(np.mean(deltas)),
                "sd_rmse_increase": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
            }
        )
    return rows


def summarize_importance(table: pd.DataFrame, item_label: str) -> pd.DataFrame:
    return (
        table.groupby(item_label)
        .agg(
            mean_rmse_increase=("mean_rmse_increase", "mean"),
            sd_across_outer_fits=("mean_rmse_increase", "std"),
            median_rmse_increase=("mean_rmse_increase", "median"),
            positive_outer_fits=("mean_rmse_increase", lambda values: int((values > 0).sum())),
            evaluated_outer_fits=("mean_rmse_increase", "size"),
        )
        .reset_index()
        .sort_values("mean_rmse_increase", ascending=False)
    )


def summarize_predictions(predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    repeat_rows = []
    for (workflow, repeat), group in predictions.groupby(["workflow", "repeat"], sort=False):
        ordered = group.sort_values("sample_index")
        if ordered["sample_index"].duplicated().any():
            raise RuntimeError(f"Duplicate OOF predictions found for {workflow}, repeat {repeat}.")
        repeat_rows.append(
            {
                "workflow": workflow,
                "repeat": int(repeat),
                **metrics(ordered["reference"].to_numpy(float), ordered["prediction"].to_numpy(float)),
            }
        )
    repeat_df = pd.DataFrame(repeat_rows)
    rows = []
    for workflow, group in repeat_df.groupby("workflow", sort=False):
        source = predictions.loc[predictions["workflow"] == workflow]
        averaged = source.groupby("sample_index", as_index=False).agg(
            reference=("reference", "first"), prediction=("prediction", "mean")
        )
        pooled = metrics(averaged["reference"].to_numpy(float), averaged["prediction"].to_numpy(float))
        rows.append(
            {
                "workflow": workflow,
                "repeat_mean_r2": float(group["r2"].mean()),
                "repeat_sd_r2": float(group["r2"].std(ddof=1)),
                "repeat_mean_mae": float(group["mae"].mean()),
                "repeat_sd_mae": float(group["mae"].std(ddof=1)),
                "repeat_mean_rmse": float(group["rmse"].mean()),
                "repeat_sd_rmse": float(group["rmse"].std(ddof=1)),
                "averaged_oof_r2": pooled["r2"],
                "averaged_oof_mae": pooled["mae"],
                "averaged_oof_rmse": pooled["rmse"],
            }
        )
    return repeat_df, pd.DataFrame(rows)


def subject_bootstrap(y: np.ndarray, prediction: np.ndarray, iterations: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for iteration in range(iterations):
        index = rng.integers(0, len(y), len(y))
        if len(np.unique(y[index])) < 2:
            continue
        rows.append({"iteration": iteration + 1, **metrics(y[index], prediction[index])})
    if not rows:
        raise RuntimeError("Bootstrap did not produce any valid resamples.")
    return pd.DataFrame(rows)


def fold_metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """One row per workflow-repeat-fold, pooled within the fold."""
    rows = []
    for (workflow, repeat, fold), group in predictions.groupby(["workflow", "repeat", "fold"], sort=False):
        ordered = group.sort_values("sample_index")
        if ordered["sample_index"].duplicated().any():
            raise RuntimeError(f"Duplicate OOF predictions found for {workflow}, repeat {repeat}, fold {fold}.")
        rows.append(
            {
                "workflow": workflow,
                "repeat": int(repeat),
                "fold": int(fold),
                **metrics(ordered["reference"].to_numpy(float), ordered["prediction"].to_numpy(float)),
            }
        )
    return pd.DataFrame(rows)


def metric_distribution_summary(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Distribution of the per-outer-fit metrics for every workflow."""
    rows = []
    for workflow, group in fold_df.groupby("workflow", sort=False):
        for metric in ("r2", "mae", "rmse"):
            values = group[metric].to_numpy(float)
            rows.append(
                {
                    "workflow": workflow,
                    "metric": metric,
                    "n_outer_fits": int(len(values)),
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "min": float(values.min()),
                    "p2_5": float(np.quantile(values, 0.025)),
                    "median": float(np.quantile(values, 0.5)),
                    "p97_5": float(np.quantile(values, 0.975)),
                    "max": float(values.max()),
                }
            )
    return pd.DataFrame(rows)


def between_fit_bootstrap(fold_df: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    """Bootstrap the mean of the observed outer-fit metrics within each workflow."""
    rng = np.random.default_rng(seed)
    rows = []
    for workflow, group in fold_df.groupby("workflow", sort=False):
        for metric in ("r2", "mae", "rmse"):
            values = group[metric].to_numpy(float)
            sample = np.array(
                [float(np.mean(rng.choice(values, size=len(values), replace=True))) for _ in range(iterations)]
            )
            rows.append(
                {
                    "workflow": workflow,
                    "metric": metric,
                    "n_outer_fits": int(len(values)),
                    "iterations": iterations,
                    "mean": float(sample.mean()),
                    "sd": float(sample.std(ddof=1)),
                    "p2_5": float(np.quantile(sample, 0.025)),
                    "median": float(np.quantile(sample, 0.5)),
                    "p97_5": float(np.quantile(sample, 0.975)),
                }
            )
    return pd.DataFrame(rows)


def refit_bootstrap(
    deployment_pipeline: Pipeline,
    X_raw: pd.DataFrame,
    y: np.ndarray,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    """Refit the fixed deployment pipeline on subject-bootstrap resamples and score held-out subjects."""
    rng = np.random.default_rng(seed)
    rows = []
    sample_index = np.arange(len(y))
    for iteration in range(iterations):
        resampled = rng.choice(sample_index, size=len(y), replace=True)
        held_out = np.unique(np.setdiff1d(sample_index, resampled))
        if len(held_out) < 5 or len(np.unique(y[held_out])) < 2:
            continue
        pipe = clone(deployment_pipeline)
        pipe.fit(X_raw.iloc[resampled], y[resampled])
        prediction = np.ravel(pipe.predict(X_raw.iloc[held_out]))
        rows.append({"iteration": iteration + 1, **metrics(y[held_out], prediction)})
    if not rows:
        raise RuntimeError("Refitting bootstrap did not produce any valid held-out resamples.")
    return pd.DataFrame(rows)


def summarize_refit_bootstrap(bootstrap_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ("r2", "mae", "rmse"):
        values = bootstrap_table[metric].to_numpy(float)
        rows.append(
            {
                "metric": metric,
                "n_resamples": int(len(values)),
                "mean": float(values.mean()),
                "sd": float(values.std(ddof=1)),
                "p2_5": float(np.quantile(values, 0.025)),
                "median": float(np.quantile(values, 0.5)),
                "p97_5": float(np.quantile(values, 0.975)),
            }
        )
    return pd.DataFrame(rows)


def plot_fold_distribution(output_dir: Path, fold_df: pd.DataFrame) -> None:
    configure_plot_fonts()
    order = [name for name in [*MODEL_NAMES, "nested_selected", "Dummy_mean"] if name in set(fold_df["workflow"])]
    labels = [DISPLAY_NAMES[name] for name in order]
    panels = [("r2", "R2"), ("mae", "MAE (g/L)"), ("rmse", "RMSE (g/L)")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=180, constrained_layout=True)
    for ax, (metric, label) in zip(axes, panels):
        data = [fold_df.loc[fold_df["workflow"] == name, metric].to_numpy(float) for name in order]
        ax.boxplot(data, labels=labels, showfliers=True)
        means = [float(group[metric].mean()) for name, group in [(n, fold_df.loc[fold_df["workflow"] == n]) for n in order]]
        for position, value in enumerate(means, start=1):
            ax.plot(position, value, marker="o", color="#b44b4b", markersize=4)
        ax.axvline(order.index("nested_selected") + 1, color="#777777", linestyle="--", linewidth=0.8)
        ax.set_ylabel(label)
        ax.set_title(f"Outer-fit {label}")
        ax.tick_params(axis="x", rotation=35)
    save_figure(fig, output_dir, "repeat_fold_metric_distribution")
    plt.close(fig)


def configure_plot_fonts() -> None:
    """Increase default font sizes so that published figures are readable."""
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 16,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
        }
    )


def save_figure(fig, output_dir: Path, name: str, png_dpi: int = 180) -> None:
    """Save a figure as PNG (web/preview) and JPG at 600 dpi (print/publication)."""
    fig.savefig(output_dir / f"{name}.png", bbox_inches="tight", dpi=png_dpi)
    fig.savefig(output_dir / f"{name}.jpg", bbox_inches="tight", dpi=600)


def plot_outputs(
    output_dir: Path,
    summary: pd.DataFrame,
    model_frequency: pd.DataFrame,
    panel_frequency: pd.DataFrame,
    averaged: pd.DataFrame,
    wavelength_importance: pd.DataFrame,
    band_importance: pd.DataFrame,
    total_outer_fits: int,
) -> tuple[dict, dict]:
    configure_plot_fonts()
    fixed = summary.loc[summary["workflow"].isin(MODEL_NAMES)].sort_values("repeat_mean_rmse")
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5), dpi=180, constrained_layout=True)
    axes[0].barh(
        [DISPLAY_NAMES[name] for name in fixed["workflow"]],
        fixed["repeat_mean_rmse"],
        xerr=fixed["repeat_sd_rmse"],
        color="#2b6f77",
    )
    primary = summary.loc[summary["workflow"] == "nested_selected"].iloc[0]
    axes[0].axvline(primary["repeat_mean_rmse"], color="#b44b4b", linestyle="--", label="Nested selection")
    axes[0].set_xlabel("RMSE (g/L), mean +/- SD")
    axes[0].set_title("Model-family performance")
    axes[0].legend(frameon=False)

    axes[1].bar(
        [DISPLAY_NAMES[name] for name in model_frequency["selected_model"]],
        model_frequency["selected_times"],
        color="#4d7b42",
    )
    axes[1].set_ylabel(f"Selected outer fits (n={total_outer_fits})")
    axes[1].set_title("Inner-CV model selection")
    axes[1].tick_params(axis="x", rotation=35)

    axes[2].bar(
        [PANEL_DISPLAY_NAMES[name] for name in panel_frequency["selected_panel"]],
        panel_frequency["selected_times"],
        color="#87643e",
    )
    axes[2].set_ylabel(f"Selected outer fits (n={total_outer_fits})")
    axes[2].set_title("Inner-CV feature-panel selection")
    axes[2].tick_params(axis="x", rotation=25)
    save_figure(fig, output_dir, "model_performance_and_selection")
    plt.close(fig)

    y = averaged["reference"].to_numpy(float)
    pred = averaged["prediction"].to_numpy(float)
    regression = stats.linregress(y, pred)
    limit_min = min(y.min(), pred.min()) - 3
    limit_max = max(y.max(), pred.max()) + 3
    fig, ax = plt.subplots(figsize=(7, 6), dpi=180, constrained_layout=True)
    ax.scatter(y, pred, s=30, alpha=0.75, color="#2b6f77", edgecolor="white", linewidth=0.4)
    x_line = np.linspace(limit_min, limit_max, 100)
    ax.plot(x_line, x_line, color="#777777", linestyle="--", label="Identity")
    ax.plot(x_line, regression.slope * x_line + regression.intercept, color="#b44b4b", label="Linear fit")
    ax.text(
        0.04,
        0.96,
        f"Predicted = {regression.slope:.4f} x reference + {regression.intercept:.4f}\nr = {regression.rvalue:.4f}",
        transform=ax.transAxes,
        va="top",
    )
    ax.set_xlim(limit_min, limit_max)
    ax.set_ylim(limit_min, limit_max)
    ax.set_xlabel("Reference Hb (g/L)")
    ax.set_ylabel("Averaged OOF predicted Hb (g/L)")
    ax.legend(frameon=False, loc="upper right")
    save_figure(fig, output_dir, "oof_scatter_regression")
    plt.close(fig)

    difference = pred - y
    mean_pair = (pred + y) / 2.0
    bias = float(np.mean(difference))
    sd = float(np.std(difference, ddof=1))
    lower = bias - 1.96 * sd
    upper = bias + 1.96 * sd
    proportional = stats.linregress(mean_pair, difference)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=180, constrained_layout=True)
    ax.scatter(mean_pair, difference, s=30, alpha=0.75, color="#2b6f77", edgecolor="white", linewidth=0.4)
    ax.axhline(bias, color="#b44b4b", label=f"Bias {bias:.2f}")
    ax.axhline(lower, color="#777777", linestyle="--", label=f"95% LoA {lower:.2f}, {upper:.2f}")
    ax.axhline(upper, color="#777777", linestyle="--")
    ax.set_xlabel("Mean of reference and predicted Hb (g/L)")
    ax.set_ylabel("Prediction - reference (g/L)")
    ax.legend(frameon=False)
    save_figure(fig, output_dir, "bland_altman")
    plt.close(fig)

    wavelength_plot = wavelength_importance.sort_values("mean_rmse_increase").copy()
    band_plot = band_importance.sort_values("mean_rmse_increase").copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), dpi=180, constrained_layout=True)
    axes[0].barh(
        wavelength_plot["wavelength"],
        wavelength_plot["mean_rmse_increase"],
        xerr=wavelength_plot["sd_across_outer_fits"],
        color="#4d7b42",
    )
    axes[0].axvline(0, color="#777777", linewidth=0.8)
    axes[0].set_xlabel("Validation RMSE increase (g/L)")
    axes[0].set_title("Input-wavelength permutation")
    axes[1].barh(
        band_plot["spectral_band"],
        band_plot["mean_rmse_increase"],
        xerr=band_plot["sd_across_outer_fits"],
        color="#87643e",
    )
    axes[1].axvline(0, color="#777777", linewidth=0.8)
    axes[1].set_xlabel("Validation RMSE increase (g/L)")
    axes[1].set_title("Grouped spectral-band permutation")
    save_figure(fig, output_dir, "oof_permutation_importance")
    plt.close(fig)

    return (
        {
            "slope": float(regression.slope),
            "intercept": float(regression.intercept),
            "pearson_r": float(regression.rvalue),
            "p_value": float(regression.pvalue),
            "linear_r2": float(regression.rvalue**2),
        },
        {
            "bias": bias,
            "sd_difference": sd,
            "lower_loa": lower,
            "upper_loa": upper,
            "proportional_bias_slope": float(proportional.slope),
            "proportional_bias_p": float(proportional.pvalue),
        },
    )


def write_report(
    output_dir: Path,
    args: argparse.Namespace,
    summary: pd.DataFrame,
    model_frequency: pd.DataFrame,
    panel_frequency: pd.DataFrame,
    model_panel_frequency: pd.DataFrame,
    complexity: pd.DataFrame,
    regression: dict,
    bland_altman: dict,
    bootstrap: pd.DataFrame,
    deployment: dict,
    distribution: pd.DataFrame,
    between_boot: pd.DataFrame,
    deployment_refit_summary: pd.DataFrame,
) -> None:
    primary = summary.loc[summary["workflow"] == "nested_selected"].iloc[0]
    baseline = summary.loc[summary["workflow"] == "Dummy_mean"].iloc[0]
    fixed = summary.loc[summary["workflow"].isin(MODEL_NAMES)].sort_values("repeat_mean_rmse")
    intervals = bootstrap[["r2", "mae", "rmse"]].quantile([0.025, 0.975])
    total_outer_fits = args.repeats * args.outer_folds
    dist_primary = distribution.loc[distribution["workflow"] == "nested_selected"].set_index("metric")
    boot_primary = between_boot.loc[between_boot["workflow"] == "nested_selected"].set_index("metric")
    refit = deployment_refit_summary.set_index("metric")

    def dist_line(metric: str) -> str:
        row = dist_primary.loc[metric]
        return (
            f"mean={row['mean']:.4f} SD={row['sd']:.4f}; min={row['min']:.4f}, "
            f"median={row['median']:.4f}, max={row['max']:.4f}; 2.5-97.5 pct={row['p2_5']:.4f}-{row['p97_5']:.4f}."
        )

    lines = [
        "Nested feature-panel and model-selection report",
        "===============================================",
        "",
        "Method",
        "------",
        "Three candidate feature panels were declared in source code before resampling: raw18, raw_normalized36, and full44.",
        f"Feature panel, model family, and hyperparameters were selected only within {args.inner_folds}-fold inner CV.",
        f"Primary performance is the mean +/- SD of complete OOF metrics from {args.repeats} repeated {args.outer_folds}-fold outer CV.",
        "Averaged OOF predictions are secondary summaries used for regression, agreement, and fixed-prediction bootstrap analyses.",
        "",
        "Primary performance",
        "-------------------",
        f"R2={primary['repeat_mean_r2']:.4f} +/- {primary['repeat_sd_r2']:.4f}; MAE={primary['repeat_mean_mae']:.4f} +/- {primary['repeat_sd_mae']:.4f} g/L; RMSE={primary['repeat_mean_rmse']:.4f} +/- {primary['repeat_sd_rmse']:.4f} g/L.",
        f"Averaged OOF: R2={primary['averaged_oof_r2']:.4f}; MAE={primary['averaged_oof_mae']:.4f} g/L; RMSE={primary['averaged_oof_rmse']:.4f} g/L.",
        f"Mean baseline: R2={baseline['repeat_mean_r2']:.4f}; MAE={baseline['repeat_mean_mae']:.4f} g/L; RMSE={baseline['repeat_mean_rmse']:.4f} g/L.",
        "",
        f"Outer-fit metric distribution (n={total_outer_fits} primary outer fits)",
        "---------------------------------------------------------------------",
        "Per-outer-fit values are pooled OOF metrics computed within each fold; the distribution describes between-outer-fit variability.",
        f"R2: {dist_line('r2')}",
        f"MAE: {dist_line('mae')}",
        f"RMSE: {dist_line('rmse')}",
        "The full per-workflow distribution is in metric_distribution_summary.csv; per-fit values are in fold_metrics.csv.",
        "",
        "Between-outer-fit bootstrap (95% CI of the mean)",
        "--------------------------------------------------",
        f"Bootstrap over the {total_outer_fits} observed outer-fit metrics ({args.bootstrap} resamples), nested-selection workflow:",
        f"R2 {boot_primary.loc['r2','p2_5']:.4f} to {boot_primary.loc['r2','p97_5']:.4f} (median {boot_primary.loc['r2','median']:.4f}); "
        f"MAE {boot_primary.loc['mae','p2_5']:.4f} to {boot_primary.loc['mae','p97_5']:.4f} g/L; "
        f"RMSE {boot_primary.loc['rmse','p2_5']:.4f} to {boot_primary.loc['rmse','p97_5']:.4f} g/L.",
        "",
        "Model-family results with inner-CV feature-panel selection",
        "----------------------------------------------------------",
        fixed.to_string(index=False),
        "",
        "Primary model-selection frequency",
        "---------------------------------",
        model_frequency.to_string(index=False),
        "",
        "Primary feature-panel selection frequency",
        "-----------------------------------------",
        panel_frequency.to_string(index=False),
        "",
        "Primary model-panel selection frequency",
        "---------------------------------------",
        model_panel_frequency.to_string(index=False),
        "",
        "Effective complexity of primary outer fits",
        "------------------------------------------",
        complexity.to_string(index=False),
        "",
        "Averaged OOF regression and agreement",
        "-------------------------------------",
        f"Regression: predicted Hb = {regression['slope']:.4f} x reference Hb + {regression['intercept']:.4f}; r={regression['pearson_r']:.4f}; p={regression['p_value']:.3g}.",
        f"Bland-Altman bias={bland_altman['bias']:.4f} g/L; 95% limits of agreement={bland_altman['lower_loa']:.4f} to {bland_altman['upper_loa']:.4f} g/L; proportional-bias slope={bland_altman['proportional_bias_slope']:.4f}; p={bland_altman['proportional_bias_p']:.3g}.",
        f"Subject bootstrap intervals conditional on fixed averaged OOF predictions: R2 {intervals.loc[0.025,'r2']:.4f} to {intervals.loc[0.975,'r2']:.4f}; MAE {intervals.loc[0.025,'mae']:.4f} to {intervals.loc[0.975,'mae']:.4f} g/L; RMSE {intervals.loc[0.025,'rmse']:.4f} to {intervals.loc[0.975,'rmse']:.4f} g/L.",
        "",
        "Deployment refitting bootstrap",
        "------------------------------",
        f"Method: the deployed pipeline (model={deployment['selected_model']}, panel={deployment['selected_panel']}, "
        f"hyperparameters fixed by inner CV) was refitted on {refit.loc['rmse','n_resamples']:.0f} subject-bootstrap resamples "
        "and scored on the subjects absent from each resample (out-of-bag). This captures refitting and resampling uncertainty "
        "for the fixed deployment specification only; it does not include the model/panel selection step.",
        f"R2 {refit.loc['r2','p2_5']:.4f} to {refit.loc['r2','p97_5']:.4f} (median {refit.loc['r2','median']:.4f}); "
        f"MAE {refit.loc['mae','p2_5']:.4f} to {refit.loc['mae','p97_5']:.4f} g/L; "
        f"RMSE {refit.loc['rmse','p2_5']:.4f} to {refit.loc['rmse','p97_5']:.4f} g/L.",
        "",
        "Permutation-importance interpretation",
        "-------------------------------------",
        "Permutation is applied to raw wavelength inputs before feature generation, so all dependent engineered features change coherently.",
        "Wavelength and grouped-band importance describe predictive dependence, not independent physiological or causal effects.",
        "",
        "Methodological notes",
        "--------------------",
        "1. Feature engineering: the OD_* and Hb_visible_OD_minus_NIR features are log-ratio transforms of the uncalibrated "
        "channel responses (arbitrary units), not true optical density or absorbance. The mean-normalized features "
        "(normMeanR_*) are linearly dependent within each sample (the 18 values sum to a constant), so the 44 engineered "
        "features overstate the number of independent dimensions; regularized and dimension-reducing estimators used here "
        "remain compatible with this redundancy.",
        f"2. Model and panel selection stability: selection was restricted to inner CV, but the inner-CV winner was not stable "
        f"across the {total_outer_fits} primary outer fits. For example, BayesianRidge was never selected although its mean "
        "out-of-fold metrics were the best, and the full-data deployment search selected Ridge. This reflects finite-sample "
        "selection noise and is reported descriptively; the primary metrics already account for the full selection procedure "
        "because every outer prediction was produced by a model chosen without that fold's targets.",
        "3. Generalization scope: results come from a single 130-participant dataset measured with one AS7265x prototype. "
        "No independent or external validation cohort is available; the reported performance is internal cross-validation and "
        "may not transfer to other devices, sites, populations, operators, or measurement conditions.",
        f"4. Clinical interpretation: the Bland-Altman 95% limits of agreement of {bland_altman['lower_loa']:.4f} to "
        f"{bland_altman['upper_loa']:.4f} g/L are wider than commonly cited clinical acceptability targets (often +/-5 to +/-8 "
        "g/L for point-of-care devices); clinical suitability should be judged against a pre-specified acceptable agreement "
        "limit and an independent evaluation.",
        "",
        "Full-data deployment fit",
        "------------------------",
        f"Inner-CV selected model={deployment['selected_model']}; feature panel={deployment['selected_panel']}; parameters={deployment['best_params']}; training re-substitution RMSE={deployment['training_rmse']:.4f} g/L.",
        "Training re-substitution metrics are not estimates of generalization performance.",
    ]
    (output_dir / "model_results_report.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    input_path = (root / args.input).resolve()
    output_dir = (root / args.output_dir).resolve()
    data = validate_input(pd.read_csv(input_path))
    validate_arguments(args, len(data))
    output_dir.mkdir(parents=True, exist_ok=True)

    X_raw = data[WAVE_COLS].copy()
    y = data[TARGET_COL].to_numpy(dtype=float)
    ids = data["ID"].to_numpy()
    candidates = model_candidates()
    wavelength_groups = {column: (column,) for column in WAVE_COLS}

    selected_rows: list[dict] = []
    family_rows: list[dict] = []
    model_panel_rows: list[dict] = []
    prediction_rows: list[dict] = []
    wavelength_importance_rows: list[dict] = []
    band_importance_rows: list[dict] = []

    for repeat_idx in range(args.repeats):
        repeat = repeat_idx + 1
        repeat_seed = args.seed + repeat_idx * 10000
        outer = regression_splits(y, args.outer_folds, repeat_seed + 7000)
        for fold, (train_idx, valid_idx) in enumerate(outer, start=1):
            print(f"[model] repeat {repeat}/{args.repeats}, fold {fold}/{args.outer_folds}", flush=True)
            family_winners = []

            for candidate in candidates:
                panel_runs = []
                for panel in FEATURE_PANELS:
                    search = make_search(
                        candidate,
                        panel,
                        X_raw.iloc[train_idx],
                        y[train_idx],
                        args.inner_folds,
                        repeat_seed + 7100 + fold,
                        args.n_jobs,
                        args.error_score,
                    )
                    search.fit(X_raw.iloc[train_idx], y[train_idx])
                    prediction = np.ravel(search.best_estimator_.predict(X_raw.iloc[valid_idx]))
                    result = metrics(y[valid_idx], prediction)
                    label, value = effective_complexity(search.best_estimator_)
                    model_panel_rows.append(
                        {
                            "repeat": repeat,
                            "fold": fold,
                            "model": candidate.name,
                            "feature_panel": panel,
                            "n_engineered_features": len(FEATURE_PANELS[panel]),
                            "n_train": len(train_idx),
                            "n_valid": len(valid_idx),
                            "inner_best_rmse": float(-search.best_score_),
                            **result,
                            "complexity_label": label,
                            "effective_complexity": value,
                            "best_params": json.dumps(search.best_params_, ensure_ascii=True, sort_keys=True),
                        }
                    )
                    panel_runs.append((panel, search, prediction, result))

                finite_panels = [run for run in panel_runs if np.isfinite(run[1].best_score_)]
                if not finite_panels:
                    raise RuntimeError(f"No feature panel produced a finite inner-CV score for {candidate.name}.")
                panel, search, prediction, result = max(finite_panels, key=lambda run: run[1].best_score_)
                label, value = effective_complexity(search.best_estimator_)
                family_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "model": candidate.name,
                        "selected_panel": panel,
                        "n_engineered_features": len(FEATURE_PANELS[panel]),
                        "n_train": len(train_idx),
                        "n_valid": len(valid_idx),
                        "inner_best_rmse": float(-search.best_score_),
                        **result,
                        "complexity_label": label,
                        "effective_complexity": value,
                        "best_params": json.dumps(search.best_params_, ensure_ascii=True, sort_keys=True),
                    }
                )
                family_winners.append((candidate, panel, search, prediction, result))
                for sample_idx, value_pred in zip(valid_idx, prediction):
                    prediction_rows.append(
                        {
                            "workflow": candidate.name,
                            "repeat": repeat,
                            "fold": fold,
                            "selected_model": candidate.name,
                            "selected_panel": panel,
                            "sample_index": int(sample_idx),
                            "ID": ids[sample_idx],
                            "reference": y[sample_idx],
                            "prediction": float(value_pred),
                        }
                    )

            finite_families = [run for run in family_winners if np.isfinite(run[2].best_score_)]
            if not finite_families:
                raise RuntimeError("No model-panel combination produced a finite inner-CV score.")
            candidate, panel, search, selected_prediction, selected_metric = max(
                finite_families, key=lambda run: run[2].best_score_
            )
            label, value = effective_complexity(search.best_estimator_)
            selected_rows.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "selected_model": candidate.name,
                    "selected_panel": panel,
                    "n_engineered_features": len(FEATURE_PANELS[panel]),
                    "n_train": len(train_idx),
                    "n_valid": len(valid_idx),
                    "inner_best_rmse": float(-search.best_score_),
                    **selected_metric,
                    "complexity_label": label,
                    "effective_complexity": value,
                    "best_params": json.dumps(search.best_params_, ensure_ascii=True, sort_keys=True),
                }
            )

            wavelength_importance_rows.extend(
                input_permutation_rows(
                    search.best_estimator_,
                    X_raw.iloc[valid_idx],
                    y[valid_idx],
                    selected_metric["rmse"],
                    wavelength_groups,
                    "wavelength",
                    candidate.name,
                    panel,
                    repeat,
                    fold,
                    args.permutation_repeats,
                    repeat_seed + 9000 + fold,
                )
            )
            band_importance_rows.extend(
                input_permutation_rows(
                    search.best_estimator_,
                    X_raw.iloc[valid_idx],
                    y[valid_idx],
                    selected_metric["rmse"],
                    SPECTRAL_BANDS,
                    "spectral_band",
                    candidate.name,
                    panel,
                    repeat,
                    fold,
                    args.permutation_repeats,
                    repeat_seed + 9500 + fold,
                )
            )
            for sample_idx, value_pred in zip(valid_idx, selected_prediction):
                prediction_rows.append(
                    {
                        "workflow": "nested_selected",
                        "repeat": repeat,
                        "fold": fold,
                        "selected_model": candidate.name,
                        "selected_panel": panel,
                        "sample_index": int(sample_idx),
                        "ID": ids[sample_idx],
                        "reference": y[sample_idx],
                        "prediction": float(value_pred),
                    }
                )

            dummy = DummyRegressor(strategy="mean").fit(np.zeros((len(train_idx), 1)), y[train_idx])
            dummy_prediction = dummy.predict(np.zeros((len(valid_idx), 1)))
            for sample_idx, value_pred in zip(valid_idx, dummy_prediction):
                prediction_rows.append(
                    {
                        "workflow": "Dummy_mean",
                        "repeat": repeat,
                        "fold": fold,
                        "selected_model": "Dummy_mean",
                        "selected_panel": "none",
                        "sample_index": int(sample_idx),
                        "ID": ids[sample_idx],
                        "reference": y[sample_idx],
                        "prediction": float(value_pred),
                    }
                )

    selected_df = pd.DataFrame(selected_rows).sort_values(["repeat", "fold"])
    family_df = pd.DataFrame(family_rows).sort_values(["repeat", "fold", "model"])
    model_panel_df = pd.DataFrame(model_panel_rows).sort_values(["repeat", "fold", "model", "feature_panel"])
    predictions_df = pd.DataFrame(prediction_rows).sort_values(["workflow", "repeat", "sample_index"])
    expected_predictions = (len(MODEL_NAMES) + 2) * args.repeats * len(data)
    if len(predictions_df) != expected_predictions:
        raise RuntimeError(f"Prediction row mismatch: expected {expected_predictions}, found {len(predictions_df)}.")
    counts = predictions_df.groupby(["workflow", "repeat"])["sample_index"].nunique()
    if not (counts == len(data)).all():
        raise RuntimeError("At least one workflow-repeat combination lacks one OOF prediction per sample.")

    repeat_df, summary_df = summarize_predictions(predictions_df)
    fold_metrics_df = fold_metrics_table(predictions_df)
    distribution_df = metric_distribution_summary(fold_metrics_df)
    between_boot_df = between_fit_bootstrap(fold_metrics_df, args.bootstrap, args.seed + 13000)
    model_frequency_df = selected_df.groupby("selected_model").size().rename("selected_times").reset_index()
    panel_frequency_df = selected_df.groupby("selected_panel").size().rename("selected_times").reset_index()
    model_panel_frequency_df = (
        selected_df.groupby(["selected_model", "selected_panel"]).size().rename("selected_times").reset_index()
    )
    complexity_df = (
        selected_df.groupby(["selected_model", "selected_panel", "complexity_label"])
        .agg(
            selected_times=("fold", "count"),
            mean_effective_complexity=("effective_complexity", "mean"),
            min_effective_complexity=("effective_complexity", "min"),
            max_effective_complexity=("effective_complexity", "max"),
        )
        .reset_index()
    )
    wavelength_importance_fold_df = pd.DataFrame(wavelength_importance_rows)
    wavelength_importance_df = summarize_importance(wavelength_importance_fold_df, "wavelength")
    band_importance_fold_df = pd.DataFrame(band_importance_rows)
    band_importance_df = summarize_importance(band_importance_fold_df, "spectral_band")

    primary_predictions = predictions_df.loc[predictions_df["workflow"] == "nested_selected"]
    averaged = primary_predictions.groupby("sample_index", as_index=False).agg(
        ID=("ID", "first"), reference=("reference", "first"), prediction=("prediction", "mean")
    )
    averaged["residual_prediction_minus_reference"] = averaged["prediction"] - averaged["reference"]
    bootstrap_df = subject_bootstrap(
        averaged["reference"].to_numpy(float),
        averaged["prediction"].to_numpy(float),
        args.bootstrap,
        args.seed + 12000,
    )
    regression, bland_altman = plot_outputs(
        output_dir,
        summary_df,
        model_frequency_df,
        panel_frequency_df,
        averaged,
        wavelength_importance_df,
        band_importance_df,
        args.repeats * args.outer_folds,
    )
    plot_fold_distribution(output_dir, fold_metrics_df)

    deployment_runs = []
    for candidate in candidates:
        for panel in FEATURE_PANELS:
            search = make_search(
                candidate,
                panel,
                X_raw,
                y,
                args.inner_folds,
                args.seed + 15000,
                args.n_jobs,
                args.error_score,
            )
            search.fit(X_raw, y)
            deployment_runs.append((candidate, panel, search))
    finite_deployment = [run for run in deployment_runs if np.isfinite(run[2].best_score_)]
    if not finite_deployment:
        raise RuntimeError("No deployment model-panel combination produced a finite inner-CV score.")
    deployment_candidate, deployment_panel, deployment_search = max(
        finite_deployment, key=lambda run: run[2].best_score_
    )
    training_prediction = np.ravel(deployment_search.best_estimator_.predict(X_raw))
    deployment_metric = metrics(y, training_prediction)
    deployment = {
        "selected_model": deployment_candidate.name,
        "selected_panel": deployment_panel,
        "n_engineered_features": len(FEATURE_PANELS[deployment_panel]),
        "best_params": deployment_search.best_params_,
        "inner_cv_rmse": float(-deployment_search.best_score_),
        "training_r2": deployment_metric["r2"],
        "training_mae": deployment_metric["mae"],
        "training_rmse": deployment_metric["rmse"],
        "expected_raw_input_features": WAVE_COLS,
        "engineered_features": list(FEATURE_PANELS[deployment_panel]),
    }
    joblib.dump(deployment_search.best_estimator_, output_dir / "deployment_model.joblib")
    deployment_refit_boot_df = refit_bootstrap(
        deployment_search.best_estimator_,
        X_raw,
        y,
        args.refit_bootstrap,
        args.seed + 14000,
    )
    deployment_refit_summary = summarize_refit_bootstrap(deployment_refit_boot_df)

    all_feature_values = build_all_features(data)
    feature_values = pd.concat(
        [data[["ID", TARGET_COL]].reset_index(drop=True), all_feature_values.reset_index(drop=True)], axis=1
    )
    panel_definitions = pd.DataFrame(
        [
            {
                "feature_panel": panel,
                "n_features": len(features),
                "features": "|".join(features),
                "selection_scope": "inner cross-validation only",
            }
            for panel, features in FEATURE_PANELS.items()
        ]
    )
    feature_dictionary().to_csv(output_dir / "feature_dictionary.csv", index=False, encoding="utf-8-sig")
    panel_definitions.to_csv(output_dir / "feature_panel_definitions.csv", index=False, encoding="utf-8-sig")
    feature_values.to_csv(output_dir / "feature_values.csv", index=False, encoding="utf-8-sig")
    selected_df.to_csv(output_dir / "outer_fold_results.csv", index=False, encoding="utf-8-sig")
    family_df.to_csv(output_dir / "all_model_outer_fold_results.csv", index=False, encoding="utf-8-sig")
    model_panel_df.to_csv(output_dir / "all_model_panel_outer_fold_results.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(output_dir / "oof_predictions.csv", index=False, encoding="utf-8-sig")
    averaged.to_csv(output_dir / "averaged_oof_predictions.csv", index=False, encoding="utf-8-sig")
    repeat_df.to_csv(output_dir / "repeat_metrics.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(output_dir / "model_performance_summary.csv", index=False, encoding="utf-8-sig")
    model_frequency_df.to_csv(output_dir / "model_selection_frequency.csv", index=False, encoding="utf-8-sig")
    panel_frequency_df.to_csv(output_dir / "feature_panel_selection_frequency.csv", index=False, encoding="utf-8-sig")
    model_panel_frequency_df.to_csv(
        output_dir / "model_panel_selection_frequency.csv", index=False, encoding="utf-8-sig"
    )
    complexity_df.to_csv(output_dir / "effective_model_complexity.csv", index=False, encoding="utf-8-sig")
    wavelength_importance_fold_df.to_csv(
        output_dir / "oof_wavelength_permutation_importance_by_fold.csv", index=False, encoding="utf-8-sig"
    )
    wavelength_importance_df.to_csv(
        output_dir / "oof_wavelength_permutation_importance_summary.csv", index=False, encoding="utf-8-sig"
    )
    band_importance_fold_df.to_csv(
        output_dir / "oof_spectral_band_permutation_importance_by_fold.csv", index=False, encoding="utf-8-sig"
    )
    band_importance_df.to_csv(
        output_dir / "oof_spectral_band_permutation_importance_summary.csv", index=False, encoding="utf-8-sig"
    )
    bootstrap_df.to_csv(output_dir / "averaged_oof_bootstrap.csv", index=False, encoding="utf-8-sig")
    fold_metrics_df.to_csv(output_dir / "fold_metrics.csv", index=False, encoding="utf-8-sig")
    distribution_df.to_csv(output_dir / "metric_distribution_summary.csv", index=False, encoding="utf-8-sig")
    between_boot_df.to_csv(output_dir / "between_fit_bootstrap_ci.csv", index=False, encoding="utf-8-sig")
    deployment_refit_summary.to_csv(
        output_dir / "deployment_refit_bootstrap.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([regression]).to_csv(
        output_dir / "scatter_regression_statistics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([bland_altman]).to_csv(
        output_dir / "bland_altman_statistics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        {"ID": data["ID"], "reference": y, "deployment_training_prediction": training_prediction}
    ).to_csv(output_dir / "deployment_training_predictions.csv", index=False, encoding="utf-8-sig")
    (output_dir / "deployment_model_metadata.json").write_text(
        json.dumps(deployment, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    write_report(
        output_dir,
        args,
        summary_df,
        model_frequency_df,
        panel_frequency_df,
        model_panel_frequency_df,
        complexity_df,
        regression,
        bland_altman,
        bootstrap_df,
        deployment,
        distribution_df,
        between_boot_df,
        deployment_refit_summary,
    )

    source_files = [
        Path(__file__).resolve(),
        root / "hb_model" / "features.py",
        root / "hb_model" / "estimators.py",
    ]
    config = vars(args) | {
        "input_sha256": file_sha256(input_path),
        "source_sha256": {path.relative_to(root).as_posix(): file_sha256(path) for path in source_files},
        "samples": len(data),
        "body_temperature_role": "quality-control covariate; excluded from all prediction features",
        "feature_panels": {name: list(features) for name, features in FEATURE_PANELS.items()},
        "panel_selection_scope": "inner cross-validation only",
        "models": list(MODEL_NAMES),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "joblib": joblib.__version__,
        },
    }
    (output_dir / "analysis_config.json").write_text(
        json.dumps(config, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    print(f"Model analysis complete: {output_dir}")


if __name__ == "__main__":
    main()
