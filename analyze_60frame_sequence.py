#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Quantify within-placement frame stability and aggregation sensitivity."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from hb_model import TEMP_COL, WAVE_COLS


EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/Raw_Data")
    parser.add_argument("--model-input", default="data/model_input_samples.csv")
    parser.add_argument("--output-dir", default="outputs/sequence_quality")
    parser.add_argument("--expected-frames", type=int, default=60)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def numeric_id(path: Path) -> float:
    try:
        return float(path.stem)
    except ValueError as exc:
        raise ValueError(f"Raw-data filename must be a numeric sample ID: {path.name}") from exc


def huber_location(values: np.ndarray, tuning: float = 1.5, iterations: int = 50) -> float:
    values = np.asarray(values, dtype=float)
    center = float(np.median(values))
    mad = float(np.median(np.abs(values - center)))
    scale = 1.4826 * mad
    if scale <= EPS:
        return float(np.mean(values))
    for _ in range(iterations):
        residual = (values - center) / scale
        weights = np.ones_like(residual)
        mask = np.abs(residual) > tuning
        weights[mask] = tuning / np.abs(residual[mask])
        updated = float(np.sum(weights * values) / np.sum(weights))
        if abs(updated - center) <= 1e-10 * max(1.0, abs(center)):
            return updated
        center = updated
    return center


def lag1_autocorrelation(values: np.ndarray) -> float:
    x = np.asarray(values[:-1], dtype=float)
    y = np.asarray(values[1:], dtype=float)
    if len(x) < 2 or np.std(x, ddof=1) <= EPS or np.std(y, ddof=1) <= EPS:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def robust_outlier_mask(values: np.ndarray, threshold: float = 4.5) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = 1.4826 * mad
    if scale <= EPS:
        sd = float(np.std(values, ddof=1))
        if sd <= EPS:
            return np.zeros(len(values), dtype=bool)
        score = np.abs(values - float(np.mean(values))) / sd
    else:
        score = np.abs(values - median) / scale
    return score > threshold


def effective_frame_count(n_frames: int, rho: float) -> float:
    if not np.isfinite(rho):
        return float(n_frames)
    positive_rho = float(np.clip(rho, 0.0, 0.99))
    return float(np.clip(n_frames * (1.0 - positive_rho) / (1.0 + positive_rho), 1.0, n_frames))


def read_sequences(raw_dir: Path, expected_frames: int) -> dict[float, pd.DataFrame]:
    files = sorted(raw_dir.glob("*.csv"), key=numeric_id)
    if not files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir}")
    sequences: dict[float, pd.DataFrame] = {}
    required = [*WAVE_COLS, TEMP_COL]
    for path in files:
        sample_id = numeric_id(path)
        if sample_id in sequences:
            raise ValueError(f"Duplicate raw-data sample ID: {sample_id:g}")
        frame = pd.read_csv(path)
        missing = [column for column in required if column not in frame.columns]
        extra = [column for column in frame.columns if column not in required]
        if missing or extra:
            raise ValueError(f"{path.name} has missing columns {missing} and unexpected columns {extra}")
        frame = frame[required].apply(pd.to_numeric, errors="raise")
        if len(frame) != expected_frames:
            raise ValueError(f"{path.name} contains {len(frame)} rows; expected {expected_frames}")
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{path.name} contains non-finite values")
        if (frame[WAVE_COLS].to_numpy(dtype=float) <= 0).any():
            raise ValueError(f"{path.name} contains non-positive spectral values")
        sequences[sample_id] = frame
    return sequences


def summarize_sequences(
    sequences: dict[float, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame]]:
    long_rows: list[dict] = []
    subject_rows: list[dict] = []
    aggregate_rows = {name: [] for name in ("mean", "median", "trim10", "huber")}

    for sample_id, frame in sequences.items():
        n_frames = len(frame)
        frame_index = np.arange(n_frames, dtype=float)
        comparison_window = min(10, max(1, n_frames // 2))
        channel_rows = []
        for wavelength in WAVE_COLS:
            values = frame[wavelength].to_numpy(dtype=float)
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1))
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median)))
            slope = float(stats.linregress(frame_index, values).slope)
            first_window = float(np.mean(values[:comparison_window]))
            last_window = float(np.mean(values[-comparison_window:]))
            start_end_change_pct = 100.0 * (last_window - first_window) / max(abs(mean), EPS)
            relative_total_slope_pct = 100.0 * slope * (n_frames - 1) / max(abs(mean), EPS)
            rho = lag1_autocorrelation(values)
            outlier_fraction = float(np.mean(robust_outlier_mask(values)))
            row = {
                "ID": sample_id,
                "wavelength": wavelength,
                "n_frames": n_frames,
                "comparison_window_frames": comparison_window,
                "mean": mean,
                "sd": sd,
                "cv_pct": 100.0 * sd / max(abs(mean), EPS),
                "median": median,
                "mad": mad,
                "robust_cv_pct": 100.0 * 1.4826 * mad / max(abs(median), EPS),
                "slope_per_frame": slope,
                "relative_total_slope_pct": relative_total_slope_pct,
                "start_end_change_pct": start_end_change_pct,
                "lag1_autocorrelation": rho,
                "effective_frame_count_ar1": effective_frame_count(n_frames, rho),
                "outlier_fraction": outlier_fraction,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
            long_rows.append(row)
            channel_rows.append(row)

        channel_table = pd.DataFrame(channel_rows)
        spectral_frame = frame[WAVE_COLS]
        subject_rows.append(
            {
                "ID": sample_id,
                "n_frames": n_frames,
                "comparison_window_frames": comparison_window,
                "median_channel_cv_pct": float(channel_table["cv_pct"].median()),
                "max_channel_cv_pct": float(channel_table["cv_pct"].max()),
                "median_abs_start_end_change_pct": float(channel_table["start_end_change_pct"].abs().median()),
                "max_abs_start_end_change_pct": float(channel_table["start_end_change_pct"].abs().max()),
                "median_lag1_autocorrelation": float(channel_table["lag1_autocorrelation"].median()),
                "median_effective_frame_count": float(channel_table["effective_frame_count_ar1"].median()),
                "overall_outlier_fraction": float(channel_table["outlier_fraction"].mean()),
                "duplicate_spectral_frame_fraction": float(spectral_frame.duplicated().mean()),
                "Body_temp_mean": float(frame[TEMP_COL].mean()),
                "Body_temp_sd": float(frame[TEMP_COL].std(ddof=1)),
                "Body_temp_start_end_change": float(
                    frame[TEMP_COL].iloc[-comparison_window:].mean()
                    - frame[TEMP_COL].iloc[:comparison_window].mean()
                ),
                "review_flag_cv_gt_5pct": int((channel_table["cv_pct"] > 5.0).any()),
                "review_flag_abs_start_end_gt_5pct": int(
                    (channel_table["start_end_change_pct"].abs() > 5.0).any()
                ),
                "review_flag_outliers_gt_5pct": int((channel_table["outlier_fraction"] > 0.05).any()),
            }
        )

        for method in aggregate_rows:
            result: dict[str, float] = {"ID": sample_id}
            for wavelength in WAVE_COLS:
                values = frame[wavelength].to_numpy(dtype=float)
                if method == "mean":
                    value = float(np.mean(values))
                elif method == "median":
                    value = float(np.median(values))
                elif method == "trim10":
                    value = float(stats.trim_mean(values, 0.10))
                else:
                    value = huber_location(values)
                result[wavelength] = value
            result[TEMP_COL] = float(frame[TEMP_COL].mean())
            aggregate_rows[method].append(result)

    aggregate_tables = {name: pd.DataFrame(rows) for name, rows in aggregate_rows.items()}
    return pd.DataFrame(long_rows), pd.DataFrame(subject_rows), aggregate_tables


def summarize_channels(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for wavelength, group in long_df.groupby("wavelength", sort=False):
        rows.append(
            {
                "wavelength": wavelength,
                "n_subjects": len(group),
                "cv_pct_median": float(group["cv_pct"].median()),
                "cv_pct_p95": float(group["cv_pct"].quantile(0.95)),
                "cv_pct_max": float(group["cv_pct"].max()),
                "abs_start_end_change_pct_median": float(group["start_end_change_pct"].abs().median()),
                "abs_start_end_change_pct_p95": float(group["start_end_change_pct"].abs().quantile(0.95)),
                "lag1_autocorrelation_median": float(group["lag1_autocorrelation"].median()),
                "effective_frame_count_median": float(group["effective_frame_count_ar1"].median()),
                "outlier_fraction_mean": float(group["outlier_fraction"].mean()),
                "subjects_cv_gt_5pct": int((group["cv_pct"] > 5.0).sum()),
                "subjects_abs_start_end_gt_5pct": int(
                    (group["start_end_change_pct"].abs() > 5.0).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def verify_means(
    aggregate_tables: dict[str, pd.DataFrame], model_input_path: Path, tolerance: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model_input = pd.read_csv(model_input_path)
    required = ["ID", *WAVE_COLS, TEMP_COL]
    missing = [column for column in required if column not in model_input.columns]
    if missing:
        raise ValueError(f"Model input is missing columns: {missing}")
    model_input["_id_numeric"] = pd.to_numeric(model_input["ID"], errors="raise").astype(float)
    if model_input["_id_numeric"].duplicated().any():
        raise ValueError("Model input contains duplicate numeric IDs.")
    recomputed = aggregate_tables["mean"].rename(columns={"ID": "_id_numeric"})
    if recomputed["_id_numeric"].duplicated().any():
        raise ValueError("Recomputed raw means contain duplicate numeric IDs.")
    model_ids = set(model_input["_id_numeric"])
    raw_ids = set(recomputed["_id_numeric"])
    if model_ids != raw_ids:
        raise ValueError(
            f"Raw sequence IDs and model input IDs differ; model-only={sorted(model_ids - raw_ids)}, "
            f"raw-only={sorted(raw_ids - model_ids)}"
        )
    merged = model_input.merge(
        recomputed,
        on="_id_numeric",
        suffixes=("_saved", "_raw"),
        validate="one_to_one",
    )
    if len(merged) != len(model_input) or len(merged) != len(recomputed):
        raise ValueError("Raw sequence IDs do not match the model input IDs one-to-one.")

    variable_rows = []
    for column in [*WAVE_COLS, TEMP_COL]:
        saved = merged[f"{column}_saved"].to_numpy(dtype=float)
        raw = merged[f"{column}_raw"].to_numpy(dtype=float)
        difference = np.abs(saved - raw)
        variable_rows.append(
            {
                "variable": column,
                "max_absolute_difference": float(np.max(difference)),
                "max_relative_difference_pct": float(
                    np.max(100.0 * difference / np.maximum(np.abs(raw), EPS))
                ),
                "mean_absolute_difference": float(np.mean(difference)),
                "values_within_tolerance": bool(np.all(difference <= tolerance)),
            }
        )

    subject_rows = []
    for _, row in merged.iterrows():
        spectral_differences = [
            abs(float(row[f"{column}_saved"]) - float(row[f"{column}_raw"])) for column in WAVE_COLS
        ]
        temperature_difference = abs(
            float(row[f"{TEMP_COL}_saved"]) - float(row[f"{TEMP_COL}_raw"])
        )
        subject_rows.append(
            {
                "ID": float(row["_id_numeric"]),
                "max_spectral_absolute_difference": max(spectral_differences),
                "spectral_values_within_tolerance": max(spectral_differences) <= tolerance,
                "temperature_absolute_difference": temperature_difference,
                "temperature_within_tolerance": temperature_difference <= tolerance,
            }
        )
    return pd.DataFrame(variable_rows), pd.DataFrame(subject_rows)


def aggregation_value_sensitivity(aggregate_tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    baseline = aggregate_tables["mean"].set_index("ID")
    rows = []
    for method, table in aggregate_tables.items():
        if method == "mean":
            continue
        current = table.set_index("ID").loc[baseline.index, WAVE_COLS]
        reference = baseline[WAVE_COLS]
        rel = 100.0 * (current.to_numpy(dtype=float) - reference.to_numpy(dtype=float)) / np.maximum(
            np.abs(reference.to_numpy(dtype=float)), EPS
        )
        rows.append(
            {
                "aggregation": method,
                "median_absolute_relative_difference_pct": float(np.median(np.abs(rel))),
                "p95_absolute_relative_difference_pct": float(np.quantile(np.abs(rel), 0.95)),
                "max_absolute_relative_difference_pct": float(np.max(np.abs(rel))),
                "median_signed_relative_difference_pct": float(np.median(rel)),
            }
        )
    return pd.DataFrame(rows)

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


def write_plots(
    output_dir: Path,
    long_df: pd.DataFrame,
    subject_df: pd.DataFrame,
    sequences: dict[float, pd.DataFrame],
) -> None:
    configure_plot_fonts()
    wavelengths = [int(column.replace("nm", "")) for column in WAVE_COLS]
    channel_summary = summarize_channels(long_df)
    comparison_window = int(long_df["comparison_window_frames"].iloc[0])

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), dpi=180, sharex=True)
    axes[0].plot(wavelengths, channel_summary["cv_pct_median"], marker="o", label="Median")
    axes[0].plot(wavelengths, channel_summary["cv_pct_p95"], marker="s", label="95th percentile")
    axes[0].axhline(5.0, color="#B91C1C", linestyle="--", linewidth=1, label="5% review level")
    axes[0].set_ylabel("Within-placement CV (%)")
    axes[0].legend(frameon=False, ncol=3)
    axes[0].grid(alpha=0.25)
    axes[1].plot(
        wavelengths, channel_summary["abs_start_end_change_pct_median"], marker="o", label="Median"
    )
    axes[1].plot(
        wavelengths,
        channel_summary["abs_start_end_change_pct_p95"],
        marker="s",
        label="95th percentile",
    )
    axes[1].axhline(5.0, color="#B91C1C", linestyle="--", linewidth=1, label="5% review level")
    axes[1].set_xlabel("Wavelength (nm)")
    axes[1].set_ylabel(f"Absolute first-last {comparison_window}-frame change (%)")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_dir, "frame_quality_by_wavelength")
    plt.close(fig)

    matrix = long_df.pivot(index="ID", columns="wavelength", values="cv_pct").loc[:, WAVE_COLS]
    order = subject_df.sort_values("median_channel_cv_pct")["ID"]
    matrix = matrix.loc[order]
    fig, ax = plt.subplots(figsize=(10, 7), dpi=180)
    image = ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=float(np.quantile(matrix.to_numpy(), 0.99)),
    )
    ax.set_xticks(range(len(WAVE_COLS)))
    ax.set_xticklabels([column.replace("nm", "") for column in WAVE_COLS], rotation=45, ha="right")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Subjects ordered by median channel CV")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("CV (%)")
    fig.tight_layout()
    save_figure(fig, output_dir, "frame_cv_heatmap")
    plt.close(fig)

    typical_id = float(subject_df.sort_values("median_channel_cv_pct").iloc[len(subject_df) // 2]["ID"])
    high_cv_id = float(subject_df.sort_values("median_channel_cv_pct").iloc[-1]["ID"])
    drift_id = float(subject_df.sort_values("max_abs_start_end_change_pct").iloc[-1]["ID"])
    examples = [
        (typical_id, "Typical"),
        (high_cv_id, "Highest median CV"),
        (drift_id, "Largest start-end change"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), dpi=180, sharex=True)
    for ax, (sample_id, label) in zip(axes, examples):
        values = sequences[sample_id][WAVE_COLS].to_numpy(dtype=float)
        normalized = values / np.mean(values, axis=0, keepdims=True)
        frame_axis = np.arange(1, normalized.shape[0] + 1)
        for channel_idx in range(normalized.shape[1]):
            ax.plot(frame_axis, normalized[:, channel_idx], alpha=0.55, linewidth=0.8)
        ax.axhline(1.0, color="black", linewidth=0.7)
        ax.set_ylabel("R / channel mean")
        ax.set_title(f"{label}: ID {sample_id:g}", loc="left", fontsize=10)
        ax.grid(alpha=0.18)
    axes[-1].set_xlabel("Frame")
    fig.tight_layout()
    save_figure(fig, output_dir, "frame_sequence_examples")
    plt.close(fig)


def write_report(
    output_dir: Path,
    sequences: dict[float, pd.DataFrame],
    long_df: pd.DataFrame,
    subject_df: pd.DataFrame,
    mean_check: pd.DataFrame,
    subject_reconciliation: pd.DataFrame,
    value_sensitivity: pd.DataFrame,
) -> None:
    all_channel_subject = len(long_df)
    spectral_check = mean_check[mean_check["variable"].isin(WAVE_COLS)]
    temperature_check = mean_check[mean_check["variable"].eq(TEMP_COL)].iloc[0]
    raw_temperature = pd.Series([frame[TEMP_COL].mean() for frame in sequences.values()], dtype=float)
    temperature_mismatch_ids = subject_reconciliation.loc[
        ~subject_reconciliation["temperature_within_tolerance"], "ID"
    ].tolist()
    comparison_window = int(long_df["comparison_window_frames"].iloc[0])
    mismatch_text = ", ".join(f"{sample_id:g}" for sample_id in temperature_mismatch_ids) or "none"
    report = [
        "Raw frame sequence quality report",
        "=================================",
        f"Subjects: {len(sequences)}",
        f"Frames per subject: {len(next(iter(sequences.values())))}",
        f"Channel-subject combinations: {all_channel_subject}",
        "",
        "This report evaluates temporal stability within one finger placement. It does not represent independent repositioning, inter-operator, or between-day repeatability.",
        "Descriptive review flags were not used to remove samples and did not use reference Hb or model residuals.",
        "",
        "Overall results",
        "---------------",
        f"Median channel-subject CV: {long_df['cv_pct'].median():.4f}%",
        f"95th percentile channel-subject CV: {long_df['cv_pct'].quantile(0.95):.4f}%",
        f"Median absolute first-last {comparison_window}-frame change: {long_df['start_end_change_pct'].abs().median():.4f}%",
        f"95th percentile absolute first-last {comparison_window}-frame change: {long_df['start_end_change_pct'].abs().quantile(0.95):.4f}%",
        f"Overall robust outlier-frame fraction: {long_df['outlier_fraction'].mean():.6f}",
        f"Subjects with at least one channel CV > 5%: {int(subject_df['review_flag_cv_gt_5pct'].sum())}/{len(subject_df)}",
        f"Subjects with at least one absolute start-end change > 5%: {int(subject_df['review_flag_abs_start_end_gt_5pct'].sum())}/{len(subject_df)}",
        f"Subjects with at least one channel outlier fraction > 5%: {int(subject_df['review_flag_outliers_gt_5pct'].sum())}/{len(subject_df)}",
        f"Subjects with at least one duplicated 18-channel frame: {int((subject_df['duplicate_spectral_frame_fraction'] > 0).sum())}/{len(subject_df)}",
        "",
        "Raw-mean reconciliation",
        "-----------------------",
        f"Maximum absolute difference across 18 spectral channels: {spectral_check['max_absolute_difference'].max():.12g}",
        f"Maximum relative difference across 18 spectral channels: {spectral_check['max_relative_difference_pct'].max():.12g}%",
        f"Maximum Body_temp absolute difference: {temperature_check['max_absolute_difference']:.12g} degC",
        f"IDs with a Body_temp mismatch: {mismatch_text}",
        f"Raw-frame subject mean Body_temp: {raw_temperature.mean():.4f} +/- {raw_temperature.std(ddof=1):.4f} degC; range {raw_temperature.min():.4f} to {raw_temperature.max():.4f} degC",
        "Body temperature is a quality-control covariate and is excluded from model features. A temperature mismatch therefore does not alter Hb predictions, but it remains a data-integrity warning.",
        "",
        "Robust aggregation relative to the arithmetic mean",
        "--------------------------------------------------",
        value_sensitivity.to_string(index=False),
        "",
        "Interpretation boundary",
        "-----------------------",
        "Differences among the mean, median, 10% trimmed mean, and Huber location describe numerical sensitivity only and were not used to choose the primary model.",
        "Independent repositioning, different operators, and different acquisition days were not measured; ICC and repeatability coefficients are therefore not reported.",
    ]
    (output_dir / "60frame_quality_report.txt").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.expected_frames < 4:
        raise ValueError("expected_frames must be at least 4.")
    if args.tolerance < 0:
        raise ValueError("tolerance cannot be negative.")
    root = Path(__file__).resolve().parent
    raw_dir = (root / args.raw_dir).resolve()
    model_input_path = (root / args.model_input).resolve()
    output_dir = (root / args.output_dir).resolve()

    if not raw_dir.is_dir() or not any(raw_dir.glob("*.csv")):
        print(
            f"[sequence] No raw frame files were found in {raw_dir}. "
            "The 60-frame sequence-quality analysis requires the restricted per-subject raw data, "
            "which are not part of the public package (available from the authors on request under "
            "the ethics approval). The committed results are in outputs/sequence_quality/.",
            flush=True,
        )
        raise SystemExit(0)

    sequences = read_sequences(raw_dir, args.expected_frames)
    long_df, subject_df, aggregate_tables = summarize_sequences(sequences)
    channel_df = summarize_channels(long_df)
    mean_check, subject_reconciliation = verify_means(
        aggregate_tables, model_input_path, args.tolerance
    )
    value_sensitivity = aggregation_value_sensitivity(aggregate_tables)
    output_dir.mkdir(parents=True, exist_ok=True)

    long_df.to_csv(output_dir / "frame_quality_channel_subject.csv", index=False, encoding="utf-8-sig")
    subject_df.to_csv(output_dir / "frame_quality_subject_summary.csv", index=False, encoding="utf-8-sig")
    channel_df.to_csv(output_dir / "frame_quality_wavelength_summary.csv", index=False, encoding="utf-8-sig")
    mean_check.to_csv(output_dir / "raw_mean_reconciliation.csv", index=False, encoding="utf-8-sig")
    subject_reconciliation.to_csv(
        output_dir / "raw_mean_reconciliation_by_subject.csv", index=False, encoding="utf-8-sig"
    )
    value_sensitivity.to_csv(
        output_dir / "aggregation_value_sensitivity.csv", index=False, encoding="utf-8-sig"
    )
    for name, table in aggregate_tables.items():
        table.to_csv(output_dir / f"sample_spectra_{name}.csv", index=False, encoding="utf-8-sig")

    write_plots(output_dir, long_df, subject_df, sequences)
    write_report(
        output_dir,
        sequences,
        long_df,
        subject_df,
        mean_check,
        subject_reconciliation,
        value_sensitivity,
    )
    config = vars(args) | {
        "raw_file_count": len(sequences),
        "model_input_sha256": file_sha256(model_input_path),
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "raw_file_sha256": {
            path.name: file_sha256(path) for path in sorted(raw_dir.glob("*.csv"), key=numeric_id)
        },
    }
    (output_dir / "analysis_config.json").write_text(
        json.dumps(config, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    print(f"Sequence analysis complete: {output_dir}")


if __name__ == "__main__":
    main()
