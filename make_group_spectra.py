#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate the Hb-group mean-spectra figure (Supplementary Fig. S1) and the
first-third vs last-third drift statistics.

Part A (always runs, public data only):
  - Reads data/model_input_samples.csv and groups subjects by reference Hb
    (low <128 g/L, mid 128-142 g/L, high >142 g/L).
  - Plots the mean 18-channel spectra (mean +/- SE) to
    outputs/sequence_quality/hb_groups_spectra.png (180 dpi) and
    hb_groups_spectra.jpg (600 dpi).
  - Writes per-group mean/SE per wavelength to hb_group_spectra_stats.csv.

Part B (runs only when the restricted raw frames are present):
  - Computes the first-20 vs last-20-frame drift per subject-channel and
    writes frame_third_drift_stats.csv. When the raw data are absent (public
    mode), this step is skipped with a notice.
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hb_model import WAVE_COLS


WAVELENGTHS = [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705,
               730, 760, 810, 860, 900, 940]
COLS = [f"{w}nm" for w in WAVELENGTHS]
GROUP_LABELS = {
    "low": "Low (<128 g/L)",
    "mid": "Mid (128-142 g/L)",
    "high": "High (>142 g/L)",
}
GROUP_COLORS = {"low": "#4d7b42", "mid": "#2b6f77", "high": "#b44b4b"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-input", default="data/model_input_samples.csv")
    parser.add_argument("--raw-dir", default="data/Raw_Data")
    parser.add_argument("--output-dir", default="outputs/sequence_quality")
    return parser.parse_args()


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


def group_spectra(model_input: Path, output_dir: Path) -> None:
    """Mean +/- SE spectra by Hb group (Supplementary Fig. S1)."""
    mi = pd.read_csv(model_input)
    lo = mi[mi["val"] < 128]
    mid = mi[(mi["val"] >= 128) & (mi["val"] <= 142)]
    hi = mi[mi["val"] > 142]
    print("group sizes: low=%d mid=%d high=%d (total=%d)" % (len(lo), len(mid), len(hi), len(mi)))

    stats_rows = []
    configure_plot_fonts()
    fig, ax = plt.subplots(figsize=(8.2, 5.2), dpi=180)
    for name, group in [("low", lo), ("mid", mid), ("high", hi)]:
        mean = group[COLS].mean().to_numpy(float)
        se = group[COLS].std(ddof=1).to_numpy(float) / np.sqrt(len(group))
        ax.plot(WAVELENGTHS, mean, marker="o", ms=4, lw=1.6, color=GROUP_COLORS[name],
                label=f"{GROUP_LABELS[name]} (n={len(group)})")
        ax.fill_between(WAVELENGTHS, mean - se, mean + se, alpha=0.15, color=GROUP_COLORS[name])
        for w, m, s in zip(WAVELENGTHS, mean, se):
            stats_rows.append({"group": name, "wavelength": w, "mean": m, "se": s})
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Sample-level channel response (a.u.)")
    ax.set_title("Mean reflectance by hemoglobin group (mean \u00b1 SE)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "hb_groups_spectra.png", bbox_inches="tight", dpi=180)
    fig.savefig(output_dir / "hb_groups_spectra.jpg", bbox_inches="tight", dpi=600)
    plt.close(fig)
    pd.DataFrame(stats_rows).to_csv(output_dir / "hb_group_spectra_stats.csv", index=False)
    print("saved figure:", output_dir / "hb_groups_spectra.png")
    print("saved stats:", output_dir / "hb_group_spectra_stats.csv")


def drift_stats(raw_dir: Path, output_dir: Path) -> None:
    """First-20 vs last-20-frame drift per subject-channel (restricted data)."""
    files = sorted(glob.glob(str(raw_dir / "*.csv")))
    if not files:
        print("[group] No raw frame files found in %s; skipping drift statistics "
              "(requires the restricted per-subject raw data). The committed result is "
              "outputs/sequence_quality/frame_third_drift_stats.csv." % raw_dir)
        return
    drift_max, frac_gt5 = [], []
    for path in files:
        df = pd.read_csv(path)
        first = df[COLS].iloc[:20].mean()
        last = df[COLS].iloc[-20:].mean()
        base = df[COLS].mean()
        rel = (last - first).abs() / base.abs() * 100.0
        drift_max.append(float(rel.max()))
        frac_gt5.append(float((rel > 5.0).mean()))
    d = np.array(drift_max)
    fr = np.array(frac_gt5)
    res = {
        "window": "first-20 vs last-20 frames",
        "n_subjects": len(d),
        "median_max_drift_pct": float(np.median(d)),
        "mean_max_drift_pct": float(np.mean(d)),
        "max_drift_pct": float(np.max(d)),
        "fraction_subjects_any_channel_gt5pct": float(np.mean(d > 5.0)),
        "mean_fraction_channels_gt5pct_per_subject": float(np.mean(fr)),
    }
    pd.DataFrame([res]).to_csv(output_dir / "frame_third_drift_stats.csv", index=False)
    print("saved drift:", output_dir / "frame_third_drift_stats.csv")


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    model_input = (root / args.model_input).resolve()
    raw_dir = (root / args.raw_dir).resolve()
    output_dir = (root / args.output_dir).resolve()
    group_spectra(model_input, output_dir)
    drift_stats(raw_dir, output_dir)


if __name__ == "__main__":
    main()
