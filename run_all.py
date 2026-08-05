#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run raw-data audit, frame-sequence analysis, and nested model analysis.

The data-audit and 60-frame sequence-quality steps require the restricted
per-subject raw data (data/Raw_Data/ and data/information.xlsx), which are NOT
part of the public package (they are available from the authors on request,
subject to the ethics approval). When those files are absent, these two steps
are skipped with a notice and the committed outputs are used instead; the core
nested model analysis runs whenever data/model_input_samples.csv is present.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-frames", type=int, default=60)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    return parser.parse_args()


def run(command: list[str], cwd: Path) -> None:
    print("[run] " + " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    python = sys.executable
    raw_dir = root / "data" / "Raw_Data"
    info_path = root / "data" / "information.xlsx"
    has_raw = raw_dir.is_dir() and any(raw_dir.glob("*.csv"))
    has_info = info_path.is_file()

    if has_raw and has_info:
        run(
            [
                python,
                "data/audit_raw_data.py",
                "--raw-dir",
                "data/Raw_Data",
                "--model-input",
                "data/model_input_samples.csv",
                "--information",
                "data/information.xlsx",
                "--expected-rows",
                str(args.expected_frames),
                "--tolerance",
                str(args.tolerance),
                "--output",
                "data/RAW_DATA_AUDIT.json",
            ],
            root,
        )
        run(
            [
                python,
                "analyze_60frame_sequence.py",
                "--raw-dir",
                "data/Raw_Data",
                "--model-input",
                "data/model_input_samples.csv",
                "--output-dir",
                "outputs/sequence_quality",
                "--expected-frames",
                str(args.expected_frames),
                "--tolerance",
                str(args.tolerance),
            ],
            root,
        )
    else:
        print(
            "[run] Restricted per-subject data (data/Raw_Data/, data/information.xlsx) not found. "
            "Skipping the raw-data audit and 60-frame sequence-quality analyses; these steps require "
            "the raw data, which are available from the authors on request under the ethics approval. "
            "The committed outputs (data/RAW_DATA_AUDIT.json, outputs/sequence_quality/) contain the "
            "results of these analyses.",
            flush=True,
        )
    run(
        [
            python,
            "make_group_spectra.py",
            "--model-input",
            "data/model_input_samples.csv",
            "--raw-dir",
            "data/Raw_Data",
            "--output-dir",
            "outputs/sequence_quality",
        ],
        root,
    )
    run(
        [
            python,
            "model_prediction.py",
            "--input",
            "data/model_input_samples.csv",
            "--output-dir",
            "outputs/model_results",
            "--seed",
            str(args.seed),
            "--outer-folds",
            str(args.outer_folds),
            "--inner-folds",
            str(args.inner_folds),
            "--repeats",
            str(args.repeats),
            "--bootstrap",
            str(args.bootstrap),
            "--permutation-repeats",
            str(args.permutation_repeats),
            "--n-jobs",
            str(args.n_jobs),
            "--error-score",
            "raise",
        ],
        root,
    )
    print("Complete workflow finished successfully.")


if __name__ == "__main__":
    main()
