#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Audit raw frame files against the subject table and model input."""

from __future__ import annotations

import argparse
import hashlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd


WAVELENGTHS = [
    "410nm", "435nm", "460nm", "485nm", "510nm", "535nm",
    "560nm", "585nm", "610nm", "645nm", "680nm", "705nm",
    "730nm", "760nm", "810nm", "860nm", "900nm", "940nm",
]
TEMP_COL = "Body_temp"
TARGET_COL = "val"
REFERENCE_HB_COL = "HB(g/L)"
RAW_COLUMNS = [*WAVELENGTHS, TEMP_COL]


def parse_args() -> argparse.Namespace:
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=base / "Raw_Data")
    parser.add_argument("--model-input", type=Path, default=base / "model_input_samples.csv")
    parser.add_argument("--information", type=Path, default=base / "information.xlsx")
    parser.add_argument("--expected-rows", type=int, default=60)
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--fail-on-temperature-mismatch", action="store_true")
    parser.add_argument("--output", type=Path, default=base / "RAW_DATA_AUDIT.json")
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_id(value: object) -> str:
    if pd.isna(value):
        raise ValueError("Sample IDs cannot be missing.")
    text = str(value).strip()
    if not text:
        raise ValueError("Sample IDs cannot be empty.")
    try:
        number = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Sample ID must be numeric: {value!r}") from exc
    if not number.is_finite():
        raise ValueError(f"Sample ID must be finite: {value!r}")
    if number == number.to_integral_value():
        return str(int(number))
    return format(number.normalize(), "f")


def require_columns(frame: pd.DataFrame, required: list[str], label: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def require_unique_ids(frame: pd.DataFrame, id_column: str, label: str) -> pd.Series:
    normalized = frame[id_column].map(normalize_id)
    duplicates = sorted(normalized[normalized.duplicated(keep=False)].unique())
    if duplicates:
        raise ValueError(f"{label} contains duplicate normalized IDs: {duplicates}")
    return normalized


def numeric_raw_file_key(path: Path) -> Decimal:
    try:
        return Decimal(path.stem)
    except InvalidOperation as exc:
        raise ValueError(f"Raw-data filename must be a numeric sample ID: {path.name}") from exc


def main() -> None:
    args = parse_args()
    if args.expected_rows < 2:
        raise ValueError("expected_rows must be at least 2.")
    if args.tolerance < 0:
        raise ValueError("tolerance cannot be negative.")

    raw_dir = args.raw_dir.resolve()
    model_input_path = args.model_input.resolve()
    information_path = args.information.resolve()
    raw_files = sorted(raw_dir.glob("*.csv"), key=numeric_raw_file_key)
    if not raw_files:
        print(
            "[audit] No raw CSV files were found in "
            f"{raw_dir} (and/or information.xlsx is unavailable). "
            "The raw-data audit requires the restricted per-subject raw data, which are not part of "
            "the public package (available from the authors on request under the ethics approval). "
            "The committed result is data/RAW_DATA_AUDIT.json.",
            flush=True,
        )
        raise SystemExit(0)

    model = pd.read_csv(model_input_path)
    information = pd.read_excel(information_path)
    require_columns(model, ["ID", *WAVELENGTHS, TEMP_COL, TARGET_COL], "Model input")
    require_columns(information, ["ID", REFERENCE_HB_COL], "Subject information")
    model["_id"] = require_unique_ids(model, "ID", "Model input")
    information["_id"] = require_unique_ids(information, "ID", "Subject information")

    for column in [*WAVELENGTHS, TEMP_COL, TARGET_COL]:
        model[column] = pd.to_numeric(model[column], errors="raise")
    information[REFERENCE_HB_COL] = pd.to_numeric(information[REFERENCE_HB_COL], errors="raise")
    model_nonfinite_columns = [
        column
        for column in [*WAVELENGTHS, TEMP_COL, TARGET_COL]
        if not np.isfinite(model[column].to_numpy(dtype=float)).all()
    ]
    information_hb_is_finite = bool(
        np.isfinite(information[REFERENCE_HB_COL].to_numpy(dtype=float)).all()
    )
    model_has_nonpositive_spectra = bool(
        (model[WAVELENGTHS].to_numpy(dtype=float) <= 0).any()
    )
    model_by_id = model.set_index("_id", verify_integrity=True)

    row_counts: dict[str, int] = {}
    column_mismatches: list[str] = []
    nonfinite_files: list[str] = []
    nonpositive_spectral_files: list[str] = []
    spectral_mean_mismatches: list[str] = []
    temperature_mean_mismatches: list[str] = []
    duplicate_raw_ids: list[str] = []
    max_abs_spectral_mean_difference = 0.0
    max_abs_temperature_mean_difference = 0.0

    for path in raw_files:
        sample_id = normalize_id(path.stem)
        if sample_id in row_counts:
            duplicate_raw_ids.append(sample_id)
            continue
        frame = pd.read_csv(path)
        row_counts[sample_id] = len(frame)
        missing = [column for column in RAW_COLUMNS if column not in frame.columns]
        extra = [column for column in frame.columns if column not in RAW_COLUMNS]
        if missing or extra:
            column_mismatches.append(path.name)
            continue
        frame = frame[RAW_COLUMNS].apply(pd.to_numeric, errors="raise")
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            nonfinite_files.append(path.name)
            continue
        if (frame[WAVELENGTHS].to_numpy(dtype=float) <= 0).any():
            nonpositive_spectral_files.append(path.name)
        if sample_id not in model_by_id.index:
            spectral_mean_mismatches.append(path.name)
            continue

        raw_spectral_means = frame[WAVELENGTHS].mean().to_numpy(dtype=float)
        input_spectral_means = model_by_id.loc[sample_id, WAVELENGTHS].to_numpy(dtype=float)
        spectral_difference = float(np.max(np.abs(raw_spectral_means - input_spectral_means)))
        max_abs_spectral_mean_difference = max(max_abs_spectral_mean_difference, spectral_difference)
        if spectral_difference > args.tolerance:
            spectral_mean_mismatches.append(path.name)

        temperature_difference = float(
            abs(frame[TEMP_COL].mean() - float(model_by_id.loc[sample_id, TEMP_COL]))
        )
        max_abs_temperature_mean_difference = max(
            max_abs_temperature_mean_difference, temperature_difference
        )
        if temperature_difference > args.tolerance:
            temperature_mean_mismatches.append(path.name)

    bad_row_counts = {
        sample_id: count for sample_id, count in row_counts.items() if count != args.expected_rows
    }
    raw_ids = set(row_counts)
    model_ids = set(model["_id"])
    information_ids = set(information["_id"])

    hb_join = model[["_id", TARGET_COL]].merge(
        information[["_id", REFERENCE_HB_COL]],
        on="_id",
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    incomplete_hb_ids = hb_join.loc[hb_join["_merge"] != "both", "_id"].tolist()
    matched_hb = hb_join.loc[hb_join["_merge"] == "both"]
    if matched_hb.empty:
        hb_max_abs_difference = None
    else:
        hb_max_abs_difference = float(
            np.max(
                np.abs(
                    matched_hb[TARGET_COL].to_numpy(dtype=float)
                    - matched_hb[REFERENCE_HB_COL].to_numpy(dtype=float)
                )
            )
        )

    model_data_passed = not any(
        [
            duplicate_raw_ids,
            model_nonfinite_columns,
            not information_hb_is_finite,
            model_has_nonpositive_spectra,
            bad_row_counts,
            column_mismatches,
            nonfinite_files,
            nonpositive_spectral_files,
            spectral_mean_mismatches,
            raw_ids != model_ids,
            raw_ids != information_ids,
            incomplete_hb_ids,
            hb_max_abs_difference is None,
            hb_max_abs_difference is not None and hb_max_abs_difference > args.tolerance,
        ]
    )
    temperature_qc_passed = not temperature_mean_mismatches
    if not model_data_passed:
        overall_status = "FAIL"
    elif temperature_qc_passed:
        overall_status = "PASS"
    else:
        overall_status = "PASS_WITH_TEMPERATURE_WARNING"

    report = {
        "overall_status": overall_status,
        "model_data_passed": model_data_passed,
        "temperature_qc_passed": temperature_qc_passed,
        "raw_file_count": len(raw_files),
        "expected_rows_per_file": args.expected_rows,
        "duplicate_raw_ids": duplicate_raw_ids,
        "files_with_unexpected_row_count": bad_row_counts,
        "files_with_column_mismatch": column_mismatches,
        "files_with_nonfinite_values": nonfinite_files,
        "files_with_nonpositive_spectral_values": nonpositive_spectral_files,
        "raw_ids_equal_model_ids": raw_ids == model_ids,
        "raw_ids_equal_information_ids": raw_ids == information_ids,
        "model_row_count": len(model),
        "model_unique_id_count": int(model["_id"].nunique()),
        "model_nonfinite_columns": model_nonfinite_columns,
        "model_has_nonpositive_spectra": model_has_nonpositive_spectra,
        "information_row_count": len(information),
        "information_unique_id_count": int(information["_id"].nunique()),
        "information_hb_is_finite": information_hb_is_finite,
        "maximum_spectral_mean_vs_model_input_difference": max_abs_spectral_mean_difference,
        "files_exceeding_spectral_mean_tolerance": spectral_mean_mismatches,
        "maximum_temperature_mean_vs_model_input_difference": max_abs_temperature_mean_difference,
        "files_exceeding_temperature_mean_tolerance": temperature_mean_mismatches,
        "temperature_role": "quality-control variable; excluded from prediction features",
        "incomplete_hb_merge_ids": incomplete_hb_ids,
        "maximum_information_hb_vs_val_difference": hb_max_abs_difference,
        "input_sha256": {
            "model_input": file_sha256(model_input_path),
            "information": file_sha256(information_path),
        },
        "warnings": (
            [
                "Body_temp differs between raw-frame means and model input for the listed files. "
                "This does not affect the Hb model because temperature is excluded from prediction features."
            ]
            if temperature_mean_mismatches
            else []
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False)
    args.output.write_text(payload, encoding="utf-8")
    print(payload)
    if not model_data_passed or (args.fail_on_temperature_mismatch and not temperature_qc_passed):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
