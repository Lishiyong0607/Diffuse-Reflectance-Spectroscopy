#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Predict hemoglobin from a CSV containing the 18 wavelength columns."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from hb_model import WAVE_COLS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV containing the 18 wavelength columns and optional ID.")
    parser.add_argument("--model", default="outputs/model_results/deployment_model.joblib")
    parser.add_argument("--metadata", default="outputs/model_results/deployment_model_metadata.json")
    parser.add_argument("--output", default="outputs/predictions.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    input_path = (root / args.input).resolve()
    model_path = (root / args.model).resolve()
    metadata_path = (root / args.metadata).resolve()
    output_path = (root / args.output).resolve()

    data = pd.read_csv(input_path)
    missing = [column for column in WAVE_COLS if column not in data.columns]
    if missing:
        raise ValueError(f"Input is missing wavelength columns: {missing}")
    if "ID" in data.columns and (data["ID"].isna().any() or data["ID"].duplicated().any()):
        raise ValueError("ID values must be non-missing and unique when an ID column is supplied.")
    spectral = data[WAVE_COLS].apply(pd.to_numeric, errors="raise")
    values = spectral.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("All 18 wavelength values must be finite and positive.")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = metadata.get("expected_raw_input_features")
    if expected != WAVE_COLS:
        raise ValueError("Model metadata does not match the current 18-wavelength input contract.")
    model = joblib.load(model_path)
    prediction = np.ravel(model.predict(spectral))
    if len(prediction) != len(data) or not np.isfinite(prediction).all():
        raise RuntimeError("The deployment model returned invalid predictions.")

    result = pd.DataFrame()
    if "ID" in data.columns:
        result["ID"] = data["ID"]
    else:
        result["row_index"] = np.arange(1, len(data) + 1)
    result["predicted_Hb_g_L"] = prediction
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Predictions written to: {output_path}")


if __name__ == "__main__":
    main()
