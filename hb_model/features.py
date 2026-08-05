"""Deterministic spectral feature definitions used by training and prediction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


WAVELENGTHS = np.array(
    [410, 435, 460, 485, 510, 535, 560, 585, 610, 645, 680, 705, 730, 760, 810, 860, 900, 940],
    dtype=int,
)
WAVE_COLS = [f"{w}nm" for w in WAVELENGTHS]
TARGET_COL = "val"
TEMP_COL = "Body_temp"
EPS = 1e-12

# R denotes the AS7265x channel response signal in arbitrary units. The study
# did not apply dark/white-reference calibration to obtain absolute reflectance.

RAW_FEATURES = [f"R_{w}" for w in WAVELENGTHS]
NORMALIZED_FEATURES = [f"normMeanR_{w}" for w in WAVELENGTHS]
INDEX_FEATURES = [
    "BD_Hb_560_535_585",
    "BD_Hb_585_560_610",
    "green_to_nir_R",
    "red_to_nir_R",
    "visible_to_nir_R",
    "OD_560_minus_810",
    "OD_585_minus_810",
    "Hb_visible_OD_minus_NIR",
]
ALL_FEATURES = [*RAW_FEATURES, *NORMALIZED_FEATURES, *INDEX_FEATURES]

# These panels are fixed before resampling. Panel choice is made only by inner CV.
FEATURE_PANELS = {
    "raw18": tuple(RAW_FEATURES),
    "raw_normalized36": tuple([*RAW_FEATURES, *NORMALIZED_FEATURES]),
    "full44": tuple(ALL_FEATURES),
}
FEATURE_GROUPS = {
    "raw_channel_signal": tuple(RAW_FEATURES),
    "mean_normalized_signal": tuple(NORMALIZED_FEATURES),
    "physiology_indices": tuple(INDEX_FEATURES),
}
SPECTRAL_BANDS = {
    "violet_blue_410_485": tuple(f"{w}nm" for w in (410, 435, 460, 485)),
    "green_yellow_510_585": tuple(f"{w}nm" for w in (510, 535, 560, 585)),
    "red_610_705": tuple(f"{w}nm" for w in (610, 645, 680, 705)),
    "near_infrared_730_940": tuple(f"{w}nm" for w in (730, 760, 810, 860, 900, 940)),
}


def _validated_spectral_array(data: pd.DataFrame) -> np.ndarray:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Spectral input must be a pandas DataFrame with named wavelength columns.")
    missing = [column for column in WAVE_COLS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing wavelength columns: {missing}")
    numeric = data[WAVE_COLS].apply(pd.to_numeric, errors="raise")
    values = numeric.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Spectral input contains missing or non-finite values.")
    if (values <= 0).any():
        raise ValueError("All spectral values must be positive.")
    return values


def build_all_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build all 44 target-independent features from 18 wavelength columns."""
    raw = _validated_spectral_array(data)
    mean_r = raw.mean(axis=1, keepdims=True)
    normalized = raw / (mean_r + EPS)
    index = {int(wavelength): i for i, wavelength in enumerate(WAVELENGTHS)}

    def r(wavelength: int) -> np.ndarray:
        return raw[:, index[wavelength]]

    def od(wavelength: int) -> np.ndarray:
        return -np.log10((r(wavelength) + EPS) / (mean_r[:, 0] + EPS))

    features: dict[str, np.ndarray] = {}
    for j, wavelength in enumerate(WAVELENGTHS):
        features[f"R_{wavelength}"] = raw[:, j]
    for j, wavelength in enumerate(WAVELENGTHS):
        features[f"normMeanR_{wavelength}"] = normalized[:, j]

    features["BD_Hb_560_535_585"] = -np.log10(
        (r(560) + EPS) / np.sqrt((r(535) + EPS) * (r(585) + EPS))
    )
    features["BD_Hb_585_560_610"] = -np.log10(
        (r(585) + EPS) / np.sqrt((r(560) + EPS) * (r(610) + EPS))
    )
    green = np.column_stack([r(535), r(560), r(585)]).mean(axis=1)
    red = np.column_stack([r(610), r(645), r(680), r(705)]).mean(axis=1)
    nir = np.column_stack([r(760), r(810), r(860), r(900), r(940)]).mean(axis=1)
    visible = np.column_stack([r(w) for w in (410, 435, 460, 485, 510, 535, 560, 585, 610)]).mean(axis=1)
    features["green_to_nir_R"] = green / (nir + EPS)
    features["red_to_nir_R"] = red / (nir + EPS)
    features["visible_to_nir_R"] = visible / (nir + EPS)
    features["OD_560_minus_810"] = od(560) - od(810)
    features["OD_585_minus_810"] = od(585) - od(810)
    features["Hb_visible_OD_minus_NIR"] = (
        np.column_stack([od(535), od(560), od(585)]).mean(axis=1)
        - np.column_stack([od(760), od(810), od(860)]).mean(axis=1)
    )

    result = pd.DataFrame(features, index=data.index)[ALL_FEATURES]
    if result.shape[1] != 44 or not np.isfinite(result.to_numpy(dtype=float)).all():
        raise RuntimeError("Feature generation did not produce a finite 44-feature matrix.")
    return result


class HemoglobinFeatureBuilder(BaseEstimator, TransformerMixin):
    """A serializable scikit-learn transformer for predefined feature panels."""

    def __init__(self, panel: str = "full44"):
        self.panel = panel

    def fit(self, X: pd.DataFrame, y=None):
        if self.panel not in FEATURE_PANELS:
            raise ValueError(f"Unknown feature panel: {self.panel}")
        _validated_spectral_array(X)
        self.feature_names_in_ = np.asarray(WAVE_COLS, dtype=object)
        self.n_features_in_ = len(WAVE_COLS)
        self.feature_names_out_ = np.asarray(FEATURE_PANELS[self.panel], dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("HemoglobinFeatureBuilder is not fitted.")
        features = build_all_features(X)
        return features.loc[:, list(self.feature_names_out_)]

    def get_feature_names_out(self, input_features: Sequence[str] | None = None) -> np.ndarray:
        if not hasattr(self, "feature_names_out_"):
            raise RuntimeError("HemoglobinFeatureBuilder is not fitted.")
        return self.feature_names_out_.copy()


def feature_dictionary() -> pd.DataFrame:
    """Return formulas and interpretation boundaries for all engineered features."""
    rows: list[dict[str, str]] = []
    for wavelength in WAVELENGTHS:
        rows.append(
            {
                "feature": f"R_{wavelength}",
                "group": "raw_channel_signal",
                "formula": f"R({wavelength} nm)",
                "meaning": "Audited sample-level arithmetic mean of the AS7265x channel response signal (arbitrary units); not absolute reflectance.",
            }
        )
    for wavelength in WAVELENGTHS:
        rows.append(
            {
                "feature": f"normMeanR_{wavelength}",
                "group": "mean_normalized_signal",
                "formula": f"R({wavelength} nm) / mean(R410...R940)",
                "meaning": "Within-sample mean-normalized channel response describing relative spectral shape; dimensionless. The 18 normalized values are linearly dependent within each sample (they sum to a constant), so they contribute at most 17 independent dimensions.",
            }
        )
    rows.extend(
        [
            {"feature": "BD_Hb_560_535_585", "group": "physiology_indices", "formula": "-log10[R560 / sqrt(R535*R585)]", "meaning": "Log-ratio band-depth index around the 560 nm hemoglobin-sensitive region, computed from uncalibrated channel responses (arbitrary units)."},
            {"feature": "BD_Hb_585_560_610", "group": "physiology_indices", "formula": "-log10[R585 / sqrt(R560*R610)]", "meaning": "Log-ratio band-depth index around the 585 nm hemoglobin-sensitive region, computed from uncalibrated channel responses (arbitrary units)."},
            {"feature": "green_to_nir_R", "group": "physiology_indices", "formula": "mean(R535,R560,R585) / mean(R760,R810,R860,R900,R940)", "meaning": "Green-region channel response relative to the near-infrared reference response."},
            {"feature": "red_to_nir_R", "group": "physiology_indices", "formula": "mean(R610,R645,R680,R705) / mean(R760,R810,R860,R900,R940)", "meaning": "Red-region channel response relative to the near-infrared reference response."},
            {"feature": "visible_to_nir_R", "group": "physiology_indices", "formula": "mean(R410...R610) / mean(R760...R940)", "meaning": "Overall visible-to-near-infrared channel-response balance."},
            {"feature": "OD_560_minus_810", "group": "physiology_indices", "formula": "-log10(R560/meanR) + log10(R810/meanR)", "meaning": "Log-ratio contrast between 560 and 810 nm relative to the within-sample mean channel response; computed from uncalibrated channel responses (arbitrary units), not true optical density or absorbance."},
            {"feature": "OD_585_minus_810", "group": "physiology_indices", "formula": "-log10(R585/meanR) + log10(R810/meanR)", "meaning": "Log-ratio contrast between 585 and 810 nm relative to the within-sample mean channel response; computed from uncalibrated channel responses (arbitrary units), not true optical density or absorbance."},
            {"feature": "Hb_visible_OD_minus_NIR", "group": "physiology_indices", "formula": "mean(OD535,OD560,OD585)-mean(OD760,OD810,OD860)", "meaning": "Visible-minus-near-infrared log-ratio contrast computed from uncalibrated channel responses (arbitrary units); not true optical density or absorbance."},
        ]
    )
    result = pd.DataFrame(rows)
    if result["feature"].tolist() != ALL_FEATURES:
        raise RuntimeError("Feature dictionary order does not match the feature contract.")
    return result
