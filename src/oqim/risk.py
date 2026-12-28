"""Supplier performance risk: a monotone gradient-boosted model with a calibrated probability."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from oqim.features import FEATURE_NAMES, FEATURES

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 10.0,
    "monotone_constraints": [f.monotone for f in FEATURES],
    "verbose": -1,
    "seed": 7,
    "deterministic": True,
    "force_row_wise": True,
}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def supplier_weights(supplier: pd.Series) -> np.ndarray:
    """Down-weight prolific suppliers, so one company with 500 deals is not 500 independent facts."""
    return (1 / np.sqrt(supplier.groupby(supplier).transform("size"))).to_numpy(float)


@dataclass(frozen=True)
class Reason:
    feature: str
    text: str
    effect: float  # change in log-odds; positive raises the risk


@dataclass
class RiskModel:
    booster: lgb.Booster
    slope: float
    intercept: float

    @classmethod
    def train(
        cls,
        x: pd.DataFrame,
        y: np.ndarray,
        weight: np.ndarray,
        x_cal: pd.DataFrame,
        y_cal: np.ndarray,
        rounds: int = 300,
    ) -> RiskModel:
        booster = lgb.train(PARAMS, lgb.Dataset(x[FEATURE_NAMES], y, weight=weight), rounds)
        model = cls(booster, 1.0, 0.0)
        # Platt scaling on a later slice: two parameters survive a handful of positives, isotonic does not.
        platt = LogisticRegression(alpha=1e-6).fit(model._raw(x_cal).reshape(-1, 1), y_cal)
        model.slope, model.intercept = float(platt.coef_[0, 0]), float(platt.intercept_[0])
        if model.slope <= 0:
            raise ValueError("the model ranks the calibration slice backwards; do not use it")
        return model

    def recalibrate(self, x: pd.DataFrame, y: np.ndarray) -> RiskModel:
        """The same ranking with the overall level moved to match ``y`` (a change in the base rate)."""
        z = self.slope * self._raw(x)
        lo, hi = -30.0, 30.0
        for _ in range(60):  # the mean prediction grows with the intercept, so bisection is enough
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if np.mean(1 / (1 + np.exp(-(z + mid)))) < np.mean(y) else (lo, mid)
        return RiskModel(self.booster, self.slope, (lo + hi) / 2)

    def _raw(self, x: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.booster.predict(x[FEATURE_NAMES], raw_score=True), dtype=float)

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        return 1 / (1 + np.exp(-(self.slope * self._raw(x) + self.intercept)))

    def explain(self, x: pd.DataFrame, top: int = 3) -> list[list[Reason]]:
        """The strongest reasons per row, from exact TreeSHAP values built into LightGBM."""
        shap = np.asarray(self.booster.predict(x[FEATURE_NAMES], pred_contrib=True))[:, :-1] * self.slope
        rows = []
        for row, values in zip(shap, x[FEATURE_NAMES].to_numpy(float), strict=True):
            strongest = sorted(range(len(row)), key=lambda i: -abs(row[i]))[:top]
            rows.append(
                [
                    Reason(FEATURES[i].name, FEATURES[i].text(values[i], row[i]), float(row[i]))
                    for i in strongest
                    if row[i] != 0
                ]
            )
        return rows

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(folder / "model.txt")
        meta = {"slope": self.slope, "intercept": self.intercept, "features": FEATURE_NAMES}
        (folder / "calibration.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, folder: Path) -> RiskModel:
        meta = json.loads((folder / "calibration.json").read_text())
        if meta["features"] != FEATURE_NAMES:
            raise ValueError("the saved model was trained on a different feature list")
        return cls(lgb.Booster(model_file=folder / "model.txt"), meta["slope"], meta["intercept"])


# --- baselines the model has to beat ------------------------------------------------------------
def rule_score(x: pd.DataFrame) -> np.ndarray:
    """What a cautious credit officer would do by hand: newcomers with a deep price cut come first."""
    newcomer = 1 / (1 + x["wins"])
    return (newcomer + x["discount"].clip(0, 1) + 0.5 * x["size_jump"].fillna(1).clip(0, 2)).to_numpy(float)


def logistic_scores(x: pd.DataFrame, y: np.ndarray, weight: np.ndarray, x_new: pd.DataFrame) -> np.ndarray:
    median = x.median()
    pipe = make_pipeline(
        QuantileTransformer(n_quantiles=200, random_state=0), LogisticRegression(alpha=10, max_iter=2_000)
    )
    pipe.fit(x.fillna(median), y, logisticregression__sample_weight=weight)
    return pipe.predict_proba(x_new.fillna(median))[:, 1]
