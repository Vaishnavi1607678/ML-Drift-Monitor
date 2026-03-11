import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass, field
from typing import List

import config


def _psi(reference, current, bins=10):
    lo = min(reference.min(), current.min())
    hi = max(reference.max(), current.max())
    if lo == hi:
        return 0.0
    breakpoints = np.linspace(lo, hi, bins + 1)
    ref_pct = np.histogram(reference, bins=breakpoints)[0] / len(reference)
    cur_pct = np.histogram(current,   bins=breakpoints)[0] / len(current)
    ref_pct = np.where(ref_pct == 0, 1e-6, ref_pct)
    cur_pct = np.where(cur_pct == 0, 1e-6, cur_pct)
    return round(float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))), 4)


@dataclass
class FeatureResult:
    feature:  str
    test:     str
    score:    float
    p_value:  float
    drifted:  bool
    severity: str


@dataclass
class DriftReport:
    feature_results:  List[FeatureResult] = field(default_factory=list)
    overall_drifted:  bool  = False
    drifted_features: list  = field(default_factory=list)
    drift_score:      float = 0.0

    def to_dict(self):
        return {
            "overall_drifted":  self.overall_drifted,
            "drift_score":      round(self.drift_score, 3),
            "drifted_features": self.drifted_features,
            "feature_details": [
                {
                    "feature":  r.feature,
                    "test":     r.test,
                    "score":    r.score,
                    "p_value":  r.p_value,
                    "drifted":  r.drifted,
                    "severity": r.severity,
                }
                for r in self.feature_results
            ],
        }


class DriftDetector:
    def __init__(self):
        self.psi_threshold = config.PSI_THRESHOLD
        self.ks_p_value    = config.KS_P_VALUE

    def _severity(self, psi):
        if psi < 0.1:  return "none"
        if psi < 0.2:  return "moderate"
        return "high"

    def _check_numeric(self, feature, ref, cur):
        psi   = _psi(ref, cur)
        _, p  = stats.ks_2samp(ref, cur)
        drifted = psi > self.psi_threshold or p < self.ks_p_value
        return FeatureResult(
            feature=feature, test="PSI+KS",
            score=psi, p_value=round(float(p), 4),
            drifted=drifted, severity=self._severity(psi)
        )

    def _check_categorical(self, feature, ref, cur):
        cats = sorted(set(ref.unique()) | set(cur.unique()))
        rc   = ref.value_counts().reindex(cats, fill_value=0)
        cc   = cur.value_counts().reindex(cats, fill_value=0)
        chi2, p, *_ = stats.chi2_contingency(np.array([rc.values, cc.values]))
        n       = len(ref) + len(cur)
        k       = len(cats)
        cramers = float(np.sqrt(chi2 / (n * max(k - 1, 1)))) if k > 1 else 0.0
        drifted = p < self.ks_p_value
        return FeatureResult(
            feature=feature, test="CHI2",
            score=round(cramers, 4), p_value=round(float(p), 4),
            drifted=drifted, severity="high" if drifted else "none"
        )

    def detect(self, ref_df, cur_df):
        results = []
        for f in config.NUMERIC_FEATURES:
            if f in ref_df.columns and f in cur_df.columns:
                results.append(self._check_numeric(
                    f, ref_df[f].dropna().values, cur_df[f].dropna().values
                ))
        for f in config.CATEGORICAL_FEATURES:
            if f in ref_df.columns and f in cur_df.columns:
                results.append(self._check_categorical(
                    f, ref_df[f].dropna(), cur_df[f].dropna()
                ))

        drifted     = [r.feature for r in results if r.drifted]
        drift_score = len(drifted) / len(results) if results else 0.0
        overall     = drift_score >= config.RETRAIN_THRESHOLD

        return DriftReport(
            feature_results=results,
            overall_drifted=overall,
            drifted_features=drifted,
            drift_score=drift_score,
        )
