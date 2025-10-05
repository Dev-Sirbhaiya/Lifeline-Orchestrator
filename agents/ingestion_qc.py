"""
Quality control and ingestion utilities for CTG data.

This module mirrors the original ingestion code but resides in the new
package namespace. It can load CTG data from an Excel file, synthesize
missing columns present in the old pipeline (b, e, DR), cap outliers, impute
missing values and compute a simple quality score.
"""
import os
import logging
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer

REQUIRED_FEATURES = [
    'b','e','AC','FM','UC','DL','DS','DP','DR','LB',
    'ASTV','MSTV','ALTV','MLTV','Width','Min','Max',
    'Nmax','Nzeros','Mode','Mean','Median','Variance','Tendency'
]
TARGET = 'NSP'
_OPTIONAL_REAL_CTG = {'b', 'e', 'DR'}


class IngestionQCAgent:
    """Loader and quality controller for CTG Excel files."""
    def __init__(self):
        self.quality_report = {}

    def _load_excel(self, path):
        for sheet in ['Raw Data', 0, 'Data', 'CTG']:
            try:
                return pd.read_excel(path, sheet_name=sheet)
            except Exception:
                continue
        raise ValueError("Could not read ctg.xlsx.")

    def _synthesize_missing_real_ctg_cols(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if 'b' not in df.columns:
            df['b'] = 0.0
        if 'e' not in df.columns:
            if 'Width' in df.columns:
                df['e'] = df['Width'].astype(float)
            else:
                df['e'] = 1.0
        if 'DR' not in df.columns:
            df['DR'] = 0.0
        return df

    def load(self, data_path):
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Missing {data_path}")
        df = self._load_excel(data_path)
        df.columns = [str(c).strip() for c in df.columns]
        if TARGET not in df.columns:
            candidates = [c for c in df.columns if c.upper() == 'NSP']
            if candidates:
                df = df.rename(columns={candidates[0]: TARGET})
            else:
                raise ValueError("Missing NSP")
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='ignore')
        missing = [c for c in REQUIRED_FEATURES if c not in df.columns and c not in _OPTIONAL_REAL_CTG]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        needs_synth = any(c not in df.columns for c in _OPTIONAL_REAL_CTG)
        if needs_synth:
            logging.info("Synthesizing ['b','e','DR'] to match original pipeline expectations.")
            df = self._synthesize_missing_real_ctg_cols(df)
        for c in REQUIRED_FEATURES + [TARGET]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors='coerce')
        df = df.dropna(subset=[TARGET]).copy()
        u = sorted(df[TARGET].dropna().unique())
        if set(u) == {1, 2, 3}:
            df[TARGET] = df[TARGET] - 1
        elif set(u) == {0, 1, 2}:
            pass
        else:
            raise ValueError(f"Unexpected NSP labels: {u}")
        return df

    def compute_normalized_decelerations(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if {'b', 'e'}.issubset(df.columns):
            duration = (df['e'] - df['b']).replace(0, pd.NA)
            duration = duration.fillna(duration.median())
        else:
            duration = 1.0
        for raw, norm in (('DL','DL_norm'), ('DS','DS_norm'), ('DP','DP_norm')):
            if raw in df.columns:
                df[norm] = df[raw] / duration
            else:
                df[norm] = 0.0
        return df

    def iqr_cap(self, s, k=3.0):
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        return s.clip(low, high), int(((s < low) | (s > high)).sum())

    def process(self, data_path):
        df = self.load(data_path)
        df = self.compute_normalized_decelerations(df)
        out_total = 0
        for c in REQUIRED_FEATURES:
            df[c], cnt = self.iqr_cap(df[c])
            out_total += cnt
        self.quality_report['outliers_detected'] = int(out_total)
        imputer = SimpleImputer(strategy='median')
        all_cols = REQUIRED_FEATURES + [f"{d}_norm" for d in ['DL','DS','DP']]
        df[all_cols] = imputer.fit_transform(df[all_cols])
        if {'b', 'e'}.issubset(df.columns):
            eb_ok = bool((df['e'] > df['b']).all())
        else:
            eb_ok = True
        lb_ok = bool(df['LB'].between(50, 220).all())
        self.quality_report['overall_quality_score'] = float(eb_ok and lb_ok)
        return df, self.quality_report