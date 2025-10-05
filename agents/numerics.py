"""
Tabular CTG classifier using gradient boosting ensembles.

This agent blends LightGBM and XGBoost to produce a calibrated class
probability. It can optionally generate synthetic samples of the high‑risk
class to address class imbalance. Two modes are supported via the ``mode``
parameter: "standard" for quick training and "high" for stronger models
using more synthetic data and deeper ensembles.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score
from sklearn.isotonic import IsotonicRegression
from imblearn.combine import SMOTETomek
import lightgbm as lgb
import xgboost as xgb

TARGET = "NSP"


def generate_synthetic_tabular_data(df, target_class=2, n_synthetic=200):
    """Generate simple synthetic pathologic cases from real samples.

    This helper synthesizes pathologic cases by jittering the continuous
    features and flipping the baseline heart rate or variability features to
    simulate decelerations or tachy/brady events. It returns a DataFrame
    containing the new synthetic cases with a ``synthetic`` column set to 1.
    """
    synthetic_rows = []
    patho = df[df[TARGET] == target_class]
    if len(patho) < 5:
        return pd.DataFrame()

    for _ in range(n_synthetic):
        t = patho.sample(1).iloc[0]
        s = t.copy()

        # Late decelerations
        if np.random.rand() > 0.5:
            s["DS"] = np.clip(t["DS"] + np.random.randn() * 2, 0, 10)
            s["DP"] = np.clip(t["DP"] + np.random.randn() * 1.5, 0, 5)
            s["ASTV"] = np.clip(t["ASTV"] - abs(np.random.randn()) * 3, 1, 10)

        # Reduced variability
        if np.random.rand() > 0.5:
            s["MSTV"] = np.clip(np.random.randn() * 0.2 + 0.5, 0.05, 2)
            s["ALTV"] = np.clip(np.random.randn() * 2 + 5, 0, 10)

        # Tachy/brady
        if np.random.rand() > 0.3:
            s["LB"] = np.clip(
                t["LB"] + np.random.choice([-20, 20]) + np.random.randn() * 5, 60, 200
            )

        s[TARGET] = target_class
        s["synthetic"] = 1
        synthetic_rows.append(s)

    return pd.DataFrame(synthetic_rows)


class CTGNumericsAgent:
    """Tabular classifier for CTG records using gradient boosting ensembles.

    Parameters
    ----------
    use_synthetic : bool, default True
        Whether to augment the training data with generated synthetic pathologic cases.
    mode : {"standard", "high"}, default "standard"
        Controls the model capacity and amount of synthetic augmentation. In
        "high" mode the agent generates more synthetic cases and trains
        larger ensembles, yielding potentially higher accuracy at the cost of
        longer training time.
    """

    def __init__(self, use_synthetic: bool = True, mode: str = "standard"):
        self.use_synthetic = use_synthetic
        self.mode = (mode or "standard").lower()
        self.scaler = StandardScaler()
        self.models = {}
        self.calibrator = None
        self.feature_columns = None  # persist schema used at fit time

    def _ensure_schema(self, df_like: pd.DataFrame) -> pd.DataFrame:
        """Reindex incoming data to the exact feature schema used during fit.

        Missing columns are filled with 0; extra columns are dropped. This
        allows predictions on arbitrary DataFrames as long as the column names
        match those used at training.
        """
        X = df_like.drop(columns=[TARGET], errors="ignore").copy()
        if self.feature_columns is None:
            self.feature_columns = list(X.columns)
        # Add any missing columns (e.g., 'synthetic') with zeros
        for c in self.feature_columns:
            if c not in X.columns:
                X[c] = 0
        # Drop any unexpected columns and order columns identically
        X = X[self.feature_columns]
        return X

    def train(self, df: pd.DataFrame) -> dict:
        """Fit the tabular models and return validation metrics.

        The method optionally appends synthetic samples and trains both
        LightGBM and XGBoost. Their predictions are blended and calibrated
        using isotonic regression. The returned metrics are computed on a
        held‑out validation split.
        """
        df = df.copy()
        # Ensure a 'synthetic' indicator exists so schema is stable
        if "synthetic" not in df.columns:
            df["synthetic"] = 0

        X = df.drop(columns=[TARGET])
        y = df[TARGET]

        # Generate + append synthetic data (keeps 'synthetic'=1 for synth)
        if self.use_synthetic:
            # Use more synthetic examples in high mode
            n_synth = 600 if self.mode == "high" else 300
            synth = generate_synthetic_tabular_data(df, 2, n_synth)
            if len(synth) > 0:
                # Save/append to disk log of synthetic cases
                os.makedirs("data", exist_ok=True)
                synth_path = "data/ctg_synthetic.xlsx"
                if os.path.exists(synth_path):
                    # try to read existing file; if corrupted treat as empty
                    try:
                        old = pd.read_excel(synth_path)
                    except Exception:
                        old = pd.DataFrame()
                    new_df = pd.concat([old, synth], ignore_index=True)
                else:
                    new_df = synth.copy()
                new_df.to_excel(synth_path, index=False)
                # Append to training set
                X = pd.concat([X, synth.drop(columns=[TARGET])], ignore_index=True)
                y = pd.concat([y, synth[TARGET]], ignore_index=True)

        # Persist the exact feature set used from now on
        self.feature_columns = list(X.columns)

        # Balance dataset with SMOTETomek
        smt = SMOTETomek()
        X_bal, y_bal = smt.fit_resample(X, y)

        # Scale features
        X_bal = self.scaler.fit_transform(X_bal)

        # Split into train/validation
        X_train, X_val, y_train, y_val = train_test_split(
            X_bal, y_bal, test_size=0.2, stratify=y_bal, random_state=42
        )

        # -------------------
        # Train LightGBM
        # -------------------
        lgb_train = lgb.Dataset(X_train, label=y_train)
        # Increase depth/trees in high mode
        lgb_params = {
            "objective": "multiclass",
            "num_class": 3,
            "metric": "multi_logloss",
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "num_leaves": 31 if self.mode == "standard" else 63,
        }
        num_boost_round = 200 if self.mode == "standard" else 400
        lgbm = lgb.train(lgb_params, lgb_train, num_boost_round=num_boost_round)
        self.models["lgbm"] = lgbm

        # -------------------
        # Train XGBoost
        # -------------------
        xgbm = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            learning_rate=0.05,
            n_estimators=300 if self.mode == "standard" else 500,
            max_depth=6 if self.mode == "standard" else 8,
            subsample=0.8,
        )
        xgbm.fit(X_train, y_train)
        self.models["xgbm"] = xgbm

        # Blend predictions on validation set
        p_lgb = lgbm.predict(X_val)
        p_xgb = xgbm.predict_proba(X_val)
        p_blend = 0.5 * p_lgb + 0.5 * p_xgb

        # Calibrate with isotonic regression on max probs
        self.calibrator = IsotonicRegression(out_of_bounds="clip")
        self.calibrator.fit(
            p_blend.max(1), (y_val == p_blend.argmax(1)).astype(int)
        )

        preds = p_blend.argmax(1)
        return {
            "balanced_accuracy": float(balanced_accuracy_score(y_val, preds)),
            "macro_f1": float(f1_score(y_val, preds, average="macro")),
            "pathologic_recall": float(
                recall_score(y_val, preds, labels=[2], average="macro")
            )
            if 2 in set(y_val)
            else None,
        }

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Predict class probabilities for the given DataFrame.

        The input DataFrame is reindexed to the training schema, scaled and
        passed through both LightGBM and XGBoost models. Their predictions
        are blended and calibrated via isotonic regression.
        """
        X = self._ensure_schema(df)
        Xs = self.scaler.transform(X)
        p_lgb = self.models["lgbm"].predict(Xs)
        p_xgb = self.models["xgbm"].predict_proba(Xs)
        p_blend = 0.5 * p_lgb + 0.5 * p_xgb

        # Apply calibration
        calibrated = []
        for row in p_blend:
            conf = row.max()
            scale = self.calibrator.predict([conf])[0]
            calibrated.append(row * scale / row.sum())
        return np.array(calibrated)