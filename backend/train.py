from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from parser import COUPLED_FEATURE_COLS

OCEAN_COLS: List[str] = [
    "wl_lag1", "wl_lag2", "wl_lag3", "wl_lag6", "wl_lag12", "wl_lag24",
    "tidal_range_24h", "tide_velocity", "harmonic_wl", "harmonic_lead1", "hour_sin", "hour_cos",
]

METEO_COLS: List[str] = [
    "precipitation_mm", "rain_3h", "rain_6h", "rain_12h", "rain_24h",
    "wind_speed_ms", "u_east", "v_north", "onshore_wind", "pressure_anom", "temperature_c", "humidity_pct",
]

INTERACTION_COLS: List[str] = [
    "tide_rain_backwater", "tide_wind_surge", "flood_tide_runoff_trap",
]


class TideModelTrainer:
    def __init__(self, processed_dir: str = "data/processed", model_dir: str = "models"):
        self.processed_dir = Path(processed_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def train(self, station: str = "SMRG", test_ratio: float = 0.2) -> Dict[str, Any]:
        csv_path = self.processed_dir / f"features_{station.lower()}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Processed feature dataset not found: {csv_path}")

        df = pd.read_csv(csv_path)
        df = df.dropna(subset=COUPLED_FEATURE_COLS + ["target_wl"]).reset_index(drop=True)

        split_idx = int(len(df) * (1.0 - test_ratio))
        train_df = df.iloc[:split_idx]
        test_df = df.iloc[split_idx:]

        X_train = train_df[COUPLED_FEATURE_COLS]
        y_train = train_df["target_wl"]
        X_test = test_df[COUPLED_FEATURE_COLS]
        y_test = test_df["target_wl"]

        # 1. Ablation Baseline: BIG-only XGBoost (for accuracy comparison)
        baseline_model = XGBRegressor(
            n_estimators=220,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
        )
        baseline_model.fit(train_df[OCEAN_COLS], y_train)
        base_preds = baseline_model.predict(test_df[OCEAN_COLS])
        base_mae = float(mean_absolute_error(y_test, base_preds))

        # 2. Coupled BIG + BMKG XGBoost with Interaction Constraints
        # Group 0: Ocean + Cross-Interactions | Group 1: Meteo + Cross-Interactions
        interaction_groups = [
            OCEAN_COLS + INTERACTION_COLS,
            METEO_COLS + INTERACTION_COLS,
        ]

        coupled_model = XGBRegressor(
            n_estimators=320,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=1.0,
            interaction_constraints=interaction_groups,
            random_state=42,
        )
        coupled_model.fit(X_train, y_train)

        preds = coupled_model.predict(X_test)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))

        improvement_pct = round(((base_mae - mae) / max(base_mae, 1e-6)) * 100.0, 2)

        importances = dict(zip(COUPLED_FEATURE_COLS, [round(float(x), 5) for x in coupled_model.feature_importances_]))
        sorted_imp = dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True))

        metrics = {
            "mae": round(mae, 5),
            "rmse": round(rmse, 5),
            "r2": round(r2, 5),
            "ablation": {
                "big_only_mae_cm": round(base_mae * 100, 2),
                "coupled_mae_cm": round(mae * 100, 2),
                "improvement_pct": improvement_pct,
            },
        }

        artifact = {
            "station": station,
            "model": coupled_model,
            "feature_cols": COUPLED_FEATURE_COLS,
            "ocean_cols": OCEAN_COLS,
            "meteo_cols": METEO_COLS,
            "interaction_cols": INTERACTION_COLS,
            "metrics": metrics,
            "feature_importance": sorted_imp,
        }

        model_path = self.model_dir / f"xgb_pasut_{station.lower()}.joblib"
        joblib.dump(artifact, model_path)
        return metrics
