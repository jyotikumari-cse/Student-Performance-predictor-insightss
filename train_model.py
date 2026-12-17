"""
train_model.py
Loads and preprocesses data/student_performance.csv, trains and compares multiple
regression algorithms, evaluates MAE, MSE, RMSE, and R2 Score, selects the best
model, and saves it to models/best_model.pkl alongside models/model_metadata.json.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from generate_dataset import generate_student_dataset
from utils.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN, clean_dataset


def train_and_evaluate_models(
    data_path: str | Path = "data/student_performance.csv",
    model_output_path: str | Path = "models/best_model.pkl",
    metadata_output_path: str | Path = "models/model_metadata.json",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Execute end-to-end training, evaluation, and model selection workflow.
    """
    dataset_file = Path(data_path)
    if not dataset_file.exists():
        print(f"Dataset not found at {dataset_file}. Generating realistic dataset...")
        generate_student_dataset(output_path=dataset_file)

    raw_df = pd.read_csv(dataset_file)
    df = clean_dataset(raw_df)

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    candidate_models = {
        "Linear Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        ),
        "Ridge Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=1.0, random_state=random_state)),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_split=4,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Gradient Boosting Regressor": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "regressor",
                    GradientBoostingRegressor(
                        n_estimators=150,
                        learning_rate=0.06,
                        max_depth=3,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }

    evaluation_results = []
    trained_pipelines = {}

    for model_name, pipeline in candidate_models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        mae = float(mean_absolute_error(y_test, y_pred))
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, y_pred))

        evaluation_results.append(
            {
                "model_name": model_name,
                "mae": round(mae, 4),
                "mse": round(mse, 4),
                "rmse": round(rmse, 4),
                "r2_score": round(r2, 4),
            }
        )
        trained_pipelines[model_name] = pipeline

    # Sort primarily by highest R2 Score, secondarily by lowest RMSE
    evaluation_results.sort(key=lambda item: (-item["r2_score"], item["rmse"]))
    best_result = evaluation_results[0]
    best_model_name = best_result["model_name"]
    best_pipeline = trained_pipelines[best_model_name]

    model_file = Path(model_output_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_file)

    metadata = {
        "best_model": best_model_name,
        "best_metrics": best_result,
        "all_models": evaluation_results,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "total_samples": int(len(df)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    metadata_file = Path(metadata_output_path)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    with metadata_file.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    result_metadata = train_and_evaluate_models(
        data_path=project_root / "data" / "student_performance.csv",
        model_output_path=project_root / "models" / "best_model.pkl",
        metadata_output_path=project_root / "models" / "model_metadata.json",
    )

    print("\n=== Model Evaluation Comparison ===")
    comparison_df = pd.DataFrame(result_metadata["all_models"])
    print(comparison_df.to_string(index=False))
    print(
        f"\nSelected Best Model: {result_metadata['best_model']} "
        f"(R2 = {result_metadata['best_metrics']['r2_score']:.4f}, "
        f"RMSE = {result_metadata['best_metrics']['rmse']:.4f})"
    )
    print(f"Saved model to: {project_root / 'models' / 'best_model.pkl'}")
