"""
generate_dataset.py
Generates a realistic, reproducible academic dataset for the
Student Performance Predictor ML pipeline and saves it to data/student_performance.csv.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def assign_performance_category(marks: float) -> str:
    """Map numeric final marks (0-100) to an academic performance band."""
    if marks >= 85.0:
        return "Distinction"
    if marks >= 75.0:
        return "First Class"
    if marks >= 60.0:
        return "Second Class"
    if marks >= 45.0:
        return "Pass"
    return "Needs Improvement"


def generate_student_dataset(
    n_samples: int = 600,
    seed: int = 42,
    output_path: str | Path = "data/student_performance.csv",
) -> pd.DataFrame:
    """
    Create a synthetic but realistic student academic dataset.

    Features:
        - attendance_percentage (0-100)
        - internal_marks (0-100)
        - previous_exam_marks (0-100)
    Target:
        - final_exam_marks (0-100)
    """
    rng = np.random.default_rng(seed)

    # Simulate underlying student engagement and baseline academic aptitude
    aptitude = rng.normal(loc=70.0, scale=13.5, size=n_samples)
    consistency = rng.normal(loc=78.0, scale=12.0, size=n_samples)

    # Attendance percentage: mostly 55%-98%, with some lower-attendance cases
    attendance_raw = 0.75 * consistency + 0.25 * aptitude + rng.normal(2.0, 6.5, size=n_samples)
    attendance_percentage = np.clip(np.round(attendance_raw, 2), 32.0, 100.0)

    # Previous examination marks: strongly tied to baseline aptitude
    previous_raw = 0.85 * aptitude + 0.15 * attendance_percentage + rng.normal(0.0, 5.5, size=n_samples)
    previous_exam_marks = np.clip(np.round(previous_raw, 2), 25.0, 99.0)

    # Internal assessment marks: reflects both attendance/participation and aptitude
    internal_raw = (
        0.35 * attendance_percentage
        + 0.45 * previous_exam_marks
        + 0.20 * consistency
        + rng.normal(1.5, 4.8, size=n_samples)
    )
    internal_marks = np.clip(np.round(internal_raw, 2), 28.0, 100.0)

    # Realistic non-linear academic penalty for severe low attendance (< 60%)
    attendance_penalty = np.where(
        attendance_percentage < 60.0,
        (60.0 - attendance_percentage) * 0.18,
        0.0,
    )

    # Final examination marks: weighted combination + realistic exam variance
    final_raw = (
        0.24 * attendance_percentage
        + 0.38 * internal_marks
        + 0.38 * previous_exam_marks
        - attendance_penalty
        + rng.normal(0.0, 2.6, size=n_samples)
    )
    final_exam_marks = np.clip(np.round(final_raw, 2), 0.0, 100.0)

    df = pd.DataFrame(
        {
            "attendance_percentage": attendance_percentage,
            "internal_marks": internal_marks,
            "previous_exam_marks": previous_exam_marks,
            "final_exam_marks": final_exam_marks,
        }
    )
    df["performance_category"] = df["final_exam_marks"].apply(assign_performance_category)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    return df


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    dataset_path = project_root / "data" / "student_performance.csv"
    generated_df = generate_student_dataset(output_path=dataset_path)
    print(f"Dataset generated successfully: {dataset_path}")
    print(f"Total records: {len(generated_df)}")
    print("\nSummary statistics:")
    print(generated_df.describe().round(2))
