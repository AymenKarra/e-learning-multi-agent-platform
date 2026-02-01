import os
import zipfile
import requests
import pandas as pd
from pathlib import Path
from typing import Dict, Optional


# OULAD download URL
OULAD_URL = "https://analyse.kmi.open.ac.uk/open-dataset/download"
DATASET_NAME = "anonymisedData.zip"


def download_oulad(data_dir: str = "./data/raw") -> str:
    """
    Download the OULAD dataset if not already present.

    Args:
        data_dir: Directory to save the dataset

    Returns:
        Path to the extracted data directory
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    zip_path = data_path / DATASET_NAME
    extract_path = data_path / "oulad"

    # Check if already extracted
    if extract_path.exists() and any(extract_path.iterdir()):
        print(f"OULAD dataset already exists at {extract_path}")
        return str(extract_path)

    # Download if zip doesn't exist
    if not zip_path.exists():
        print(f"Downloading OULAD dataset from {OULAD_URL}...")
        response = requests.get(OULAD_URL, stream=True)
        response.raise_for_status()

        with open(zip_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Downloaded to {zip_path}")

    # Extract
    print(f"Extracting to {extract_path}...")
    extract_path.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_path)

    print("OULAD dataset ready!")
    return str(extract_path)


def load_oulad_tables(data_dir: str = "./data/raw/oulad") -> Dict[str, pd.DataFrame]:
    """
    Load all OULAD CSV files into DataFrames.

    The dataset contains these tables:
    - courses: Course information
    - assessments: Assessment details
    - vle: Virtual Learning Environment activities
    - studentInfo: Student demographics and outcomes
    - studentRegistration: Course registrations
    - studentAssessment: Assessment scores
    - studentVle: Student interactions with VLE

    Args:
        data_dir: Path to extracted OULAD data

    Returns:
        Dictionary of table_name -> DataFrame
    """
    data_path = Path(data_dir)

    tables = {}
    csv_files = list(data_path.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}. "
            "Run download_oulad() first."
        )

    for csv_file in csv_files:
        table_name = csv_file.stem  # filename without extension
        print(f"Loading {table_name}...")
        tables[table_name] = pd.read_csv(csv_file)

    print(f"Loaded {len(tables)} tables: {list(tables.keys())}")
    return tables


def get_student_data(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Create a unified student dataset by joining relevant tables.

    This combines student info with their assessment scores and VLE activity.

    Args:
        tables: Dictionary of OULAD tables

    Returns:
        Combined student DataFrame
    """
    # Start with student info
    students = tables["studentInfo"].copy()

    # Add average assessment scores per student
    if "studentAssessment" in tables:
        scores = tables["studentAssessment"].groupby("id_student").agg({
            "score": ["mean", "count"]
        }).reset_index()
        scores.columns = ["id_student", "avg_score", "num_assessments"]
        students = students.merge(scores, on="id_student", how="left")

    # Add average VLE clicks per student: mean of (sum of sum_click per id_student, id_site)
    if "studentVle" in tables:
        vle_activity = (
            tables["studentVle"]
            .groupby(["id_student", "id_site"])["sum_click"]
            .sum()
            .groupby(level="id_student")
            .mean()
            .reset_index()
        )
        vle_activity.columns = ["id_student", "average_clicks"]
        students = students.merge(vle_activity, on="id_student", how="left")

    # Fill NaN values
    students = students.fillna(0)

    return students


def get_course_data(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Get course information with VLE activity types.

    Args:
        tables: Dictionary of OULAD tables

    Returns:
        Course DataFrame with activity information
    """
    courses = tables["courses"].copy()

    # Add VLE activity counts per course
    if "vle" in tables:
        vle = tables["vle"]
        activity_counts = vle.groupby(["code_module", "code_presentation"]).agg({
            "id_site": "count",
            "activity_type": lambda x: list(x.unique())
        }).reset_index()
        activity_counts.columns = [
            "code_module", "code_presentation",
            "num_activities", "activity_types"
        ]
        courses = courses.merge(
            activity_counts,
            on=["code_module", "code_presentation"],
            how="left"
        )

    return courses
