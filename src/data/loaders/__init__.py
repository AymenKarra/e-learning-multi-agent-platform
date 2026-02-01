# Dataset loaders
from .oulad_loader import (
    download_oulad,
    load_oulad_tables,
    get_student_data,
    get_course_data,
)

__all__ = [
    "download_oulad",
    "load_oulad_tables",
    "get_student_data",
    "get_course_data",
]
