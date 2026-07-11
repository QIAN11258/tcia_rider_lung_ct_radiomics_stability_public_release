"""Helpers for publishing workflow audit tables without local paths."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sanitize_path_value(value: object) -> object:
    """Remove local absolute workspace prefixes from a scalar value."""
    if pd.isna(value):
        return value

    text = str(value)
    project_root = str(PROJECT_ROOT)
    workspace_root = str(PROJECT_ROOT.parent)

    replacements = (
        (project_root + "/", ""),
        (workspace_root + "/", ""),
    )
    for prefix, replacement in replacements:
        text = text.replace(prefix, replacement)

    text = re.sub(r"/Users/[^,;\"\s]+", "<absolute_path_redacted>", text)
    text = re.sub(r"data_raw/.*?\.dcm", "<source_path_redacted>", text)
    text = re.sub(r"data_processed/[^,;\"\s]+", "<derived_path_redacted>", text)
    text = re.sub(r"outputs/figures/[^,;\"\s]+", "<figure_path_redacted>", text)

    return text


def publicize_dataframe(df: pd.DataFrame, path_columns: Iterable[str]) -> pd.DataFrame:
    """Return a copy with selected path-like columns stripped of local prefixes."""
    public = df.copy()
    for column in path_columns:
        if column in public.columns:
            public[column] = public[column].map(sanitize_path_value)
    return public
