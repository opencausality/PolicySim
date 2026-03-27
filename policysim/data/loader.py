"""Data loading utilities for PolicySim.

Provides functions to load policy documents (text / markdown) and historical
outcome data (CSV), plus validation helpers.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from policysim.exceptions import InsufficientDataError

logger = logging.getLogger("policysim.data")

# ── Constants ─────────────────────────────────────────────────────────────────

#: Minimum number of rows required in outcome CSV for calibration.
MIN_OUTCOME_ROWS = 6

#: Supported text extensions for policy documents.
TEXT_EXTENSIONS = {".txt", ".md", ".rst", ".text"}


# ── Policy text loader ────────────────────────────────────────────────────────


def load_policy_text(path: Path) -> str:
    """Load a policy document and return its text content.

    Parameters
    ----------
    path:
        Path to the policy file.  Supported formats: ``.txt``, ``.md``,
        ``.rst``, ``.text``.

    Returns
    -------
    str
        The full text content of the policy document.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file extension is not a supported text format.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Policy file not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in TEXT_EXTENSIONS:
        raise ValueError(
            f"Unsupported policy file format: '{suffix}'. "
            f"Supported formats: {sorted(TEXT_EXTENSIONS)}"
        )

    text = path.read_text(encoding="utf-8")
    logger.info("Loaded policy document: %s (%d characters)", path, len(text))

    if not text.strip():
        raise ValueError(f"Policy file is empty: {path}")

    return text


# ── Outcome data loader ───────────────────────────────────────────────────────


def load_outcomes(path: Path) -> pd.DataFrame:
    """Load historical outcome data from a CSV file.

    The CSV is expected to have a header row and at least ``MIN_OUTCOME_ROWS``
    data rows.  No specific column names are required at load time — validation
    against required columns is done separately via ``validate_outcomes``.

    Parameters
    ----------
    path:
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        The loaded data frame.  Numeric columns are automatically cast.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    InsufficientDataError
        If the CSV has fewer rows than the minimum required.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Outcomes CSV not found: {path}")

    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file '{path}': {exc}") from exc

    logger.info(
        "Loaded outcomes CSV: %s (%d rows, %d columns)",
        path,
        len(df),
        len(df.columns),
    )

    if len(df) < MIN_OUTCOME_ROWS:
        raise InsufficientDataError(
            f"Outcomes CSV has only {len(df)} rows — at least {MIN_OUTCOME_ROWS} "
            f"are required for reliable calibration."
        )

    # Coerce object columns that look numeric
    for col in df.columns:
        if df[col].dtype == object:
            try:
                df[col] = pd.to_numeric(df[col], errors="ignore")
            except Exception:
                pass

    return df


# ── Validation ────────────────────────────────────────────────────────────────


def validate_outcomes(df: pd.DataFrame, required_columns: list[str]) -> None:
    """Assert that the outcome data frame contains all required columns.

    Parameters
    ----------
    df:
        The data frame to validate.
    required_columns:
        Column names that must be present and numeric.

    Raises
    ------
    InsufficientDataError
        If any required column is missing or non-numeric.
    """
    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise InsufficientDataError(
            f"Outcomes CSV is missing required column(s): {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    non_numeric = []
    for col in required_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            non_numeric.append(col)

    if non_numeric:
        raise InsufficientDataError(
            f"The following required columns are not numeric: {non_numeric}. "
            "Ensure the CSV contains numerical outcome values."
        )

    # Check for zero-variance columns (useless for calibration)
    zero_var = []
    for col in required_columns:
        if df[col].std() == 0.0:
            zero_var.append(col)

    if zero_var:
        logger.warning(
            "Column(s) have zero variance and cannot be used for calibration: %s",
            zero_var,
        )

    logger.debug("Outcome validation passed for columns: %s", required_columns)


# ── Summary statistics ────────────────────────────────────────────────────────


def compute_baseline_stats(df: pd.DataFrame, outcome_columns: list[str]) -> dict[str, dict[str, float]]:
    """Compute descriptive statistics for each outcome column.

    Parameters
    ----------
    df:
        The outcome data frame.
    outcome_columns:
        Columns to compute statistics for.

    Returns
    -------
    dict[str, dict[str, float]]
        Mapping from column name to a dict with keys:
        ``mean``, ``std``, ``min``, ``max``, ``median``.
    """
    stats: dict[str, dict[str, float]] = {}
    for col in outcome_columns:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            series = df[col].dropna()
            stats[col] = {
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "median": float(series.median()),
            }
    return stats
