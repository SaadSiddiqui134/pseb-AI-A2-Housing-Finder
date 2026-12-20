"""
Take-Home Exercise Starter: Pure Pandas + NumPy + SQLite service
================================================================
Fill in each `# TODO` below using the hints, then verify with:
  pytest -v week2/day2/04_takehome_karachi_housing/tests/test_housing.py
"""

from contextlib import closing
import json
import logging
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Use this mapping in Task 1 to standardize messy raw neighborhood strings
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]

AREAS_REQUIRED_COLS = ["area_id", "area_name", "zone"]
LISTINGS_REQUIRED_COLS = [
    "listing_id",
    "title",
    "area_raw",
    "bedrooms",
    "baths",
    "sqft",
    "price_crore",
    "year_built",
]
CLEAN_LISTINGS_COLS = [
    "listing_id",
    "title",
    "area_id",
    "area_name",
    "bedrooms",
    "baths",
    "sqft",
    "price_crore",
    "year_built",
]


class DataValidationError(ValueError):
    """Raised when input data violates the ETL contract."""


def _require_dataframe(df: pd.DataFrame, name: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(df).__name__}")


def _require_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise DataValidationError(f"{name} is missing required columns: {missing}")


def _validate_areas(areas_df: pd.DataFrame) -> pd.DataFrame:
    _require_dataframe(areas_df, "areas_df")
    _require_columns(areas_df, AREAS_REQUIRED_COLS, "areas_df")
    if areas_df.empty:
        raise DataValidationError("areas_df must contain at least one neighborhood")

    areas = areas_df.loc[:, AREAS_REQUIRED_COLS].copy()
    for col in AREAS_REQUIRED_COLS:
        if areas[col].isna().any():
            raise DataValidationError(f"areas_df['{col}'] contains missing values")
        areas[col] = areas[col].astype(str).str.strip()
        if (areas[col] == "").any():
            raise DataValidationError(f"areas_df['{col}'] contains blank values")

    if areas["area_id"].duplicated().any():
        dupes = sorted(areas.loc[areas["area_id"].duplicated(keep=False), "area_id"].unique())
        raise DataValidationError(f"areas_df has duplicate area_id values: {dupes}")
    if areas["area_name"].duplicated().any():
        dupes = sorted(areas.loc[areas["area_name"].duplicated(keep=False), "area_name"].unique())
        raise DataValidationError(f"areas_df has duplicate area_name values: {dupes}")

    return areas.reset_index(drop=True)


def _coerce_numeric_series(series: pd.Series, col: str, *, allow_missing: bool) -> pd.Series:
    converted = pd.to_numeric(series, errors="coerce")
    values = converted.to_numpy(dtype=np.float64, na_value=np.nan)
    invalid = ~np.isfinite(values)
    if allow_missing:
        invalid &= series.notna().to_numpy()
    else:
        invalid |= series.isna().to_numpy()

    if invalid.any():
        bad_rows = [int(i) for i in np.flatnonzero(invalid)[:10]]
        suffix = " (first 10 shown)" if invalid.sum() > 10 else ""
        raise DataValidationError(
            f"Column '{col}' contains non-numeric, missing, or non-finite values "
            f"at row positions {bad_rows}{suffix}"
        )
    return converted


def _validate_raw_listings(raw_listings_df: pd.DataFrame) -> pd.DataFrame:
    _require_dataframe(raw_listings_df, "raw_listings_df")
    _require_columns(raw_listings_df, LISTINGS_REQUIRED_COLS, "raw_listings_df")

    listings = raw_listings_df.loc[:, LISTINGS_REQUIRED_COLS].copy()

    for col in ["listing_id", "title", "area_raw"]:
        if listings[col].isna().any():
            raise DataValidationError(f"raw_listings_df['{col}'] contains missing values")
        listings[col] = listings[col].astype(str).str.strip()
        if (listings[col] == "").any():
            raise DataValidationError(f"raw_listings_df['{col}'] contains blank values")

    for col in ["bedrooms", "baths", "sqft", "price_crore"]:
        listings[col] = _coerce_numeric_series(listings[col], col, allow_missing=False).astype(float)

    listings["year_built"] = _coerce_numeric_series(listings["year_built"], "year_built", allow_missing=True)

    for col in ["bedrooms", "baths", "sqft"]:
        values = listings[col].to_numpy(dtype=np.float64)
        if not np.equal(values, np.floor(values)).all():
            raise DataValidationError(f"Column '{col}' must contain whole numbers")
        listings[col] = listings[col].astype(int)

    if (listings["bedrooms"] < 1).any():
        raise DataValidationError("Column 'bedrooms' must be >= 1")
    if (listings["baths"] < 1).any():
        raise DataValidationError("Column 'baths' must be >= 1")
    if (listings["sqft"] <= 0).any():
        raise DataValidationError("Column 'sqft' must be > 0")

    year_built = listings["year_built"]
    year_values = year_built.to_numpy(dtype=np.float64, na_value=np.nan)
    present_years = ~np.isnan(year_values)
    if present_years.any():
        max_year = pd.Timestamp.now().year + 1
        if not np.equal(year_values[present_years], np.floor(year_values[present_years])).all():
            raise DataValidationError("Column 'year_built' must contain whole calendar years")
        if (year_values[present_years] < 1900).any() or (year_values[present_years] > max_year).any():
            raise DataValidationError(f"Column 'year_built' must be between 1900 and {max_year}")
    listings["year_built"] = year_built.astype("Int64")

    return listings


def _validate_clean_listings(clean: pd.DataFrame, areas: pd.DataFrame) -> None:
    if clean["listing_id"].duplicated().any():
        raise DataValidationError("Clean listings contain duplicate listing_id values")
    if clean["area_id"].isna().any():
        raise DataValidationError("Clean listings contain unmapped area_id values")
    unknown_areas = set(clean["area_id"]) - set(areas["area_id"])
    if unknown_areas:
        raise DataValidationError(f"Clean listings reference unknown area_id values: {sorted(unknown_areas)}")
    if (clean["price_crore"] <= 0).any():
        raise DataValidationError("Clean listings contain non-positive price_crore values")


def _write_sqlite_atomic(areas: pd.DataFrame, clean: pd.DataFrame, db_path: Path) -> None:
    output_dir = db_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    listings_to_load = clean.copy()
    listings_to_load["year_built"] = (
        listings_to_load["year_built"].astype(object).where(listings_to_load["year_built"].notna(), None)
    )

    tmp_db_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{db_path.name}.", suffix=".tmp", dir=output_dir)
        os.close(fd)
        tmp_db_path = Path(tmp_name)
        tmp_db_path.unlink(missing_ok=True)

        with closing(sqlite3.connect(tmp_db_path)) as conn:
            with conn:
                areas.to_sql("areas", conn, if_exists="replace", index=False)
                listings_to_load.to_sql("listings", conn, if_exists="replace", index=False)
                conn.execute("CREATE INDEX IF NOT EXISTS idx_listings_area_id ON listings(area_id)")

            area_count = conn.execute("SELECT COUNT(*) FROM areas").fetchone()[0]
            listing_count = conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0]

        if area_count != len(areas) or listing_count != len(clean):
            raise RuntimeError(
                f"SQLite load verification failed: expected {len(areas)} areas/{len(clean)} listings, "
                f"found {area_count} areas/{listing_count} listings"
            )

        os.replace(tmp_db_path, db_path)
        tmp_db_path = None
    finally:
        if tmp_db_path is not None:
            tmp_db_path.unlink(missing_ok=True)


def _write_json_atomic(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True)
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """
    Task 1: Build a repeatable (idempotent) ETL pipeline.
      - Input:  untouched areas_df (6 rows) and raw_listings_df (23 rows)
      - Output: (clean_df with 20 rows, report dict) + SQLite DB + quality_report.json
    """
    db_path = Path(db_path)
    areas = _validate_areas(areas_df)
    clean = _validate_raw_listings(raw_listings_df)

    report: dict[str, int] = {"raw_listings": int(len(clean))}

    # 1. Remove exact duplicate listing_id rows (fail loudly on conflicting duplicates).
    duplicate_mask = clean.duplicated(subset=["listing_id"], keep=False)
    duplicates_removed = int(clean.duplicated(subset=["listing_id"], keep="first").sum())
    if duplicate_mask.any():
        conflicting_ids = [
            str(listing_id)
            for listing_id, group in clean.loc[duplicate_mask].groupby("listing_id", sort=True)
            if len(group.drop_duplicates()) > 1
        ]
        if conflicting_ids:
            raise DataValidationError(
                f"Conflicting duplicate listing_id rows cannot be deduplicated safely: {conflicting_ids}"
            )
    clean = clean.drop_duplicates(subset=["listing_id"], keep="first").copy()
    report["duplicates_removed"] = duplicates_removed

    # 2. Normalize messy neighborhood strings and attach area_id.
    clean["area_name"] = clean["area_raw"].astype(str).str.strip().str.lower().map(AREA_MAP)
    unmapped_mask = clean["area_name"].isna()
    if unmapped_mask.any():
        unmapped_values = sorted(clean.loc[unmapped_mask, "area_raw"].astype(str).unique().tolist())
        raise DataValidationError(f"Unmapped area_raw values found: {unmapped_values}")

    area_lookup = dict(zip(areas["area_name"], areas["area_id"]))
    missing_areas = sorted(set(clean["area_name"]) - set(area_lookup))
    if missing_areas:
        raise DataValidationError(f"Normalized area_name values missing from areas_df: {missing_areas}")
    clean["area_id"] = clean["area_name"].map(area_lookup)

    # 3. Drop impossible non-positive prices, then IQR upper outliers.
    non_positive_mask = clean["price_crore"] <= 0
    report["negative_prices_dropped"] = int(non_positive_mask.sum())
    clean = clean.loc[~non_positive_mask].copy()

    outlier_prices_dropped = 0
    if not clean.empty:
        q1 = clean["price_crore"].quantile(0.25)
        q3 = clean["price_crore"].quantile(0.75)
        upper_fence = q3 + 1.5 * (q3 - q1)
        outlier_mask = clean["price_crore"] > upper_fence
        outlier_prices_dropped = int(outlier_mask.sum())
        clean = clean.loc[~outlier_mask].copy()
    report["outlier_prices_dropped"] = outlier_prices_dropped

    # 4. Keep blank year_built values (do NOT blindly dropna).
    report["missing_year_built_kept"] = int(clean["year_built"].isna().sum())
    report["clean_listings"] = int(len(clean))

    clean = (
        clean.loc[:, CLEAN_LISTINGS_COLS]
        .sort_values("listing_id", kind="mergesort")
        .reset_index(drop=True)
    )
    _validate_clean_listings(clean, areas)

    logger.info(
        "ETL complete: raw=%s duplicates_removed=%s non_positive_dropped=%s outliers_dropped=%s clean=%s",
        report["raw_listings"],
        report["duplicates_removed"],
        report["negative_prices_dropped"],
        report["outlier_prices_dropped"],
        report["clean_listings"],
    )

    _write_sqlite_atomic(areas, clean, db_path)
    _write_json_atomic(report, db_path.parent / "quality_report.json")
    return clean, report


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if int(value) < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return int(value)


def _read_only_connection(db_path: Path) -> closing[sqlite3.Connection]:
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {path}")
    uri = f"{path.resolve().as_uri()}?mode=ro"
    return closing(sqlite3.connect(uri, uri=True))


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Task 2a: Return all clean listings joined with neighborhood `zone` from SQLite."""
    sql = """
        SELECT
            l.listing_id,
            l.title,
            a.area_name,
            a.zone,
            l.bedrooms,
            l.baths,
            l.sqft,
            l.price_crore,
            l.year_built
        FROM listings AS l
        INNER JOIN areas AS a ON l.area_id = a.area_id
        ORDER BY l.listing_id ASC
    """
    with _read_only_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Task 2b: INNER JOIN + GROUP BY + parameterized HAVING COUNT(l.listing_id) >= ?."""
    min_listings = _positive_int(min_listings, "min_listings")
    sql = """
        SELECT
            a.area_name,
            a.zone,
            COUNT(l.listing_id) AS listing_count,
            ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
            ROUND(AVG(l.sqft), 0) AS avg_sqft
        FROM listings AS l
        INNER JOIN areas AS a ON l.area_id = a.area_id
        GROUP BY a.area_name, a.zone
        HAVING COUNT(l.listing_id) >= ?
        ORDER BY avg_price_crore DESC, a.area_name ASC
    """
    with _read_only_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=(min_listings,))


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Task 2c: LEFT JOIN + WHERE l.listing_id IS NULL to find areas with zero listings."""
    sql = """
        SELECT
            a.area_id,
            a.area_name,
            a.zone
        FROM areas AS a
        LEFT JOIN listings AS l ON a.area_id = l.area_id
        WHERE l.listing_id IS NULL
        ORDER BY a.area_name ASC
    """
    with _read_only_connection(db_path) as conn:
        return pd.read_sql_query(sql, conn)


def _positive_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value}")
    if number <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return number


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Task 3: Rank the closest matching Karachi homes by [bedrooms, sqft, price_crore].
    Uses min-max scaling (0..1) + Euclidean distance (`np.linalg.norm(home_vec - target_vec)`).
    """
    _require_dataframe(listings_df, "listings_df")
    _require_columns(listings_df, MATCH_FEATURE_COLS, "listings_df")
    top_n = _positive_int(top_n, "top_n")
    target_values = np.array(
        [
            _positive_number(target_bedrooms, "target_bedrooms"),
            _positive_number(target_sqft, "target_sqft"),
            _positive_number(target_price_crore, "target_price_crore"),
        ],
        dtype=np.float64,
    )

    if listings_df.empty:
        empty_result = listings_df.copy()
        empty_result["match_pct"] = pd.Series(dtype=np.float64)
        return empty_result

    try:
        raw_matrix = listings_df.loc[:, MATCH_FEATURE_COLS].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError("MATCH_FEATURE_COLS must contain numeric values") from exc

    if not np.isfinite(raw_matrix).all():
        raise DataValidationError("MATCH_FEATURE_COLS must contain only finite, non-missing numeric values")

    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)
    safe_span = np.where(col_max - col_min == 0, 1.0, col_max - col_min)
    norm_matrix = (raw_matrix - col_min) / safe_span
    target_norm = (target_values - col_min) / safe_span

    distances = np.linalg.norm(norm_matrix - target_norm, axis=1)
    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))
    match_scores = np.round(np.clip(1.0 - distances / max_dist, 0.0, 1.0) * 100.0, 1)

    ranked = listings_df.copy()
    ranked["match_pct"] = match_scores
    ranked["_distance"] = distances
    ranked["_original_order"] = np.arange(len(ranked))

    sort_columns = ["match_pct", "_distance"]
    sort_ascending = [False, True]
    if "listing_id" in ranked.columns:
        sort_columns.append("listing_id")
        sort_ascending.append(True)
    sort_columns.append("_original_order")
    sort_ascending.append(True)

    ranked = (
        ranked.sort_values(sort_columns, ascending=sort_ascending, kind="mergesort")
        .drop(columns=["_distance", "_original_order"])
        .head(top_n)
        .reset_index(drop=True)
    )
    return ranked
