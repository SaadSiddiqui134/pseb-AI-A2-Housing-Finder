"""Validation, edge-case, and regression tests for the housing service."""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

APP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(APP_DIR))

from housing_service import (
    DataValidationError,
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

RAW_DIR = APP_DIR / "data" / "raw"


@pytest.fixture()
def raw_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(RAW_DIR / "areas.csv"), pd.read_csv(RAW_DIR / "listings_raw.csv")


@pytest.fixture()
def clean_db(tmp_path: Path, raw_inputs: tuple[pd.DataFrame, pd.DataFrame]) -> Path:
    areas_df, raw_listings_df = raw_inputs
    db_path = tmp_path / "karachi_housing.db"
    run_housing_etl(areas_df, raw_listings_df, db_path)
    return db_path


# ---------------------------------------------------------------------------
# ETL validation and cleaning
# ---------------------------------------------------------------------------


def test_etl_keeps_blank_year_built_and_expected_schema(
    tmp_path: Path, raw_inputs: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    areas_df, raw_listings_df = raw_inputs
    db_path = tmp_path / "nested" / "karachi_housing.db"
    clean, report = run_housing_etl(areas_df, raw_listings_df, db_path)

    assert list(clean.columns) == [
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
    assert clean["listing_id"].is_unique
    assert clean["listing_id"].tolist() == sorted(clean["listing_id"].tolist())
    assert report["clean_listings"] == 20
    assert report["missing_year_built_kept"] == 4
    assert clean["year_built"].isna().sum() == 4
    assert pd.isna(clean.loc[clean["listing_id"] == "H104", "year_built"]).all()
    assert "H121" not in set(clean["listing_id"])  # negative price
    assert "H122" not in set(clean["listing_id"])  # 999 Cr outlier
    assert clean["listing_id"].value_counts().max() == 1
    assert (clean["price_crore"] > 0).all()
    assert clean["area_id"].notna().all()
    assert db_path.exists()


def test_etl_report_and_database_are_repeatable(
    tmp_path: Path, raw_inputs: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    areas_df, raw_listings_df = raw_inputs
    db_path = tmp_path / "karachi_housing.db"

    clean1, report1 = run_housing_etl(areas_df, raw_listings_df, db_path)
    report_file = tmp_path / "quality_report.json"
    persisted1 = json.loads(report_file.read_text(encoding="utf-8"))
    with sqlite3.connect(db_path) as conn:
        counts1 = (
            conn.execute("SELECT COUNT(*) FROM areas").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0],
            conn.execute(
                "SELECT COUNT(*) FROM listings WHERE year_built IS NULL"
            ).fetchone()[0],
        )

    clean2, report2 = run_housing_etl(areas_df, raw_listings_df, db_path)
    persisted2 = json.loads(report_file.read_text(encoding="utf-8"))
    with sqlite3.connect(db_path) as conn:
        counts2 = (
            conn.execute("SELECT COUNT(*) FROM areas").fetchone()[0],
            conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0],
            conn.execute(
                "SELECT COUNT(*) FROM listings WHERE year_built IS NULL"
            ).fetchone()[0],
        )

    pd.testing.assert_frame_equal(clean1, clean2)
    assert report1 == report2 == persisted1 == persisted2
    assert counts1 == counts2 == (6, 20, 4)
    assert set(report1) == {
        "raw_listings",
        "duplicates_removed",
        "negative_prices_dropped",
        "outlier_prices_dropped",
        "missing_year_built_kept",
        "clean_listings",
    }


def test_etl_does_not_modify_raw_csv_files(
    tmp_path: Path, raw_inputs: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    areas_df, raw_listings_df = raw_inputs
    raw_files = sorted(RAW_DIR.glob("*.csv"))
    before = {path.name: path.read_bytes() for path in raw_files}

    run_housing_etl(areas_df, raw_listings_df, tmp_path / "karachi_housing.db")

    after = {path.name: path.read_bytes() for path in raw_files}
    assert before == after


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda df: df.drop(columns=["price_crore"]),
            "missing required columns",
        ),
        (
            lambda df: df.assign(area_raw=df["area_raw"].replace("Clifton", "Atlantis")),
            "Unmapped area_raw",
        ),
        (
            lambda df: pd.concat([df, df.iloc[[0]].assign(price_crore=123.0)], ignore_index=True),
            "Conflicting duplicate",
        ),
        (
            lambda df: df.assign(price_crore=df["price_crore"].replace(4.2, "not-a-number")),
            "non-numeric",
        ),
        (
            lambda df: df.assign(bedrooms=df["bedrooms"].replace(3, 0)),
            "bedrooms",
        ),
        (
            lambda df: df.assign(sqft=df["sqft"].replace(1850, -10)),
            "sqft",
        ),
        (
            lambda df: df.assign(bedrooms=df["bedrooms"].replace(3, 3.5)),
            "whole numbers",
        ),
        (
            lambda df: df.assign(year_built=df["year_built"].replace(2021, 1800)),
            "year_built",
        ),
    ],
)
def test_etl_rejects_invalid_listing_data(
    tmp_path: Path,
    raw_inputs: tuple[pd.DataFrame, pd.DataFrame],
    mutator,
    match: str,
) -> None:
    areas_df, raw_listings_df = raw_inputs
    bad_listings = mutator(raw_listings_df)

    with pytest.raises(DataValidationError, match=match):
        run_housing_etl(areas_df, bad_listings, tmp_path / "karachi_housing.db")


def test_etl_rejects_invalid_areas(
    tmp_path: Path, raw_inputs: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    areas_df, raw_listings_df = raw_inputs

    with pytest.raises(DataValidationError, match="duplicate area_id"):
        run_housing_etl(
            pd.concat([areas_df, areas_df.iloc[[0]]], ignore_index=True),
            raw_listings_df,
            tmp_path / "karachi_housing.db",
        )

    with pytest.raises(DataValidationError, match="missing required columns"):
        run_housing_etl(areas_df.drop(columns=["zone"]), raw_listings_df, tmp_path / "karachi_housing.db")


def test_etl_rejects_non_dataframe_inputs(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        run_housing_etl("not a dataframe", pd.DataFrame(), tmp_path / "karachi_housing.db")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# SQLite queries
# ---------------------------------------------------------------------------


def test_query_all_listings_columns_and_order(clean_db: Path) -> None:
    all_listings = query_all_listings(clean_db)
    assert len(all_listings) == 20
    assert list(all_listings.columns) == [
        "listing_id",
        "title",
        "area_name",
        "zone",
        "bedrooms",
        "baths",
        "sqft",
        "price_crore",
        "year_built",
    ]
    assert all_listings["listing_id"].tolist() == sorted(all_listings["listing_id"].tolist())
    assert all_listings["zone"].notna().all()


def test_area_summary_is_parameterized_and_validated(clean_db: Path) -> None:
    summary = query_area_summary(clean_db, min_listings=4)
    assert list(summary.columns) == [
        "area_name",
        "zone",
        "listing_count",
        "avg_price_crore",
        "avg_sqft",
    ]
    assert len(summary) == 5
    assert (summary["listing_count"] >= 4).all()
    assert summary["avg_price_crore"].is_monotonic_decreasing

    assert query_area_summary(clean_db, min_listings=5).empty

    with pytest.raises(ValueError):
        query_area_summary(clean_db, min_listings=0)
    with pytest.raises(TypeError):
        query_area_summary(clean_db, min_listings=True)
    with pytest.raises(TypeError):
        query_area_summary(clean_db, min_listings="1 OR 1=1")  # type: ignore[arg-type]


def test_empty_areas_and_missing_database(clean_db: Path, tmp_path: Path) -> None:
    empty_areas = query_empty_areas(clean_db)
    assert list(empty_areas.columns) == ["area_id", "area_name", "zone"]
    assert empty_areas["area_name"].tolist() == ["Bahria Town"]
    assert empty_areas["area_id"].tolist() == ["A06"]

    with pytest.raises(FileNotFoundError):
        query_all_listings(tmp_path / "does_not_exist.db")


# ---------------------------------------------------------------------------
# Similar-homes matcher
# ---------------------------------------------------------------------------


def test_matcher_does_not_mutate_input_and_is_deterministic(clean_db: Path) -> None:
    all_listings = query_all_listings(clean_db)
    before = all_listings.copy(deep=True)

    matches1 = find_similar_homes(all_listings, 3, 1800, 3.8, top_n=5)
    matches2 = find_similar_homes(all_listings, 3, 1800, 3.8, top_n=5)

    pd.testing.assert_frame_equal(all_listings, before)
    pd.testing.assert_frame_equal(matches1, matches2)
    assert len(matches1) == 5
    assert matches1["match_pct"].is_monotonic_decreasing
    assert matches1["match_pct"].between(0, 100).all()
    assert matches1["listing_id"].is_unique


def test_matcher_handles_empty_input() -> None:
    empty = pd.DataFrame(
        columns=["listing_id", "bedrooms", "sqft", "price_crore"],
    )
    result = find_similar_homes(empty, 3, 1800, 3.8, top_n=3)
    assert result.empty
    assert list(result.columns) == ["listing_id", "bedrooms", "sqft", "price_crore", "match_pct"]


def test_matcher_handles_zero_span_feature_and_clamps_scores() -> None:
    identical = pd.DataFrame(
        {
            "listing_id": ["B", "A"],
            "bedrooms": [3, 3],
            "sqft": [1800, 1800],
            "price_crore": [4.0, 4.0],
        }
    )
    exact = find_similar_homes(identical, 3, 1800, 4.0, top_n=2)
    assert exact["match_pct"].tolist() == [100.0, 100.0]
    assert exact["listing_id"].tolist() == ["A", "B"]  # deterministic tie-breaker

    far = find_similar_homes(identical, 100, 100000, 1000.0, top_n=1)
    assert far["match_pct"].tolist() == [0.0]


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"target_bedrooms": 0, "target_sqft": 1800, "target_price_crore": 3.8}, ValueError),
        ({"target_bedrooms": 3, "target_sqft": -1, "target_price_crore": 3.8}, ValueError),
        ({"target_bedrooms": 3, "target_sqft": 1800, "target_price_crore": float("nan")}, ValueError),
        ({"target_bedrooms": "3", "target_sqft": 1800, "target_price_crore": 3.8}, TypeError),
        ({"target_bedrooms": True, "target_sqft": 1800, "target_price_crore": 3.8}, TypeError),
    ],
)
def test_matcher_rejects_invalid_targets(clean_db: Path, kwargs: dict, error: type[Exception]) -> None:
    all_listings = query_all_listings(clean_db)
    with pytest.raises(error):
        find_similar_homes(all_listings, **kwargs)


def test_matcher_rejects_invalid_frame_and_top_n(clean_db: Path) -> None:
    all_listings = query_all_listings(clean_db)

    with pytest.raises(DataValidationError):
        find_similar_homes(all_listings.drop(columns=["sqft"]), 3, 1800, 3.8)
    with pytest.raises(DataValidationError):
        find_similar_homes(
            all_listings.assign(sqft=all_listings["sqft"].replace(all_listings["sqft"].iloc[0], np.nan)),
            3,
            1800,
            3.8,
        )
    with pytest.raises(ValueError):
        find_similar_homes(all_listings, 3, 1800, 3.8, top_n=0)
    with pytest.raises(TypeError):
        find_similar_homes(all_listings, 3, 1800, 3.8, top_n=True)
