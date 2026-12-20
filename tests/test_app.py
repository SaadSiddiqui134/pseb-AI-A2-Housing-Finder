"""Streamlit UI smoke test for the Raw vs Clean ETL Audit view."""

import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_raw_vs_clean_audit_view_and_rerun() -> None:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.run()
    assert not app.exception

    app.radio(key="takehome_housing_view").set_value("4. Raw vs Clean ETL Audit").run()
    assert not app.exception

    raw_df, clean_df = [element.value for element in app.dataframe]
    assert raw_df.shape == (23, 8)
    assert clean_df.shape == (20, 9)
    assert "area_name" in clean_df.columns
    assert "zone" in clean_df.columns

    assert len(app.json) == 1
    report = json.loads(app.json[0].value)
    assert report["raw_listings"] == 23
    assert report["clean_listings"] == 20
    assert report["duplicates_removed"] == 1

    app.button[0].click().run()
    assert not app.exception
    assert any("refreshed" in message.value for message in app.success)
    assert [element.value.shape for element in app.dataframe] == [(23, 8), (20, 9)]
    assert json.loads(app.json[0].value) == report
