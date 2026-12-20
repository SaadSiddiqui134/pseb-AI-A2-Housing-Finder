"""
Take-Home Exercise Starter: Karachi Housing Finder (Streamlit UI)
=================================================================
Run: streamlit run app.py

REAL-WORLD PROBLEM STATEMENT:
- A Karachi property portal receives messy housing listings with inconsistent neighborhood
  names (" dha phase 6 ", "DHA-6", "gulshan"), duplicate listings, and typo prices (-2.5 Cr,
  999 Cr). Homebuyers want to pick their preferred bedrooms, sq ft, and budget and instantly
  see the closest matching homes, plus honest neighborhood and bedroom price charts.

Work order:
1. Complete Tasks 1-3 in `housing_service.py` until `pytest` passes green.
2. Complete Task 4 (the 3 honest charts + "How to read" captions) in View 3 below.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from housing_service import (
    find_similar_homes,
    query_all_listings,
    query_area_summary,
    query_empty_areas,
    run_housing_etl,
)

BASE_DIR = Path(__file__).parent
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "cleaned" / "karachi_housing.db"

st.set_page_config(page_title="Karachi Housing Finder (Take-Home)", layout="wide")
st.title("Karachi Housing Finder — Week 2 Take-Home Exercise")
st.caption(
    "Scenario: Clean 23 messy Karachi property listings into SQLite (20 clean homes), "
    "match homes by Bedrooms + Sq Ft + Budget, and build 3 honest charts with 'How to read' captions."
)

areas_raw_df = pd.read_csv(RAW_DIR / "areas.csv")
listings_raw_df = pd.read_csv(RAW_DIR / "listings_raw.csv")

# Step 1: Run student's ETL (shows a friendly TODO reminder until Task 1 is implemented)
try:
    if "housing_report" not in st.session_state or not DB_PATH.exists():
        _, initial_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        st.session_state["housing_report"] = initial_report
    report = st.session_state["housing_report"]
    listings_df = query_all_listings(DB_PATH)
except NotImplementedError as todo_err:
    st.warning(f"**Starter TODO:** {todo_err}")
    st.info("Open `housing_service.py` and follow the `# TODO` hints.")
    with st.expander("Preview Untouched Raw Data (`data/raw/`)", expanded=True):
        st.dataframe(listings_raw_df, use_container_width=True, hide_index=True)
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Raw Listings", report["raw_listings"])
col2.metric("Duplicates Removed", report["duplicates_removed"])
col3.metric("Bad / Outlier Prices Dropped", report["negative_prices_dropped"] + report["outlier_prices_dropped"])
col4.metric("Clean Karachi Homes", report["clean_listings"])

st.divider()

active_view = st.radio(
    "Select View:",
    options=[
        "1. Find Similar Homes (Matcher)",
        "2. Neighborhood SQL Explorer",
        "3. Honest EDA Charts (Task 4)",
        "4. Raw vs Clean ETL Audit",
    ],
    horizontal=True,
    key="takehome_housing_view",
)

if active_view == "1. Find Similar Homes (Matcher)":
    st.subheader("Pick Your Ideal Home Specs")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        target_bedrooms = st.radio("Bedrooms", options=[2, 3, 4, 5], index=1, horizontal=True, key="bed_choice")
    with c2:
        target_sqft = st.slider("Area (Sq Ft)", min_value=900, max_value=4500, value=1800, step=100, key="sqft_choice")
    with c3:
        target_price = st.slider(
            "Target Budget (PKR Crore)", min_value=1.0, max_value=12.0, value=3.8, step=0.2, key="price_choice"
        )
    with c4:
        area_options = ["All Areas"] + sorted(listings_df["area_name"].unique().tolist())
        selected_area = st.selectbox("Area Filter (optional)", area_options, key="area_filter")

    candidate_df = listings_df if selected_area == "All Areas" else listings_df[listings_df["area_name"] == selected_area]
    try:
        matches_df = find_similar_homes(
            candidate_df,
            target_bedrooms=target_bedrooms,
            target_sqft=target_sqft,
            target_price_crore=target_price,
            top_n=5,
        )
        st.dataframe(matches_df, use_container_width=True, hide_index=True)
    except NotImplementedError as todo_err:
        st.warning(f"**Starter TODO:** {todo_err}")

elif active_view == "2. Neighborhood SQL Explorer":
    st.subheader("SQLite Joins & `HAVING`")
    min_listings = st.radio("Minimum Listings (`HAVING COUNT(*) >= ?`)", options=[1, 3, 4], index=0, horizontal=True)
    try:
        st.markdown("**Active Neighborhoods (`INNER JOIN + HAVING`):**")
        st.dataframe(query_area_summary(DB_PATH, min_listings=min_listings), use_container_width=True, hide_index=True)
        st.markdown("**Neighborhoods With ZERO Listings (`LEFT JOIN + IS NULL`):**")
        st.dataframe(query_empty_areas(DB_PATH), use_container_width=True, hide_index=True)
    except NotImplementedError as todo_err:
        st.warning(f"**Starter TODO:** {todo_err}")

elif active_view == "3. Honest EDA Charts (Task 4)":
    st.subheader("Karachi Housing Market Charts")
    sns.set_theme(style="whitegrid")

    # Bar Chart 1 — Median Price by Neighborhood (zero-based y-axis + value labels)
    median_by_area = (
        listings_df.groupby("area_name", as_index=False)["price_crore"]
        .median()
        .sort_values("price_crore", ascending=False)
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.barplot(
        data=median_by_area,
        x="area_name",
        y="price_crore",
        hue="area_name",
        palette="viridis",
        legend=False,
        ax=ax,
    )
    area_y_max = max(float(median_by_area["price_crore"].max()) * 1.2, 0.1)
    ax.set_ylim(0, area_y_max)
    ax.bar_label(ax.containers[0], fmt="%.2f Cr", padding=3, fontsize=9)
    ax.set_title("Median Home Price by Neighborhood")
    ax.set_xlabel("Neighborhood")
    ax.set_ylabel("Median Price (PKR Crore)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info(
        "**How to read:** Each bar shows the median asking price of homes in that neighborhood, "
        "with the y-axis starting at 0 so bar heights stay proportional. Taller bars mean pricier "
        "neighborhoods; medians are used instead of averages so a single typo listing cannot distort the chart."
    )

    # Bar Chart 2 — Median Price by Bedrooms (zero-based y-axis)
    median_by_bed = listings_df.groupby("bedrooms", as_index=False)["price_crore"].median()
    median_by_bed["bed_label"] = median_by_bed["bedrooms"].astype(int).astype(str) + " Bed"
    bed_order = (
        median_by_bed.sort_values("bedrooms")["bed_label"].tolist()
    )
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sns.barplot(
        data=median_by_bed,
        x="bed_label",
        y="price_crore",
        order=bed_order,
        hue="bed_label",
        palette="Blues_d",
        legend=False,
        ax=ax,
    )
    bed_y_max = max(float(median_by_bed["price_crore"].max()) * 1.2, 0.1)
    ax.set_ylim(0, bed_y_max)
    ax.bar_label(ax.containers[0], fmt="%.2f Cr", padding=3, fontsize=9)
    ax.set_title("Median Home Price by Bedrooms")
    ax.set_xlabel("Bedrooms")
    ax.set_ylabel("Median Price (PKR Crore)")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info(
        "**How to read:** Each bar shows the median price for homes with that number of bedrooms, "
        "with the y-axis starting at 0. Taller bars mean larger homes cost more; compare bars of the "
        "same height carefully because neighborhood mix can differ between bedroom counts."
    )

    # Scatter Plot 3 — Sq Ft vs Price (PKR Crore), colored by Neighborhood
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.scatterplot(
        data=listings_df,
        x="sqft",
        y="price_crore",
        hue="area_name",
        s=110,
        ax=ax,
    )
    ax.set_title("Home Size vs Price by Neighborhood")
    ax.set_xlabel("Area (Sq Ft)")
    ax.set_ylabel("Price (PKR Crore)")
    ax.legend(title="Neighborhood", loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.info(
        "**How to read:** Every dot is 1 home. Further right = bigger; higher up = pricier. "
        "Dots are colored by neighborhood so you can compare size-for-money across areas; "
        "a cluster near the top-left would mean smaller homes asking high prices."
    )

else:
    st.subheader("Raw vs Clean ETL Audit")

    if st.session_state.pop("etl_rerun_message", None) is not None:
        st.success("ETL re-ran cleanly! Tables and report refreshed with identical row counts.")

    if st.button("Re-Run Repeatable ETL Pipeline", type="primary"):
        _, fresh_report = run_housing_etl(areas_raw_df, listings_raw_df, DB_PATH)
        st.session_state["housing_report"] = fresh_report
        st.session_state["etl_rerun_message"] = "ETL re-ran cleanly!"
        st.rerun()

    st.markdown("#### Raw vs Clean Listings")
    raw_col, clean_col = st.columns(2, gap="large")
    with raw_col:
        st.markdown("**Raw Listings (`data/raw/listings_raw.csv`)**")
        st.caption(
            f"{len(listings_raw_df)} rows — original messy neighborhood names, duplicate H101, "
            "invalid prices (`-2.5`, `999.0`), and blank `year_built` cells."
        )
        st.dataframe(listings_raw_df, use_container_width=True, hide_index=True)
    with clean_col:
        st.markdown("**Clean Listings (`data/cleaned/karachi_housing.db`)**")
        st.caption(
            f"{len(listings_df)} rows — deduplicated, normalized neighborhoods joined with `zone`, "
            "invalid prices removed, and blank `year_built` kept as `NULL`."
        )
        st.dataframe(listings_df, use_container_width=True, hide_index=True)

    st.markdown("#### Data Quality Report")
    st.json(report)
