"""
FlatScope ETL: Download, clean, and load HDB resale data into PostgreSQL.

Prerequisites:
    1. PostgreSQL running with flatscope_db created
    2. schema.sql already executed (tables + indexes exist)
    3. pip install pandas psycopg2-binary requests

Usage:
    cd ~/flatscope
    python scripts/load_data.py
"""

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
import requests
import re
import sys
import os
from pathlib import Path

# ─── Configuration ───────────────────────────────────────────
DB_CONFIG = {
    "dbname": "flatscope_db",
    "user": "flatscope",
    "password": "flatscope123",
    "host": "localhost",
    "port": 5432,
}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CSV_FILENAME = "ResaleflatpricesbasedonregistrationdatefromJan2017onwards.csv"
CSV_PATH = DATA_DIR / CSV_FILENAME

# data.gov.sg API (fallback if CSV not downloaded manually)
DATASET_ID = "d_8b84c4ee58e3cfc0ece0d773c8ca6abc"
DOWNLOAD_URL = f"https://data.gov.sg/api/action/datastore_search?resource_id={DATASET_ID}"

BATCH_SIZE = 5000


# ─── Helper functions ────────────────────────────────────────

def parse_remaining_lease(lease_str) -> int | None:
    """
    Convert remaining lease text to total months.

    Examples:
        '61 years 04 months' → 736
        '94 years'           → 1128
        '55 years 01 month'  → 661
    """
    if pd.isna(lease_str) or not str(lease_str).strip():
        return None
    text = str(lease_str)
    years = 0
    months = 0
    y_match = re.search(r"(\d+)\s+year", text)
    m_match = re.search(r"(\d+)\s+month", text)
    if y_match:
        years = int(y_match.group(1))
    if m_match:
        months = int(m_match.group(1))
    return years * 12 + months


def download_via_api() -> pd.DataFrame:
    """
    Download data from data.gov.sg API with pagination.
    Used as fallback if manual CSV download is not available.
    """
    print("Downloading from data.gov.sg API (this may take a minute)...")
    all_records = []
    offset = 0
    limit = 50000  # max per request

    while True:
        url = f"{DOWNLOAD_URL}&limit={limit}&offset={offset}"
        print(f"  Fetching offset {offset}...")
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        records = data.get("result", {}).get("records", [])
        if not records:
            break
        all_records.extend(records)
        offset += limit

        total = data.get("result", {}).get("total", 0)
        print(f"  Got {len(all_records):,} / {total:,} records")
        if len(all_records) >= total:
            break

    df = pd.DataFrame(all_records)
    # Save CSV locally for future runs
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    print(f"  Saved to {CSV_PATH}")
    return df


# ─── Main ETL ────────────────────────────────────────────────

def main():
    # ── Step 1: Load raw data ──
    if CSV_PATH.exists():
        print(f"Reading CSV from {CSV_PATH}...")
        df = pd.read_csv(CSV_PATH)
    else:
        print(f"CSV not found at {CSV_PATH}")
        print("Attempting API download...")
        df = download_via_api()

    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")
    print(f"Columns: {list(df.columns)}")
    print()

    # ── Step 2: Clean & transform ──
    print("Cleaning data...")

    # Standardize column names (API returns different casing sometimes)
    df.columns = df.columns.str.strip().str.lower()

    # month: "2024-07" → date 2024-07-01
    df["month_date"] = pd.to_datetime(df["month"].astype(str) + "-01")

    # remaining_lease: "61 years 04 months" → 736
    df["remaining_lease_months"] = df["remaining_lease"].apply(parse_remaining_lease)

    # Numeric conversions
    df["floor_area_sqm"] = pd.to_numeric(df["floor_area_sqm"], errors="coerce")
    df["resale_price"] = pd.to_numeric(df["resale_price"], errors="coerce")
    df["lease_commence_year"] = pd.to_numeric(
        df["lease_commence_date"], errors="coerce"
    )

    # town: uppercase + strip (defensive)
    df["town"] = df["town"].str.strip().str.upper()

    # Drop rows with critical nulls
    critical_cols = [
        "month_date", "town", "flat_type", "floor_area_sqm",
        "resale_price", "remaining_lease_months", "lease_commence_year",
    ]
    before = len(df)
    df = df.dropna(subset=critical_cols)
    dropped = before - len(df)
    if dropped > 0:
        print(f"  Dropped {dropped} rows with null values in critical columns")

    # Final type enforcement
    df["resale_price"] = df["resale_price"].astype(int)
    df["lease_commence_year"] = df["lease_commence_year"].astype(int)
    df["remaining_lease_months"] = df["remaining_lease_months"].astype(int)

    # Summary stats
    print(f"  Clean rows: {len(df):,}")
    print(f"  Date range: {df['month_date'].min().date()} to {df['month_date'].max().date()}")
    print(f"  Towns: {df['town'].nunique()} unique")
    print(f"  Price range: ${df['resale_price'].min():,} – ${df['resale_price'].max():,}")
    print(f"  Flat types: {sorted(df['flat_type'].unique())}")
    print()

    # ── Step 3: Connect to PostgreSQL ──
    print("Connecting to PostgreSQL...")
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()

    # Get town_id mapping from dimension table
    cur.execute("SELECT town_id, town_name FROM towns")
    town_map = {name: tid for tid, name in cur.fetchall()}

    # Handle any towns in the data that aren't in our dimension table
    data_towns = set(df["town"].unique())
    known_towns = set(town_map.keys())
    unknown = data_towns - known_towns
    if unknown:
        print(f"  WARNING: Unknown towns found: {unknown}")
        print("  Adding to towns table with region='Unknown'...")
        for town_name in sorted(unknown):
            cur.execute(
                "INSERT INTO towns (town_name, region) VALUES (%s, %s) RETURNING town_id",
                (town_name, "Unknown"),
            )
            town_map[town_name] = cur.fetchone()[0]
        conn.commit()

    # Map town names → town_id
    df["town_id"] = df["town"].map(town_map)

    # ── Step 4: Batch insert ──
    # Clear existing data (safe for re-runs)
    cur.execute("TRUNCATE resale_transactions RESTART IDENTITY")
    conn.commit()

    print(f"Inserting {len(df):,} rows (batch size {BATCH_SIZE})...")

    insert_sql = """
        INSERT INTO resale_transactions
            (month, town_id, flat_type, block, street_name,
             storey_range, floor_area_sqm, flat_model,
             lease_commence_year, remaining_lease_months, resale_price)
        VALUES %s
    """

    # Build row tuples in the correct column order
    insert_cols = [
        "month_date", "town_id", "flat_type", "block", "street_name",
        "storey_range", "floor_area_sqm", "flat_model",
        "lease_commence_year", "remaining_lease_months", "resale_price",
    ]
    rows = [tuple(row) for row in df[insert_cols].values]

    total_inserted = 0
    for i in range(0, len(rows), BATCH_SIZE):
        batch = rows[i : i + BATCH_SIZE]
        execute_values(cur, insert_sql, batch)
        total_inserted += len(batch)
        pct = total_inserted / len(rows) * 100
        print(f"  {total_inserted:>8,} / {len(rows):,}  ({pct:.0f}%)")

    conn.commit()

    # ── Step 5: Verify ──
    print("\n── Verification ──")

    cur.execute("SELECT COUNT(*) FROM resale_transactions")
    count = cur.fetchone()[0]
    print(f"Total rows in resale_transactions: {count:,}")

    cur.execute("SELECT COUNT(*) FROM towns")
    town_count = cur.fetchone()[0]
    print(f"Total towns: {town_count}")

    # Sanity check: average price by region (uses our JOIN!)
    cur.execute("""
        SELECT t.region,
               COUNT(*)              AS txn_count,
               ROUND(AVG(r.resale_price))   AS avg_price,
               ROUND(AVG(r.price_per_sqm))  AS avg_psm
        FROM resale_transactions r
        JOIN towns t ON r.town_id = t.town_id
        GROUP BY t.region
        ORDER BY avg_price DESC
    """)

    print(f"\n{'Region':<12} {'Transactions':>13} {'Avg Price':>12} {'Avg $/sqm':>11}")
    print("─" * 50)
    for region, txn_count, avg_price, avg_psm in cur.fetchall():
        print(f"{region:<12} {txn_count:>13,} ${avg_price:>10,} ${avg_psm:>9,}")

    # Top 5 most expensive transactions
    cur.execute("""
        SELECT r.month, t.town_name, r.flat_type, r.floor_area_sqm,
               r.resale_price, r.storey_range
        FROM resale_transactions r
        JOIN towns t ON r.town_id = t.town_id
        ORDER BY r.resale_price DESC
        LIMIT 5
    """)

    print(f"\nTop 5 most expensive transactions:")
    print(f"{'Month':<12} {'Town':<18} {'Type':<12} {'Area':>6} {'Price':>12} {'Storey'}")
    print("─" * 75)
    for month, town, ftype, area, price, storey in cur.fetchall():
        print(f"{str(month)[:10]:<12} {town:<18} {ftype:<12} {area:>5.0f}m² ${price:>10,} {storey}")

    cur.close()
    conn.close()
    print("\n✅ ETL complete. Database is ready for analysis.")


if __name__ == "__main__":
    main()
