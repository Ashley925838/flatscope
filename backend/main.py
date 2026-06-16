"""
FlatScope API: FastAPI backend for HDB resale price prediction & analytics.

Endpoints:
    POST /api/predict       → predicted price + SHAP explanation
    GET  /api/metadata      → valid dropdown values for the frontend
    GET  /api/stats/overview   → market summary stats
    GET  /api/stats/trends     → monthly price trend data
    GET  /api/stats/towns      → town-level comparison data
    GET  /api/stats/lease-decay → remaining lease vs price data
    GET  /api/stats/million    → million-dollar flat trend

Usage:
    cd ~/flatscope/backend
    uvicorn main:app --reload --port 8000
"""

import json
import numpy as np
import pandas as pd
import psycopg2
import shap
import joblib
from pathlib import Path
from contextlib import contextmanager
from datetime import date

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ─── Configuration ───────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"

DB_CONFIG = {
    "dbname": "flatscope_db",
    "user": "flatscope",
    "password": "flatscope123",
    "host": "localhost",
    "port": 5432,
}

# ─── App Setup ───────────────────────────────────────────────
app = FastAPI(
    title="FlatScope API",
    description="HDB Resale Flat Price Prediction & Analytics",
    version="1.0.0",
)

# CORS: allow React dev server (port 5173 for Vite, 3000 for CRA)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Load Model on Startup ──────────────────────────────────

pipeline = joblib.load(MODEL_DIR / "pipeline.joblib")
with open(MODEL_DIR / "model_metadata.json") as f:
    metadata = json.load(f)

# Create SHAP explainer from the trained model
gb_model = pipeline.named_steps["model"]
explainer = shap.TreeExplainer(gb_model)

# Pre-compute feature names (after one-hot encoding)
preprocessor = pipeline.named_steps["preprocessor"]
ohe = preprocessor.named_transformers_["cat"]
cat_feature_names = ohe.get_feature_names_out().tolist()
num_feature_names = list(preprocessor.transformers_[0][2])
all_feature_names = num_feature_names + cat_feature_names

print(f"Model loaded: {metadata['model_type']}")
print(f"  R² = {metadata['metrics']['r2']}, MAE = ${metadata['metrics']['mae']:,.0f}")
print(f"  Features: {len(all_feature_names)} (after encoding)")


# ─── Database Helper ─────────────────────────────────────────

@contextmanager
def get_db():
    """Context manager for database connections."""
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        yield conn
    finally:
        conn.close()


def query_to_dicts(sql: str, params=None) -> list[dict]:
    """Run a SQL query and return results as list of dicts."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(sql, params or ())
        columns = [desc[0] for desc in cur.description]
        rows = cur.fetchall()
        cur.close()
    return [dict(zip(columns, row)) for row in rows]


# ─── Request / Response Models ───────────────────────────────

class PredictRequest(BaseModel):
    """
    Input for price prediction.
    The frontend form collects these fields.
    """
    town: str = Field(..., example="ANG MO KIO")
    flat_type: str = Field(..., example="4 ROOM")
    floor_area_sqm: float = Field(..., ge=20, le=300, example=92.0)
    storey_range: str = Field(..., example="07 TO 09")
    flat_model: str = Field(..., example="Model A")
    lease_commence_year: int = Field(..., ge=1960, le=2030, example=1985)


class FeatureEffect(BaseModel):
    feature: str
    display_name: str
    effect: float
    direction: str  # "positive" or "negative"


class PredictResponse(BaseModel):
    predicted_price: int
    base_price: int  # average price (SHAP expected value)
    explanation: list[FeatureEffect]
    input_summary: str


# ─── POST /api/predict ───────────────────────────────────────

@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """
    Predict HDB resale price with SHAP explanation.

    Flow:
    1. Validate inputs against known categories
    2. Compute derived features (storey_mid, remaining_lease)
    3. Run through sklearn pipeline (preprocess + predict)
    4. Compute SHAP values for this specific prediction
    5. Group SHAP values by original feature (undo one-hot)
    6. Return predicted price + human-readable explanation
    """
    # Validate categorical inputs
    valid = metadata["valid_values"]
    if req.town not in valid["town_name"]:
        raise HTTPException(400, f"Unknown town: {req.town}. Valid: {valid['town_name']}")
    if req.flat_type not in valid["flat_type"]:
        raise HTTPException(400, f"Unknown flat type: {req.flat_type}. Valid: {valid['flat_type']}")

    # Map flat_model to grouped version (same as training)
    flat_model_grouped = req.flat_model if req.flat_model in valid["flat_model_grouped"] else "Other"

    # Compute derived features
    # storey_mid: "07 TO 09" → 8.0
    try:
        parts = req.storey_range.split(" TO ")
        storey_mid = (int(parts[0]) + int(parts[1])) / 2
    except (ValueError, IndexError):
        raise HTTPException(400, f"Invalid storey_range format: {req.storey_range}")

    # remaining_lease: HDB leases are 99 years
    current_year = date.today().year
    remaining_lease_years = 99 - (current_year - req.lease_commence_year)
    remaining_lease_years = max(0, min(99, remaining_lease_years))

    # Build input DataFrame (must match training feature names exactly)
    input_df = pd.DataFrame([{
        "floor_area_sqm": req.floor_area_sqm,
        "remaining_lease_years": remaining_lease_years,
        "lease_commence_year": req.lease_commence_year,
        "storey_mid": storey_mid,
        "flat_type": req.flat_type,
        "flat_model_grouped": flat_model_grouped,
        "town_name": req.town,
    }])

    # Predict
    predicted_price = int(pipeline.predict(input_df)[0])

    # SHAP explanation
    X_transformed = preprocessor.transform(input_df)
    shap_values = explainer.shap_values(X_transformed)[0]
    base_price = int(float(explainer.expected_value))

    # Group SHAP values by original feature
    display_map = {
        "floor_area_sqm": "Floor Area",
        "remaining_lease_years": "Remaining Lease",
        "lease_commence_year": "Building Age",
        "storey_mid": "Storey Level",
        "flat_type": "Flat Type",
        "flat_model_grouped": "Flat Model",
        "town_name": "Location",
    }

    grouped = {}
    for fname, sv in zip(all_feature_names, shap_values):
        base = fname
        for cat_col in ["flat_type", "flat_model_grouped", "town_name"]:
            if fname.startswith(cat_col + "_"):
                base = cat_col
                break
        grouped[base] = grouped.get(base, 0) + float(sv)

    explanation = []
    for feat, effect in sorted(grouped.items(), key=lambda x: abs(x[1]), reverse=True):
        explanation.append(FeatureEffect(
            feature=feat,
            display_name=display_map.get(feat, feat),
            effect=round(effect),
            direction="positive" if effect >= 0 else "negative",
        ))

    # Human-readable summary
    input_summary = (
        f"{req.flat_type} in {req.town.title()}, "
        f"{req.floor_area_sqm}sqm, storey {req.storey_range}, "
        f"lease from {req.lease_commence_year} "
        f"({remaining_lease_years:.0f} years remaining)"
    )

    return PredictResponse(
        predicted_price=predicted_price,
        base_price=base_price,
        explanation=explanation,
        input_summary=input_summary,
    )


# ─── GET /api/metadata ───────────────────────────────────────

@app.get("/api/metadata")
def get_metadata():
    """
    Return valid values for frontend dropdowns and input validation.
    Loaded from model_metadata.json (generated during training).
    """
    return {
        "towns": metadata["valid_values"]["town_name"],
        "flat_types": metadata["valid_values"]["flat_type"],
        "flat_models": metadata["valid_values"]["flat_model_grouped"],
        "storey_ranges": metadata["valid_values"]["storey_range_options"],
        "value_ranges": metadata["value_ranges"],
        "model_metrics": metadata["metrics"],
    }


# ─── GET /api/stats/overview ─────────────────────────────────

@app.get("/api/stats/overview")
def stats_overview():
    """Market overview statistics."""
    rows = query_to_dicts("""
        SELECT COUNT(*) AS total_transactions,
               ROUND(AVG(resale_price)) AS avg_price,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY resale_price)::INTEGER
                   AS median_price,
               MIN(resale_price) AS min_price,
               MAX(resale_price) AS max_price,
               MIN(month) AS date_from,
               MAX(month) AS date_to,
               COUNT(*) FILTER (WHERE resale_price >= 1000000) AS million_dollar_count
        FROM resale_transactions
    """)
    result = rows[0]
    # Convert date objects to strings
    result["date_from"] = str(result["date_from"])
    result["date_to"] = str(result["date_to"])
    return result


# ─── GET /api/stats/trends ───────────────────────────────────

@app.get("/api/stats/trends")
def stats_trends(period: str = "monthly"):
    """
    Price trends over time.
    Query param: period = 'monthly' or 'quarterly'
    """
    if period == "quarterly":
        date_expr = "DATE_TRUNC('quarter', month)"
    else:
        date_expr = "month"

    return query_to_dicts(f"""
        SELECT {date_expr} AS period,
               COUNT(*) AS txn_count,
               ROUND(AVG(resale_price)) AS avg_price,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY resale_price)::INTEGER
                   AS median_price,
               ROUND(AVG(price_per_sqm)) AS avg_psm
        FROM resale_transactions
        GROUP BY {date_expr}
        ORDER BY period
    """)


# ─── GET /api/stats/towns ────────────────────────────────────

@app.get("/api/stats/towns")
def stats_towns():
    """Town-level comparison with region grouping."""
    return query_to_dicts("""
        SELECT t.town_name,
               t.region,
               COUNT(*) AS txn_count,
               ROUND(AVG(r.resale_price)) AS avg_price,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY r.resale_price)::INTEGER
                   AS median_price,
               ROUND(AVG(r.price_per_sqm)) AS avg_psm
        FROM resale_transactions r
        JOIN towns t ON r.town_id = t.town_id
        GROUP BY t.town_name, t.region
        ORDER BY avg_psm DESC
    """)


# ─── GET /api/stats/lease-decay ──────────────────────────────

@app.get("/api/stats/lease-decay")
def stats_lease_decay():
    """
    Remaining lease vs price per sqm (for 4-ROOM flats).
    Binned into 5-year brackets for clear visualization.
    """
    return query_to_dicts("""
        WITH binned AS (
            SELECT FLOOR(remaining_lease_months / 60) * 5 AS lease_bin_start,
                   price_per_sqm
            FROM resale_transactions
            WHERE flat_type = '4 ROOM'
              AND remaining_lease_months IS NOT NULL
        )
        SELECT lease_bin_start || '-' || (lease_bin_start + 5) AS lease_bin,
               lease_bin_start,
               COUNT(*) AS count,
               ROUND(AVG(price_per_sqm)) AS avg_psm,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_per_sqm)::INTEGER
                   AS median_psm
        FROM binned
        GROUP BY lease_bin_start
        HAVING COUNT(*) >= 50
        ORDER BY lease_bin_start
    """)


# ─── GET /api/stats/million ──────────────────────────────────

@app.get("/api/stats/million")
def stats_million():
    """Million-dollar flat trend by year."""
    return query_to_dicts("""
        SELECT EXTRACT(YEAR FROM month)::INTEGER AS year,
               COUNT(*) AS total,
               COUNT(*) FILTER (WHERE resale_price >= 1000000) AS million_count,
               ROUND(
                   COUNT(*) FILTER (WHERE resale_price >= 1000000)::NUMERIC
                   / COUNT(*) * 100, 1
               ) AS million_pct
        FROM resale_transactions
        GROUP BY EXTRACT(YEAR FROM month)
        ORDER BY year
    """)


# ─── Health Check ────────────────────────────────────────────

@app.get("/api/health")
def health():
    """Health check for monitoring / deployment verification."""
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None,
        "model_r2": metadata["metrics"]["r2"],
    }
