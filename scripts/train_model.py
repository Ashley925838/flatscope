"""
FlatScope Phase 3: Regression Model + SHAP Interpretability

Trains two models on HDB resale data:
  1. Linear Regression (baseline)
  2. Gradient Boosting Regressor (main model)

Produces:
  - Evaluation metrics (R², RMSE, MAE)
  - SHAP feature importance chart
  - Saved model + preprocessor for the FastAPI backend

Usage:
    cd ~/flatscope
    python scripts/train_model.py
"""

import pandas as pd
import numpy as np
import psycopg2
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import shap
import joblib
import json
import warnings
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid", font_scale=1.1)

# ─── Configuration ───────────────────────────────────────────
DB_CONFIG = {
    "dbname": "flatscope_db",
    "user": "flatscope",
    "password": "flatscope123",
    "host": "localhost",
    "port": 5432,
}

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHART_DIR = PROJECT_DIR / "analysis" / "charts"
MODEL_DIR = PROJECT_DIR / "models"
CHART_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ─── Step 1: Load & Feature Engineering ──────────────────────

def load_and_prepare() -> pd.DataFrame:
    """
    Load data from PostgreSQL and engineer features for modelling.

    Feature choices explained:
    - floor_area_sqm: bigger flat = higher price (r=0.566)
    - remaining_lease_months: lease decay effect (r=0.302)
    - lease_commence_year: proxy for building age + design era
    - storey_mid: higher floor = better view = premium
    - flat_type: categorical — size/layout category
    - town_name: categorical — location is the #1 factor in property
    - flat_model: categorical — design generation (e.g. "New Generation"
      vs "Premium Apartment" affects layout and buyer perception)
    """
    print("Loading data from PostgreSQL...")
    conn = psycopg2.connect(**DB_CONFIG)
    query = """
        SELECT r.floor_area_sqm,
               r.remaining_lease_months,
               r.lease_commence_year,
               r.storey_range,
               r.flat_type,
               r.flat_model,
               t.town_name,
               t.region,
               r.resale_price
        FROM resale_transactions r
        JOIN towns t ON r.town_id = t.town_id
    """
    df = pd.read_sql(query, conn)
    conn.close()
    print(f"  Loaded {len(df):,} rows")

    # ── Feature engineering ──

    # storey_mid: extract numeric midpoint from "04 TO 06" → 5.0
    df["storey_mid"] = df["storey_range"].apply(
        lambda s: (int(s.split(" TO ")[0]) + int(s.split(" TO ")[1])) / 2
        if " TO " in str(s) else None
    )

    # remaining_lease_years: more interpretable for SHAP
    df["remaining_lease_years"] = df["remaining_lease_months"] / 12

    # Group rare flat_models into "Other" to avoid one-hot explosion
    # Keep models with >= 1000 transactions; group the rest
    model_counts = df["flat_model"].value_counts()
    common_models = model_counts[model_counts >= 1000].index.tolist()
    df["flat_model_grouped"] = df["flat_model"].where(
        df["flat_model"].isin(common_models), "Other"
    )

    # Drop rows with nulls in feature columns
    feature_cols = [
        "floor_area_sqm", "remaining_lease_years", "lease_commence_year",
        "storey_mid", "flat_type", "flat_model_grouped", "town_name",
    ]
    before = len(df)
    df = df.dropna(subset=feature_cols + ["resale_price"])
    print(f"  After dropping nulls: {len(df):,} rows (dropped {before - len(df)})")
    print(f"  Flat model groups: {sorted(df['flat_model_grouped'].unique())}")

    return df


# ─── Step 2: Build Pipeline ─────────────────────────────────

def build_pipeline(model, numeric_features, categorical_features):
    """
    Build a sklearn Pipeline with preprocessing + model.

    Why a Pipeline?
    - Keeps preprocessing and model together (no data leakage)
    - Serializable as a single object for the API
    - Clean interface: pipeline.predict(raw_df) just works

    Preprocessing:
    - Numeric features → StandardScaler (mean=0, std=1)
      GradientBoosting doesn't strictly need scaling, but it helps
      Linear Regression and makes SHAP values comparable.
    - Categorical features → OneHotEncoder
      Converts "BISHAN" → [0,0,1,0,...,0]. handle_unknown='ignore'
      means unseen categories at prediction time get all-zeros
      (safe fallback instead of crashing).
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             categorical_features),
        ]
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model),
    ])


# ─── Step 3: Train & Evaluate ───────────────────────────────

def evaluate_model(name: str, pipeline, X_train, X_test, y_train, y_test):
    """Train, predict, and print evaluation metrics."""
    print(f"\n{'─' * 50}")
    print(f"Model: {name}")
    print(f"{'─' * 50}")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    # Metrics
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    # Cross-validation R² (more robust than single split)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5,
                                scoring="r2", n_jobs=-1)

    print(f"  Test R²:       {r2:.4f}  (explains {r2*100:.1f}% of price variance)")
    print(f"  Test RMSE:     ${rmse:,.0f}  (typical prediction error)")
    print(f"  Test MAE:      ${mae:,.0f}  (average absolute error)")
    print(f"  5-Fold CV R²:  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"  Median price:  ${y_test.median():,.0f}")
    print(f"  MAE/Median:    {mae/y_test.median()*100:.1f}%  (error as % of typical price)")

    return y_pred, {"r2": r2, "rmse": rmse, "mae": mae,
                    "cv_r2_mean": cv_scores.mean(), "cv_r2_std": cv_scores.std()}


# ─── Step 4: SHAP Analysis ──────────────────────────────────

def shap_analysis(pipeline, X_train, X_test, feature_names):
    """
    SHAP (SHapley Additive exPlanations) tells us HOW MUCH each
    feature pushed the prediction up or down for each individual
    transaction.

    Why SHAP over basic feature_importances_?
    - feature_importances_ only tells you which features matter overall
    - SHAP tells you the DIRECTION and MAGNITUDE for each prediction
    - This is what powers our "explanation" in the API response:
      "Your predicted price is $520K. Town=Bishan added +$80K,
       remaining lease of 55 years reduced it by -$30K..."
    """
    print("\n\n📊 SHAP Feature Importance Analysis")
    print("(This may take a minute for 233K rows...)")

    # Get the trained model from the pipeline
    model = pipeline.named_steps["model"]
    preprocessor = pipeline.named_steps["preprocessor"]

    # Transform features through the preprocessor
    X_train_transformed = preprocessor.transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    # Get feature names after one-hot encoding
    ohe = preprocessor.named_transformers_["cat"]
    cat_feature_names = ohe.get_feature_names_out().tolist()
    num_feature_names = list(pipeline.named_steps["preprocessor"]
                             .transformers_[0][2])  # numeric col names
    all_feature_names = num_feature_names + cat_feature_names

    # Use a sample for SHAP (full dataset is too slow)
    sample_size = min(2000, len(X_test_transformed))
    np.random.seed(42)
    sample_idx = np.random.choice(len(X_test_transformed), sample_size, replace=False)
    X_sample = X_test_transformed[sample_idx]

    # TreeExplainer is fast for tree-based models
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    # ── Chart 7: SHAP Summary (bar) ──
    # Shows mean absolute SHAP value per feature = overall importance
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    # Group one-hot encoded features back to original categories
    # e.g. sum all "town_name_XXX" SHAP values into "town_name"
    grouped_importance = {}
    for fname, importance in zip(all_feature_names, mean_abs_shap):
        # Find the base feature name (before the one-hot suffix)
        base = fname
        for cat_col in ["flat_type", "flat_model_grouped", "town_name"]:
            if fname.startswith(cat_col + "_"):
                base = cat_col
                break
        grouped_importance[base] = grouped_importance.get(base, 0) + importance

    # Sort and plot
    sorted_features = sorted(grouped_importance.items(), key=lambda x: x[1], reverse=True)
    feat_names = [f[0] for f in sorted_features]
    feat_values = [f[1] for f in sorted_features]

    # Rename for display
    display_map = {
        "floor_area_sqm": "Floor Area (sqm)",
        "remaining_lease_years": "Remaining Lease (years)",
        "lease_commence_year": "Lease Start Year",
        "storey_mid": "Storey Level",
        "flat_type": "Flat Type",
        "flat_model_grouped": "Flat Model",
        "town_name": "Town / Location",
    }

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("Set2", len(feat_names))
    y_pos = range(len(feat_names) - 1, -1, -1)
    bars = ax.barh(y_pos, feat_values, color=colors, edgecolor="white", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([display_map.get(n, n) for n in feat_names])
    ax.set_xlabel("Mean |SHAP value| (impact on predicted price, SGD)")
    ax.set_title("Feature Importance: What Drives HDB Resale Prices?",
                 fontsize=14, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"${x:,.0f}"))

    fig.tight_layout()
    chart_path = CHART_DIR / "07_shap_importance.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {chart_path}")

    # Print ranked importance
    print("\n  Feature importance ranking (mean |SHAP|):")
    for name, val in sorted_features:
        display = display_map.get(name, name)
        print(f"    {display:<28} ${val:>8,.0f}")

    # ── Chart 8: SHAP Beeswarm (detailed view) ──
    # Shows distribution of SHAP values per feature
    fig2, ax2 = plt.subplots(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, feature_names=all_feature_names,
                      show=False, max_display=20)
    plt.title("SHAP Value Distribution (Top 20 Features)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    chart_path2 = CHART_DIR / "08_shap_beeswarm.png"
    plt.savefig(chart_path2, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {chart_path2}")

    return explainer, all_feature_names


# ─── Step 5: Prediction Demo ────────────────────────────────

def prediction_demo(pipeline, explainer, preprocessor, feature_names):
    """
    Demonstrate the prediction + explanation flow that the API will use.
    This is exactly what happens when a user submits the form on the frontend.
    """
    print("\n\n" + "=" * 60)
    print("PREDICTION DEMO (simulates API request)")
    print("=" * 60)

    # Example: a 4-room flat in Ang Mo Kio, mid-floor, ~70 years lease left
    sample_input = pd.DataFrame([{
        "floor_area_sqm": 92.0,
        "remaining_lease_years": 70.0,
        "lease_commence_year": 1985,
        "storey_mid": 8.0,
        "flat_type": "4 ROOM",
        "flat_model_grouped": "Model A",
        "town_name": "ANG MO KIO",
    }])

    predicted_price = pipeline.predict(sample_input)[0]
    print(f"\n  Input: 4-Room, Ang Mo Kio, 92sqm, storey 7-9, lease from 1985")
    print(f"  Predicted price: ${predicted_price:,.0f}")

    # SHAP explanation for this prediction
    model = pipeline.named_steps["model"]
    X_transformed = preprocessor.transform(sample_input)
    shap_vals = explainer.shap_values(X_transformed)[0]

    # Map SHAP values to feature names and group
    feature_effects = {}
    for fname, sv in zip(feature_names, shap_vals):
        base = fname
        for cat_col in ["flat_type", "flat_model_grouped", "town_name"]:
            if fname.startswith(cat_col + "_"):
                base = cat_col
                break
        feature_effects[base] = feature_effects.get(base, 0) + sv

    display_map = {
        "floor_area_sqm": "Floor Area",
        "remaining_lease_years": "Remaining Lease",
        "lease_commence_year": "Lease Start Year",
        "storey_mid": "Storey Level",
        "flat_type": "Flat Type",
        "flat_model_grouped": "Flat Model",
        "town_name": "Town",
    }

    print(f"\n  Price breakdown (SHAP explanation):")
    print(f"  {'Factor':<22} {'Effect':>12}")
    print(f"  {'─' * 36}")
    sorted_effects = sorted(feature_effects.items(), key=lambda x: abs(x[1]), reverse=True)
    for fname, effect in sorted_effects:
        display = display_map.get(fname, fname)
        sign = "+" if effect >= 0 else ""
        print(f"  {display:<22} {sign}${effect:>10,.0f}")
    print(f"  {'─' * 36}")
    base_value = float(explainer.expected_value)
    print(f"  {'Base (avg price)':<22} ${base_value:>10,.0f}")
    print(f"  {'Predicted total':<22} ${predicted_price:>10,.0f}")


# ─── Step 6: Save Model ─────────────────────────────────────

def save_model(pipeline, feature_names, metrics, df):
    """
    Save the trained model + metadata for the FastAPI backend.

    Saves:
    - pipeline.joblib: the full sklearn Pipeline (preprocessor + model)
    - model_metadata.json: feature info, metrics, valid categories
      (the API needs to know what values are acceptable for each field)
    """
    # Save pipeline
    pipeline_path = MODEL_DIR / "pipeline.joblib"
    joblib.dump(pipeline, pipeline_path)
    print(f"\n  Saved model pipeline: {pipeline_path}")

    # Save metadata (for API validation + frontend dropdowns)
    metadata = {
        "model_type": "GradientBoostingRegressor",
        "n_training_rows": len(df),
        "metrics": {k: round(v, 4) if isinstance(v, float) else v
                    for k, v in metrics.items()},
        "features": {
            "numeric": ["floor_area_sqm", "remaining_lease_years",
                        "lease_commence_year", "storey_mid"],
            "categorical": ["flat_type", "flat_model_grouped", "town_name"],
        },
        "valid_values": {
            "flat_type": sorted(df["flat_type"].unique().tolist()),
            "flat_model_grouped": sorted(df["flat_model_grouped"].unique().tolist()),
            "town_name": sorted(df["town_name"].unique().tolist()),
            "storey_range_options": [
                "01 TO 03", "04 TO 06", "07 TO 09", "10 TO 12",
                "13 TO 15", "16 TO 18", "19 TO 21", "22 TO 24",
                "25 TO 27", "28 TO 30", "31 TO 33", "34 TO 36",
                "37 TO 39", "40 TO 42", "43 TO 45", "46 TO 48",
                "49 TO 51",
            ],
        },
        "value_ranges": {
            "floor_area_sqm": {
                "min": float(df["floor_area_sqm"].min()),
                "max": float(df["floor_area_sqm"].max()),
            },
            "remaining_lease_years": {
                "min": round(float(df["remaining_lease_years"].min()), 1),
                "max": round(float(df["remaining_lease_years"].max()), 1),
            },
            "lease_commence_year": {
                "min": int(df["lease_commence_year"].min()),
                "max": int(df["lease_commence_year"].max()),
            },
        },
    }

    metadata_path = MODEL_DIR / "model_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Saved metadata: {metadata_path}")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("FlatScope Phase 3: Model Training")
    print("=" * 60)

    # ── Load & prepare ──
    df = load_and_prepare()

    # ── Define features ──
    numeric_features = [
        "floor_area_sqm",
        "remaining_lease_years",
        "lease_commence_year",
        "storey_mid",
    ]
    categorical_features = [
        "flat_type",
        "flat_model_grouped",
        "town_name",
    ]
    target = "resale_price"

    X = df[numeric_features + categorical_features]
    y = df[target]

    # 80/20 train-test split with random_state for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n  Train: {len(X_train):,} rows")
    print(f"  Test:  {len(X_test):,} rows")

    # ── Model 1: Linear Regression (baseline) ──
    lr_pipeline = build_pipeline(
        LinearRegression(), numeric_features, categorical_features
    )
    _, lr_metrics = evaluate_model(
        "Linear Regression (baseline)", lr_pipeline,
        X_train, X_test, y_train, y_test
    )

    # ── Model 2: Gradient Boosting (main model) ──
    # Hyperparameters chosen for good balance of speed and accuracy.
    # In a real project you'd tune these with GridSearchCV, but for
    # portfolio purposes these defaults work well on housing data.
    gb_pipeline = build_pipeline(
        GradientBoostingRegressor(
            n_estimators=500,       # number of boosting rounds
            max_depth=6,            # tree complexity
            learning_rate=0.05,     # shrinkage (smaller = more robust)
            subsample=0.8,          # row sampling per tree
            min_samples_leaf=20,    # minimum samples in a leaf
            random_state=42,
        ),
        numeric_features, categorical_features,
    )
    _, gb_metrics = evaluate_model(
        "Gradient Boosting (main model)", gb_pipeline,
        X_train, X_test, y_train, y_test
    )

    # ── Chart: Actual vs Predicted scatter ──
    y_pred_gb = gb_pipeline.predict(X_test)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred_gb, alpha=0.05, s=5, color=sns.color_palette("Set2")[0])
    max_price = max(y_test.max(), y_pred_gb.max())
    ax.plot([0, max_price], [0, max_price], "r--", linewidth=1, label="Perfect prediction")
    ax.set_xlabel("Actual Price (SGD)")
    ax.set_ylabel("Predicted Price (SGD)")
    ax.set_title(f"Actual vs Predicted (R² = {gb_metrics['r2']:.3f})",
                 fontsize=14, fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K"))
    ax.set_aspect("equal")
    ax.legend()
    fig.tight_layout()
    chart_path = CHART_DIR / "09_actual_vs_predicted.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n  Saved: {chart_path}")

    # ── SHAP analysis ──
    preprocessor = gb_pipeline.named_steps["preprocessor"]
    explainer, feature_names = shap_analysis(
        gb_pipeline, X_train, X_test, None
    )

    # ── Prediction demo ──
    prediction_demo(gb_pipeline, explainer, preprocessor, feature_names)

    # ── Save model ──
    print("\n\nSaving model artifacts...")
    save_model(gb_pipeline, feature_names, gb_metrics, df)

    # ── Final summary ──
    print("\n\n" + "=" * 60)
    print("Phase 3 Complete!")
    print("=" * 60)
    print(f"  Baseline (LR):   R² = {lr_metrics['r2']:.4f}, MAE = ${lr_metrics['mae']:,.0f}")
    print(f"  Main (GB):       R² = {gb_metrics['r2']:.4f}, MAE = ${gb_metrics['mae']:,.0f}")
    print(f"  Improvement:     +{(gb_metrics['r2'] - lr_metrics['r2'])*100:.1f} percentage points R²")
    print(f"\n  Model saved to: {MODEL_DIR}")
    print(f"  Charts saved to: {CHART_DIR}")
    print(f"\n  Next step: FastAPI backend (Phase 4)")


if __name__ == "__main__":
    main()
