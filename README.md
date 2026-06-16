# FlatScope — Singapore HDB Resale Price Analytics & Prediction

A full-stack data analytics product that analyses 233,000+ HDB resale flat transactions (2017–2026), predicts prices using machine learning, and explains predictions through interactive visualisations.

**Live features:** price prediction with SHAP explanations · market trend dashboard · town affordability comparison · lease-decay analysis · million-dollar flat tracker

![FlatScope Dashboard](analysis/charts/screenshot_dashboard.png)

---

## Why This Project

Singapore's HDB resale market is one of the most data-rich housing markets in the world, with every transaction recorded by the government. FlatScope goes beyond exploratory analysis by shipping a deployed product: a user enters flat attributes → the API returns a predicted price with a human-readable explanation of what raised or lowered it.

Key analytical insights:
- **Lease decay is real but moderate:** 40 years of lease difference accounts for only ~10% price decay per sqm — building age and location matter more
- **Million-dollar flats exploded:** from 0.2% of transactions in 2017 to 7.2% in 2026
- **The affordability gap is widening:** the price difference between the top 5 and bottom 5 towns grew by $302/sqm (2017→2025)

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Database | PostgreSQL 17 | Star schema (towns dimension + transactions fact table), window functions, CTEs |
| Data & ML | pandas, scikit-learn, SHAP | Cleaning, EDA, Gradient Boosting regression (R²=0.95), feature interpretability |
| Backend | FastAPI | REST API with `/predict` (SHAP explanations) and `/stats` endpoints |
| Frontend | React + Recharts | Interactive dashboard with price predictor form |
| CI | pytest + GitHub Actions | Automated testing on push |

## Architecture

```
Browser (React)  →  FastAPI Backend  →  PostgreSQL
                         ↓
                  sklearn Pipeline
                  (GradientBoosting)
                         ↓
                  SHAP TreeExplainer
                         ↓
                  Predicted price +
                  feature explanations
```

## Model Performance

| Model | R² | RMSE | MAE | MAE / Median |
|-------|-----|------|-----|-------------|
| Linear Regression (baseline) | 0.865 | $69,733 | $53,252 | 10.7% |
| **Gradient Boosting (main)** | **0.953** | **$40,959** | **$30,212** | **6.0%** |

SHAP feature importance ranking:
1. **Lease Start Year** ($115K avg impact) — encodes building age, design era, and neighbourhood maturity
2. **Town / Location** ($94K) — Central region commands 40%+ premium over North
3. **Floor Area** ($87K) — larger units cost more, but price/sqm varies
4. **Remaining Lease** ($75K) — moderate effect; accelerates below 60 years
5. **Storey Level** ($20K) — higher floors = better view = premium
6. **Flat Type** ($18K) — 4-Room dominates market (42% of transactions)
7. **Flat Model** ($10K) — Premium Apartment vs Standard affects layout perception

## Getting Started

### Prerequisites
- Python 3.11+, Node.js 18+, PostgreSQL 17 (Mac: `brew install postgresql@17`)

### Setup

```bash
# Clone
git clone https://github.com/Ashley925838/flatscope.git
cd flatscope

# Database
psql postgres -c "CREATE USER flatscope WITH PASSWORD 'flatscope123';"
psql postgres -c "CREATE DATABASE flatscope_db OWNER flatscope;"
psql -U flatscope -d flatscope_db -f sql/schema.sql

# Download data (22MB CSV from data.gov.sg)
# Save to data/ResaleflatpricesbasedonregistrationdatefromJan2017onwards.csv
# Source: https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view

# Load data + train model
pip install pandas psycopg2-binary scikit-learn shap joblib matplotlib seaborn scipy
python scripts/load_data.py      # ETL: CSV → PostgreSQL (233K rows)
python scripts/eda.py            # EDA: generates 8 charts in analysis/charts/
python scripts/train_model.py    # Train model + save to models/

# Backend
pip install fastapi uvicorn
cd backend && uvicorn main:app --reload --port 8000

# Frontend (new terminal)
cd frontend && npm install && npm run dev
# Open http://localhost:5173
```

## Data Source

[HDB Resale Flat Prices](https://data.gov.sg/datasets/d_8b84c4ee58e3cfc0ece0d773c8ca6abc/view) — Housing & Development Board, data.gov.sg. Open Data Licence (free for personal and commercial use).

## Project Structure

```
flatscope/
├── sql/schema.sql              # PostgreSQL DDL (star schema)
├── scripts/
│   ├── load_data.py            # ETL pipeline (CSV → PostgreSQL)
│   ├── eda.py                  # EDA + statistical analysis + SQL showcase
│   └── train_model.py          # Model training + SHAP + model export
├── models/
│   ├── pipeline.joblib         # Trained sklearn pipeline
│   └── model_metadata.json     # Feature info + metrics for API
├── analysis/charts/            # Generated EDA charts (PNG)
├── backend/main.py             # FastAPI application
└── frontend/src/               # React application
    ├── App.jsx                 # Main layout with tab navigation
    ├── components/
    │   ├── PredictForm.jsx     # Prediction form + SHAP visualisation
    │   └── Dashboard.jsx       # Market analytics dashboard
    └── api.js                  # API client
```

## License

MIT
