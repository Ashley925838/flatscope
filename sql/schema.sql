-- ============================================================
-- FlatScope: HDB Resale Flat Price Analytics
-- Database Schema (PostgreSQL 17)
-- ============================================================
-- Star schema: 1 dimension table (towns) + 1 fact table (resale_transactions)
-- Run as: psql -U flatscope -d flatscope_db -f sql/schema.sql
-- ============================================================

-- Drop existing tables (safe for re-runs during development)
DROP TABLE IF EXISTS resale_transactions CASCADE;
DROP TABLE IF EXISTS towns CASCADE;

-- ============================================================
-- DIMENSION TABLE: towns
-- Why a separate table? The raw CSV has town as plain text.
-- We add `region` (Central/East/North/Northeast/West) which
-- doesn't exist in the original data but is a standard
-- analytical dimension in Singapore property reports.
-- This gives us a real business reason for JOINs.
-- ============================================================
CREATE TABLE towns (
    town_id     SERIAL       PRIMARY KEY,
    town_name   VARCHAR(50)  UNIQUE NOT NULL,
    region      VARCHAR(20)  NOT NULL
);

INSERT INTO towns (town_name, region) VALUES
    -- Central
    ('BISHAN',          'Central'),
    ('BUKIT MERAH',     'Central'),
    ('BUKIT TIMAH',     'Central'),
    ('CENTRAL AREA',    'Central'),
    ('GEYLANG',         'Central'),
    ('KALLANG/WHAMPOA', 'Central'),
    ('MARINE PARADE',   'Central'),
    ('QUEENSTOWN',      'Central'),
    ('TOA PAYOH',       'Central'),
    -- East
    ('BEDOK',           'East'),
    ('PASIR RIS',       'East'),
    ('TAMPINES',        'East'),
    -- North
    ('SEMBAWANG',       'North'),
    ('WOODLANDS',       'North'),
    ('YISHUN',          'North'),
    -- Northeast
    ('ANG MO KIO',      'Northeast'),
    ('HOUGANG',         'Northeast'),
    ('PUNGGOL',         'Northeast'),
    ('SENGKANG',        'Northeast'),
    ('SERANGOON',       'Northeast'),
    -- West
    ('BUKIT BATOK',     'West'),
    ('BUKIT PANJANG',   'West'),
    ('CHOA CHU KANG',   'West'),
    ('CLEMENTI',        'West'),
    ('JURONG EAST',     'West'),
    ('JURONG WEST',     'West');

-- ============================================================
-- FACT TABLE: resale_transactions
-- One row per HDB resale transaction (Jan 2017 – present).
-- Key transformations from raw CSV:
--   month (TEXT "2024-07")      → DATE 2024-07-01
--   remaining_lease (TEXT)      → INTEGER (total months)
--   town (TEXT)                 → town_id (FK → towns)
--   price_per_sqm              → auto-calculated GENERATED column
-- ============================================================
CREATE TABLE resale_transactions (
    transaction_id          SERIAL         PRIMARY KEY,
    month                   DATE           NOT NULL,
    town_id                 INTEGER        NOT NULL REFERENCES towns(town_id),
    flat_type               VARCHAR(20)    NOT NULL,
    block                   VARCHAR(10)    NOT NULL,
    street_name             VARCHAR(100)   NOT NULL,
    storey_range            VARCHAR(20)    NOT NULL,
    floor_area_sqm          NUMERIC(6,1)   NOT NULL,
    flat_model              VARCHAR(40)    NOT NULL,
    lease_commence_year     INTEGER        NOT NULL,
    remaining_lease_months  INTEGER        NOT NULL,
    resale_price            INTEGER        NOT NULL,
    -- Auto-calculated: standard metric for cross-property comparison
    price_per_sqm           NUMERIC(8,2)   GENERATED ALWAYS AS
                            (resale_price / NULLIF(floor_area_sqm, 0)) STORED
);

-- ============================================================
-- INDEXES
-- These speed up the queries we'll run most often:
-- time-series filtering, town/type drill-downs, price sorting.
-- Trade-off: slower bulk INSERT, more disk. Worth it for an
-- analytics workload (load once, query many times).
-- ============================================================
CREATE INDEX idx_txn_month     ON resale_transactions (month);
CREATE INDEX idx_txn_town_id   ON resale_transactions (town_id);
CREATE INDEX idx_txn_flat_type ON resale_transactions (flat_type);
CREATE INDEX idx_txn_price     ON resale_transactions (resale_price);

-- Composite index for the most common dashboard query pattern:
-- "average price for a given town + flat_type over time"
CREATE INDEX idx_txn_town_type_month
    ON resale_transactions (town_id, flat_type, month);
