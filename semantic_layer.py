import os
import sqlite3
import yaml
import pandas as pd
import numpy as np


def load_semantic_catalog(yaml_path: str | None = None) -> dict:
    """Load the governed metric definitions from semantic_layer.yaml."""
    if yaml_path is None:
        yaml_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "semantic_layer.yaml")
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_client_metrics(db_path: str) -> pd.DataFrame:
    """Compute governed semantic metrics at the Client grain using SQL + Python."""
    conn = sqlite3.connect(db_path)
    query = """
    WITH prev_perf AS (
        SELECT client_id, listings_live AS prev_listings, buyer_leads AS prev_leads
        FROM monthly_performance
        WHERE month_index = 1
    ),
    curr_perf AS (
        SELECT client_id, listings_live AS curr_listings, buyer_leads AS curr_leads
        FROM monthly_performance
        WHERE month_index = 2
    ),
    product_adoption AS (
        SELECT
            l.client_id,
            GROUP_CONCAT(DISTINCT p.product_name) AS adopted_products,
            COUNT(DISTINCT l.product_id) AS product_count
        FROM listings l
        JOIN products p ON l.product_id = p.product_id
        GROUP BY l.client_id
    )
    SELECT
        c.client_id,
        c.client_name,
        c.client_type,
        c.tier,
        c.city,
        c.locality,
        c.tenure_months,
        so.owner_id,
        so.owner_name,
        so.team,
        so.region,
        s.sub_id,
        s.plan_name,
        s.mrr_inr,
        s.credits_allocated,
        s.credits_used,
        s.renewal_days_left,
        pp.prev_listings,
        pp.prev_leads,
        cp.curr_listings,
        cp.curr_leads,
        COALESCE(pa.adopted_products, 'Featured Listing') AS adopted_products,
        COALESCE(pa.product_count, 1) AS product_count
    FROM clients c
    JOIN sales_owners so ON c.owner_id = so.owner_id
    JOIN subscriptions s ON c.client_id = s.client_id
    JOIN prev_perf pp ON c.client_id = pp.client_id
    JOIN curr_perf cp ON c.client_id = cp.client_id
    LEFT JOIN product_adoption pa ON c.client_id = pa.client_id
    WHERE s.status = 'Active';
    """
    df = pd.read_sql_query(query, conn)
    conn.close()

    # Apply exact semantic_layer.yaml formulas
    df["credit_utilization_pct"] = np.round((df["credits_used"] / df["credits_allocated"].replace(0, np.nan)) * 100, 1)
    df["prev_lead_to_listing_ratio"] = np.round(df["prev_leads"] / df["prev_listings"].replace(0, np.nan), 2)
    df["curr_lead_to_listing_ratio"] = np.round(df["curr_leads"] / df["curr_listings"].replace(0, np.nan), 2)
    df["lead_ratio_mom_pct"] = np.round(
        ((df["curr_lead_to_listing_ratio"] - df["prev_lead_to_listing_ratio"])
         / df["prev_lead_to_listing_ratio"].replace(0, np.nan)) * 100,
        1,
    )

    df["churn_risk_flag"] = (df["credit_utilization_pct"] >= 80.0) & (df["lead_ratio_mom_pct"] <= -15.0)
    df["upsell_ready_flag"] = (
        (df["credit_utilization_pct"] >= 80.0)
        & (df["lead_ratio_mom_pct"] >= 5.0)
        & (df["curr_lead_to_listing_ratio"] >= 6.0)
    )

    def assign_persona(row) -> str:
        if row["churn_risk_flag"]:
            return "High-Burn At-Risk Account"
        if row["upsell_ready_flag"]:
            return "Power Growth (Upsell Ready)"
        if row["credit_utilization_pct"] < 35.0:
            return "Dormant Credit Hoarder"
        return "Steady Core Account"

    df["persona"] = df.apply(assign_persona, axis=1)
    return df


def compute_sales_owner_metrics(client_df: pd.DataFrame, db_path: str) -> pd.DataFrame:
    """Roll up client semantic metrics to Sales Owner grain for Territory Ops."""
    conn = sqlite3.connect(db_path)
    owners = pd.read_sql_query("SELECT * FROM sales_owners", conn)
    conn.close()

    agg = (
        client_df.groupby("owner_id")
        .agg(
            managed_clients=("client_id", "count"),
            total_mrr_inr=("mrr_inr", "sum"),
            avg_credit_util_pct=("credit_utilization_pct", "mean"),
            at_risk_accounts=("churn_risk_flag", "sum"),
            at_risk_mrr_inr=("mrr_inr", lambda s: s[client_df.loc[s.index, "churn_risk_flag"]].sum()),
            upsell_accounts=("upsell_ready_flag", "sum"),
            upsell_mrr_base_inr=("mrr_inr", lambda s: s[client_df.loc[s.index, "upsell_ready_flag"]].sum()),
        )
        .reset_index()
    )
    out = owners.merge(agg, on="owner_id", how="left").fillna(0)
    out["avg_credit_util_pct"] = out["avg_credit_util_pct"].round(1)
    out["quota_attainment_pct"] = np.round((out["total_mrr_inr"] / out["monthly_quota_inr"]) * 100, 1)
    return out


def compute_locality_metrics(db_path: str) -> pd.DataFrame:
    """Compute supply vs. buyer lead demand across real estate localities."""
    conn = sqlite3.connect(db_path)
    query = """
    SELECT
        c.city,
        l.locality,
        COUNT(DISTINCT c.client_id) AS active_clients,
        COUNT(l.listing_id) AS sampled_listings,
        SUM(l.monthly_leads) AS total_leads,
        ROUND(AVG(l.price_lakhs), 1) AS avg_price_lakhs,
        ROUND(CAST(SUM(l.monthly_leads) AS FLOAT) / COUNT(l.listing_id), 2) AS leads_per_listing
    FROM listings l
    JOIN clients c ON l.client_id = c.client_id
    GROUP BY c.city, l.locality
    ORDER BY leads_per_listing DESC;
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df