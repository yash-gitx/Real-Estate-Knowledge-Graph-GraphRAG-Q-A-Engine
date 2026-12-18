import re
import json
import networkx as nx
import pandas as pd

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False


PRESET_QUESTIONS = [
    "Which Tier-1 brokers in Delhi NCR managed by Team A have >80% credit burn but a declining lead-to-listing ratio?",
    "Which high-performing accounts across India are ready for a monetization upsell, and what products do they already use?",
    "Which sales owners carry the highest at-risk MRR exposure, and which accounts need urgent renewal intervention?",
    "Which Dormant Credit Hoarders have renewals coming up soon and low product adoption?",
    "How does adopting the Verified Property Badge or Super Boost Pack correlate with lead-to-listing ratio across clients?",
]


def _extract_filters(question: str) -> dict:
    """Lightweight deterministic entity & intent parser for multi-hop graph traversal."""
    q = question.lower()
    filters = {
        "city": None,
        "team": None,
        "tier": None,
        "client_type": None,
        "intent": "general",
        "product_focus": None,
    }

    if any(k in q for k in ["ncr", "delhi", "gurgaon", "noida", "dwarka"]):
        filters["city"] = "Delhi NCR"
    elif "mumbai" in q or "bandra" in q or "powai" in q:
        filters["city"] = "Mumbai"
    elif "bengaluru" in q or "bangalore" in q or "whitefield" in q:
        filters["city"] = "Bengaluru"
    elif "pune" in q or "hinjewadi" in q:
        filters["city"] = "Pune"

    if "team a" in q:
        filters["team"] = "Team A"
    elif "team b" in q:
        filters["team"] = "Team B"
    elif "team c" in q:
        filters["team"] = "Team C"

    if "tier-1" in q or "tier 1" in q:
        filters["tier"] = "Tier-1"
    elif "tier-2" in q or "tier 2" in q:
        filters["tier"] = "Tier-2"
    elif "tier-3" in q or "tier 3" in q:
        filters["tier"] = "Tier-3"

    if "broker" in q:
        filters["client_type"] = "Broker"
    elif "builder" in q:
        filters["client_type"] = "Builder"

    if any(k in q for k in ["declining", "churn", "at-risk", "at risk", "burn", "leakage"]):
        filters["intent"] = "churn_risk"
    if any(k in q for k in ["upsell", "monetiz", "expansion", "high-performing", "power"]):
        filters["intent"] = "upsell"
    if any(k in q for k in ["dormant", "hoarder", "low adoption", "underutil"]):
        filters["intent"] = "dormant"
    if any(k in q for k in ["sales owner", "territory", "rep", "quota", "exposure"]):
        filters["intent"] = "sales_owner_audit"
    if any(k in q for k in ["verified", "super boost", "product", "badge", "correlate"]):
        filters["intent"] = "product_impact"

    return filters


def _build_cypher_preview(filters: dict) -> str:
    """Generate the equivalent Neo4j Cypher query for transparency & interview demos."""
    where_clauses = []
    if filters["team"]:
        where_clauses.append(f"so.team = '{filters['team']}'")
    if filters["city"]:
        where_clauses.append(f"c.city = '{filters['city']}'")
    if filters["tier"]:
        where_clauses.append(f"c.tier = '{filters['tier']}'")
    if filters["client_type"]:
        where_clauses.append(f"c.client_type = '{filters['client_type']}'")

    if filters["intent"] == "churn_risk":
        where_clauses.append("c.credit_utilization_pct >= 80.0 AND c.lead_ratio_mom_pct <= -15.0")
    elif filters["intent"] == "upsell":
        where_clauses.append("c.upsell_ready_flag = true")
    elif filters["intent"] == "dormant":
        where_clauses.append("c.credit_utilization_pct < 35.0")

    where_str = "\nWHERE " + "\n  AND ".join(where_clauses) if where_clauses else ""

    if filters["intent"] == "product_impact":
        return (
            "MATCH (c:Client)-[:USES_PRODUCT]->(p:Product)\n"
            "RETURN p.label AS product_name, COUNT(DISTINCT c) AS adopting_clients,\n"
            "       ROUND(AVG(c.curr_lead_to_listing_ratio), 2) AS avg_lead_ratio,\n"
            "       ROUND(AVG(c.credit_utilization_pct), 1) AS avg_credit_burn\n"
            "ORDER BY avg_lead_ratio DESC;"
        )

    return (
        "MATCH (so:SalesOwner)-[:MANAGES]->(c:Client)-[:SUBSCRIBED_TO]->(s:Subscription),\n"
        "      (c)-[:USES_PRODUCT]->(p:Product),\n"
        "      (c)-[:ACTIVE_IN_LOCALITY]->(l:Locality)"
        f"{where_str}\n"
        "RETURN so.label AS sales_owner, so.team, c.id, c.label AS client_name,\n"
        "       c.city, l.label AS locality, s.mrr_inr, c.credit_utilization_pct,\n"
        "       c.curr_lead_to_listing_ratio, c.lead_ratio_mom_pct,\n"
        "       COLLECT(DISTINCT p.label) AS products\n"
        "ORDER BY s.mrr_inr DESC;"
    )


def retrieve_graph_context(G: nx.DiGraph, question: str) -> dict:
    """Perform multi-hop traversal over the NetworkX Knowledge Graph."""
    filters = _extract_filters(question)
    cypher_query = _build_cypher_preview(filters)
    records = []
    traversal_paths = []
    metrics_used = ["credit_utilization_pct", "lead_to_listing_ratio", "lead_ratio_mom_pct", "mrr_inr"]

    if filters["intent"] == "product_impact":
        prod_rows = []
        for n, d in G.nodes(data=True):
            if d.get("node_type") != "Product":
                continue
            adopting_clients = [u for u in G.predecessors(n) if G.nodes[u].get("node_type") == "Client"]
            if not adopting_clients:
                continue
            ratios = [G.nodes[c]["curr_lead_to_listing_ratio"] for c in adopting_clients]
            moms = [G.nodes[c]["lead_ratio_mom_pct"] for c in adopting_clients]
            burns = [G.nodes[c]["credit_utilization_pct"] for c in adopting_clients]
            mrrs = [G.nodes[c]["mrr_inr"] for c in adopting_clients]
            prod_rows.append(
                {
                    "product_id": n,
                    "product_name": d["label"],
                    "category": d["category"],
                    "adopting_clients": len(adopting_clients),
                    "avg_lead_to_listing_ratio": round(sum(ratios) / len(ratios), 2),
                    "avg_lead_mom_pct": round(sum(moms) / len(moms), 1),
                    "avg_credit_burn_pct": round(sum(burns) / len(burns), 1),
                    "linked_mrr_inr": sum(mrrs),
                }
            )
            traversal_paths.append(f"Client -[:USES_PRODUCT]-> {d['label']} ({len(adopting_clients)} clients)")
        df = pd.DataFrame(prod_rows).sort_values("avg_lead_to_listing_ratio", ascending=False)
        return {
            "filters": filters,
            "cypher_query": cypher_query,
            "matched_records": df,
            "traversal_paths": traversal_paths,
            "metrics_used": metrics_used,
        }

    # Standard multi-hop SalesOwner -> Client -> Subscription / Product / Locality traversal
    for cid, d in G.nodes(data=True):
        if d.get("node_type") != "Client":
            continue
        if filters["city"] and d.get("city") != filters["city"]:
            continue
        if filters["team"] and d.get("team") != filters["team"]:
            continue
        if filters["tier"] and d.get("tier") != filters["tier"]:
            continue