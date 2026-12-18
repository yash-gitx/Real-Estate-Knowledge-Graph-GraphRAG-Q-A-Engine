import sqlite3
import networkx as nx
import pandas as pd
from pyvis.network import Network


NODE_COLORS = {
    "SalesOwner": "#38bdf8",    # Sky Blue
    "Client_Risk": "#ef4444",   # Red (Churn Risk)
    "Client_Upsell": "#22c55e", # Green (Upsell Ready)
    "Client_Dormant": "#f59e0b",# Amber (Dormant)
    "Client_Core": "#a855f7",   # Purple (Steady Core)
    "Subscription": "#64748b",  # Slate
    "Product": "#ec4899",       # Pink
    "Locality": "#14b8a6",      # Teal
}


def build_knowledge_graph(db_path: str, client_metrics_df: pd.DataFrame) -> nx.DiGraph:
    """Build an ontology-driven directed Knowledge Graph enriched with semantic metrics."""
    G = nx.DiGraph()
    conn = sqlite3.connect(db_path)

    owners_df = pd.read_sql_query("SELECT * FROM sales_owners", conn)
    products_df = pd.read_sql_query("SELECT * FROM products", conn)
    listings_df = pd.read_sql_query("SELECT * FROM listings", conn)
    conn.close()

    # 1. SalesOwner Nodes
    for _, row in owners_df.iterrows():
        G.add_node(
            row["owner_id"],
            node_type="SalesOwner",
            label=row["owner_name"],
            team=row["team"],
            region=row["region"],
            monthly_quota_inr=int(row["monthly_quota_inr"]),
        )

    # 2. Product Nodes
    for _, row in products_df.iterrows():
        G.add_node(
            row["product_id"],
            node_type="Product",
            label=row["product_name"],
            category=row["category"],
            unit_credit_cost=int(row["unit_credit_cost"]),
        )

    # 3. Client, Subscription, Locality Nodes & Multi-Hop Edges
    for _, row in client_metrics_df.iterrows():
        cid = row["client_id"]
        sub_id = row["sub_id"]
        loc_id = f"LOC_{row['locality'].replace(' ', '_')}"

        G.add_node(
            cid,
            node_type="Client",
            label=row["client_name"],
            client_type=row["client_type"],
            tier=row["tier"],
            city=row["city"],
            locality=row["locality"],
            owner_id=row["owner_id"],
            owner_name=row["owner_name"],
            team=row["team"],
            plan_name=row["plan_name"],
            mrr_inr=int(row["mrr_inr"]),
            credits_allocated=int(row["credits_allocated"]),
            credits_used=int(row["credits_used"]),
            credit_utilization_pct=float(row["credit_utilization_pct"]),
            prev_lead_to_listing_ratio=float(row["prev_lead_to_listing_ratio"]),
            curr_lead_to_listing_ratio=float(row["curr_lead_to_listing_ratio"]),
            lead_ratio_mom_pct=float(row["lead_ratio_mom_pct"]),
            renewal_days_left=int(row["renewal_days_left"]),
            churn_risk_flag=bool(row["churn_risk_flag"]),
            upsell_ready_flag=bool(row["upsell_ready_flag"]),
            persona=row["persona"],
            adopted_products=row["adopted_products"],
        )

        G.add_node(
            sub_id,
            node_type="Subscription",
            label=f"{row['plan_name']} (₹{row['mrr_inr']:,})",
            plan_name=row["plan_name"],
            mrr_inr=int(row["mrr_inr"]),
            credit_utilization_pct=float(row["credit_utilization_pct"]),
            renewal_days_left=int(row["renewal_days_left"]),
        )

        if not G.has_node(loc_id):
            G.add_node(loc_id, node_type="Locality", label=row["locality"], city=row["city"])

        # Edges
        G.add_edge(row["owner_id"], cid, rel="MANAGES")
        G.add_edge(cid, sub_id, rel="SUBSCRIBED_TO")
        G.add_edge(cid, loc_id, rel="ACTIVE_IN_LOCALITY")

    # 4. Client -> Product adoption edges from listings
    prod_edges = (
        listings_df.groupby(["client_id", "product_id"])
        .agg(listing_count=("listing_id", "count"), total_leads=("monthly_leads", "sum"))
        .reset_index()
    )
    for _, row in prod_edges.iterrows():
        if G.has_node(row["client_id"]) and G.has_node(row["product_id"]):
            G.add_edge(
                row["client_id"],
                row["product_id"],
                rel="USES_PRODUCT",
                listing_count=int(row["listing_count"]),
                total_leads=int(row["total_leads"]),
            )

    return G


def get_graph_stats(G: nx.DiGraph) -> dict:
    """Compute structural telemetry of the Knowledge Graph."""
    type_counts = {}
    for _, attrs in G.nodes(data=True):
        ntype = attrs.get("node_type", "Unknown")
        type_counts[ntype] = type_counts.get(ntype, 0) + 1

    centrality = nx.degree_centrality(G)
    top_hubs = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:5]
    top_hub_names = [f"{G.nodes[n].get('label', n)} ({G.nodes[n].get('node_type')})" for n, _ in top_hubs]

    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "node_types": type_counts,
        "top_hubs": top_hub_names,
    }


def render_pyvis_html(
    G: nx.DiGraph,
    filter_city: str = "All",
    filter_team: str = "All",
    filter_tier: str = "All",
    only_flagged: bool = False,
) -> str:
    """Render a filtered subgraph into an interactive PyVis HTML string."""
    selected_clients = []
    for n, d in G.nodes(data=True):
        if d.get("node_type") != "Client":
            continue
        if filter_city != "All" and d.get("city") != filter_city:
            continue
        if filter_team != "All" and d.get("team") != filter_team:
            continue
        if filter_tier != "All" and d.get("tier") != filter_tier:
            continue
        if only_flagged and not (d.get("churn_risk_flag") or d.get("upsell_ready_flag")):
            continue
        selected_clients.append(n)

    # Expand 1-hop neighborhood around matching clients (Owners, Subscriptions, Products, Localities)
    sub_nodes = set(selected_clients)
    for c in selected_clients:
        sub_nodes.update(G.predecessors(c))
        sub_nodes.update(G.successors(c))

    subG = G.subgraph(sub_nodes)
    net = Network(
        height="560px",
        width="100%",
        directed=True,
        bgcolor="#0e1117",
        font_color="#f8fafc",
        cdn_resources="remote",
    )
    net.barnes_hut(gravity=-4500, central_gravity=0.3, spring_length=140, damping=0.88)

    for node_id, d in subG.nodes(data=True):
        ntype = d.get("node_type", "Entity")
        label = d.get("label", node_id)

        if ntype == "Client":
            if d.get("churn_risk_flag"):
                color = NODE_COLORS["Client_Risk"]
                size = 24
            elif d.get("upsell_ready_flag"):
                color = NODE_COLORS["Client_Upsell"]
                size = 22
            elif d.get("credit_utilization_pct", 50) < 35:
                color = NODE_COLORS["Client_Dormant"]
                size = 18
            else:
                color = NODE_COLORS["Client_Core"]
                size = 18
            title = (
                f"{label} ({d.get('tier')} {d.get('client_type')})\n"
                f"Persona: {d.get('persona')}\n"
                f"City: {d.get('city')} | Locality: {d.get('locality')}\n"
                f"MRR: ₹{d.get('mrr_inr', 0):,} | Renewal in: {d.get('renewal_days_left')}d\n"
                f"Credit Burn: {d.get('credit_utilization_pct')}%\n"
                f"Lead/Listing Ratio: {d.get('curr_lead_to_listing_ratio')} (MoM: {d.get('lead_ratio_mom_pct')}%)"
            )
            shape = "dot"
        elif ntype == "SalesOwner":
            color = NODE_COLORS["SalesOwner"]
            size = 26
            title = f"Sales Owner: {label}\nTeam: {d.get('team')} | Region: {d.get('region')}\nQuota: ₹{d.get('monthly_quota_inr', 0):,}"
            shape = "diamond"
        elif ntype == "Product":
            color = NODE_COLORS["Product"]
            size = 20
            title = f"Product: {label}\nCategory: {d.get('category')} | Unit Cost: {d.get('unit_credit_cost')} credits"
            shape = "triangle"
        elif ntype == "Locality":
            color = NODE_COLORS["Locality"]
            size = 17
            title = f"Locality: {label}\nCity: {d.get('city')}"
            shape = "box"
        else:
            color = NODE_COLORS["Subscription"]
            size = 14
            title = f"Subscription: {label}\nCredit Burn: {d.get('credit_utilization_pct')}%"
            shape = "square"

        net.add_node(node_id, label=label, title=title, color=color, size=size, shape=shape)

    for u, v, edata in subG.edges(data=True):
        net.add_edge(u, v, title=edata.get("rel", ""), label=edata.get("rel", ""), color="#475569", font={"size": 9, "color": "#94a3b8"})

    return net.generate_html()


def export_neo4j_cypher(G: nx.DiGraph) -> str:
    """Export the entire Knowledge Graph to executable Neo4j Cypher statements."""
    lines = ["// Auto-generated 99acres Marketplace Knowledge Graph Cypher Script", "// Run in Neo4j AuraDB or Neo4j Browser\n"]

    for node_id, d in G.nodes(data=True):
        ntype = d.get("node_type", "Entity")
        props = []
        for k, v in d.items():
            if k == "node_type":
                continue
            if isinstance(v, bool):
                props.append(f"{k}: {'true' if v else 'false'}")
            elif isinstance(v, (int, float)):
                props.append(f"{k}: {v}")
            else:
                escaped = str(v).replace("'", "\\'")
                props.append(f"{k}: '{escaped}'")
        prop_str = ", ".join(props)
        lines.append(f"MERGE (n:{ntype} {{id: '{node_id}'}}) SET n += {{{prop_str}}};")

    lines.append("\n// Relationships")
    for u, v, edata in G.edges(data=True):
        rel = edata.get("rel", "CONNECTED_TO")
        lines.append(f"MATCH (a {{id: '{u}'}}), (b {{id: '{v}'}}) MERGE (a)-[:{rel}]->(b);")

    return "\n".join(lines)