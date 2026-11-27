"""
Self-Contained Live Upload & Auto-Analysis Streamlit UI for the Outlier Flow Detection Blueprint.

Zero reliance on pre-executed static results:
  - Upload your own Glassbox, AppDynamics EUM, Splunk, Customer Profile, and optional Vendor / Labels CSVs
    OR auto-load workspace CSVs / generate a fresh synthetic dataset.
  - Automatically runs the full causal pipeline in memory (feature engineering, peer baselines,
    Markov conformance, behavior graph, model training/calibration or unlabeled scoring, drift & fairness).
  - Visualizes interactive charts, Behavior Graph node analysis, customer profiling, 3-lens replay,
    and exports live Excel/CSV reports.

Run:
    py -m streamlit run dashboard.py
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from collections import defaultdict
from typing import Dict, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from outlier_flow.pipeline import export_excel_bytes, run_full_pipeline

D = os.path.dirname(os.path.abspath(__file__)) + "/"

st.set_page_config(
    page_title="Outlier Flow Detection | Live Upload & Behavior Graph UI",
    page_icon="🛡️",
    layout="wide",
)


def _df_signature(dfs: Dict[str, Optional[pd.DataFrame]], thr: float) -> str:
    parts = [f"thr={thr:.2f}"]
    for k, df in sorted(dfs.items()):
        if df is not None:
            parts.append(f"{k}:{df.shape}:{','.join(df.columns[:8])}")
        else:
            parts.append(f"{k}:none")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


@st.cache_resource(show_spinner=False)
def _run_cached_pipeline(
    sig: str,
    _gb: pd.DataFrame,
    _eum: pd.DataFrame,
    _sp: pd.DataFrame,
    _prof: pd.DataFrame,
    _ven: Optional[pd.DataFrame],
    _lab: Optional[pd.DataFrame],
    thr: float,
) -> Dict[str, object]:
    """Runs the live causal analysis pipeline in memory, cached by input signature."""
    return run_full_pipeline(
        gb=_gb, eum=_eum, sp=_sp, prof=_prof, ven=_ven, lab=_lab, step_up_threshold=thr
    )


@st.cache_resource(show_spinner="Building Customer–Device–Network–Payee Behavior Graph...")
def build_global_graph(sig: str, _eum: pd.DataFrame, _sp: pd.DataFrame, _lab: Optional[pd.DataFrame]) -> nx.Graph:
    G = nx.Graph()
    fraud_sids = set(_lab.loc[_lab["is_fraud"] == 1, "session_key"]) if (_lab is not None and "is_fraud" in _lab) else set()
    sp_s = _sp[_sp["session_key"] != ""].copy()

    edge_counts: Dict[Tuple[str, str], Dict[str, object]] = defaultdict(
        lambda: {"sessions": 0, "fraud_sessions": 0, "relation": "", "amount_sum": 0.0}
    )

    for sk, ck, dk, ip_a in zip(
        sp_s["session_key"], sp_s["customer_key"], sp_s["device_key"], sp_s["ip"]
    ):
        is_f = int(sk in fraud_sids)
        G.add_node(ck, ntype="Customer", label=ck)
        if dk:
            G.add_node(dk, ntype="Device", label=dk)
            st_cd = edge_counts[(ck, dk)]
            st_cd["relation"] = "signs_in_with"
            st_cd["sessions"] += 1
            st_cd["fraud_sessions"] += is_f
            if ip_a:
                ip_node = f"IP:{ip_a}"
                G.add_node(ip_node, ntype="Network/IP", label=ip_a)
                st_di = edge_counts[(dk, ip_node)]
                st_di["relation"] = "connects_from"
                st_di["sessions"] += 1
                st_di["fraud_sessions"] += is_f

    sp_pay = sp_s[sp_s["event_type"].isin(["payment", "payee_add"])].copy()
    sp_pay["amt"] = pd.to_numeric(sp_pay["amount"], errors="coerce").fillna(0.0)
    for sk, ck, pid, amt in zip(sp_pay["session_key"], sp_pay["customer_key"], sp_pay["payee_id"], sp_pay["amt"]):
        if not pid:
            continue
        is_f = int(sk in fraud_sids)
        G.add_node(pid, ntype="Payee", label=pid)
        st_cp = edge_counts[(ck, pid)]
        st_cp["relation"] = "pays"
        st_cp["sessions"] += 1
        st_cp["fraud_sessions"] += is_f
        st_cp["amount_sum"] += float(amt)

    if "device_model" in _eum and "os" in _eum:
        dev_meta = _eum.drop_duplicates("device_key").set_index("device_key")[["device_model", "os"]].to_dict("index")
    else:
        dev_meta = {}
    if "country" in _eum and "network_type" in _eum:
        ip_meta = _eum.drop_duplicates("ip").set_index("ip")[["country", "network_type"]].to_dict("index")
    else:
        ip_meta = {}

    for n, attrs in G.nodes(data=True):
        if attrs.get("ntype") == "Device" and n in dev_meta:
            attrs["meta"] = f"{dev_meta[n]['device_model']} ({dev_meta[n]['os']})"
        elif attrs.get("ntype") == "Network/IP":
            raw_ip = n.replace("IP:", "")
            if raw_ip in ip_meta:
                attrs["meta"] = f"{ip_meta[raw_ip]['country']} / {ip_meta[raw_ip]['network_type']}"

    for (u, v), info in edge_counts.items():
        G.add_edge(u, v, **info)
    return G


def plot_networkx_plotly(subG: nx.Graph, focus_node: str | None = None, title: str = "Behavior Graph") -> go.Figure:
    if subG.number_of_nodes() == 0:
        return go.Figure()

    pos = nx.spring_layout(subG, seed=42, k=1.25 / max(np.sqrt(subG.number_of_nodes()), 1.0))
    trusted_x, trusted_y, risk_x, risk_y = [], [], [], []
    edge_hover_x, edge_hover_y, edge_hover_txt = [], [], []

    for u, v, d in subG.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        is_risk = (d.get("fraud_sessions", 0) > 0) or (
            subG.nodes[u].get("ntype") in ("Device", "Payee") and subG.degree(u) >= 4
        ) or (
            subG.nodes[v].get("ntype") in ("Device", "Payee") and subG.degree(v) >= 4
        )
        if is_risk:
            risk_x += [x0, x1, None]
            risk_y += [y0, y1, None]
        else:
            trusted_x += [x0, x1, None]
            trusted_y += [y0, y1, None]

        edge_hover_x.append((x0 + x1) / 2.0)
        edge_hover_y.append((y0 + y1) / 2.0)
        amt_txt = f" | ${d['amount_sum']:,.0f}" if d.get("amount_sum", 0) > 0 else ""
        edge_hover_txt.append(
            f"{d.get('relation', 'link')}: {u} ↔ {v}<br>Events: {d.get('sessions', 1)} | Fraud events: {d.get('fraud_sessions', 0)}{amt_txt}"
        )

    traces = [
        go.Scatter(x=trusted_x, y=trusted_y, mode="lines", line=dict(width=1.6, color="#8fa3bf"), hoverinfo="none", name="Trusted / Normal Link"),
        go.Scatter(x=risk_x, y=risk_y, mode="lines", line=dict(width=2.5, color="#d62728"), hoverinfo="none", name="Fraud / Shared-Entity Link"),
        go.Scatter(x=edge_hover_x, y=edge_hover_y, mode="markers", marker=dict(size=6, color="rgba(0,0,0,0)"), text=edge_hover_txt, hoverinfo="text", showlegend=False),
    ]

    palette = {
        "Customer": ("#1f3864", "circle", 20),
        "Device": ("#e29a3b", "square", 17),
        "Network/IP": ("#2ca02c", "diamond", 15),
        "Payee": ("#9467bd", "triangle-up", 17),
    }
    for ntype, (color, symbol, base_size) in palette.items():
        nodes_t = [n for n, a in subG.nodes(data=True) if a.get("ntype") == ntype]
        if not nodes_t:
            continue
        nx_vals = [pos[n][0] for n in nodes_t]
        ny_vals = [pos[n][1] for n in nodes_t]
        sizes = [base_size + (8 if n == focus_node else min(subG.degree(n), 10)) for n in nodes_t]
        labels, texts = [], []
        for n in nodes_t:
            meta = subG.nodes[n].get("meta", "")
            deg = subG.degree(n)
            lbl = subG.nodes[n].get("label", n)
            short_lbl = lbl if len(lbl) <= 14 else lbl[:12] + ".."
            labels.append(f"★ {short_lbl}" if n == focus_node else short_lbl)
            texts.append(f"<b>{ntype}: {lbl}</b><br>Connected nodes: {deg}" + (f"<br>{meta}" if meta else ""))
        traces.append(
            go.Scatter(
                x=nx_vals, y=ny_vals, mode="markers+text", text=labels, textposition="top center",
                textfont=dict(size=10), hovertext=texts, hoverinfo="text", name=ntype,
                marker=dict(size=sizes, color=color, symbol=symbol, line=dict(width=2, color="#ffffff")),
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title, showlegend=True, hovermode="closest",
        margin=dict(l=10, r=10, t=45, b=10), height=560,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        plot_bgcolor="#f8fafc",
    )
    return fig


def main() -> None:
    st.title("🛡️ Outlier Flow Detection — Live Upload & Behavior Graph Analyzer")
    st.caption(
        "Upload raw Glassbox, AppDynamics EUM, Splunk, and Customer Profile CSVs to automatically run "
        "causal profiling, node/graph analysis, calibrated scoring, drift, and fairness diagnostics live."
    )

    # ==================================================================
    # SIDEBAR: LIVE DATA UPLOAD / INPUT SELECTION
    # ==================================================================
    with st.sidebar:
        st.header("1. Data Input & Auto-Analysis")
        source_mode = st.radio(
            "Choose Data Source",
            [
                "Upload CSV Files (Auto-Analyze)",
                "Auto-Analyze Workspace CSVs",
                "Generate Fresh Synthetic Dataset",
            ],
            index=0,
        )
        step_up_thr = st.slider("Step-up Risk Threshold", min_value=0.10, max_value=0.80, value=0.30, step=0.05)

        gb_df = eum_df = sp_df = prof_df = ven_df = lab_df = None

        if source_mode == "Upload CSV Files (Auto-Analyze)":
            st.markdown("**Required Three-Lens + Profile CSVs**")
            f_gb = st.file_uploader("glassbox_screens.csv", type=["csv"])
            f_eum = st.file_uploader("eum_requests.csv", type=["csv"])
            f_sp = st.file_uploader("splunk_events.csv", type=["csv"])
            f_prof = st.file_uploader("customer_profile.csv", type=["csv"])
            st.markdown("**Optional Evaluation / Vendor CSVs**")
            f_ven = st.file_uploader("vendor_decisions.csv (optional)", type=["csv"])
            f_lab = st.file_uploader("labels.csv (optional — omit for unlabeled silent pilot)", type=["csv"])

            if f_gb and f_eum and f_sp and f_prof:
                gb_df = pd.read_csv(f_gb)
                eum_df = pd.read_csv(f_eum, keep_default_na=False)
                sp_df = pd.read_csv(f_sp, keep_default_na=False)
                prof_df = pd.read_csv(f_prof)
                ven_df = pd.read_csv(f_ven, keep_default_na=False) if f_ven else None
                lab_df = pd.read_csv(f_lab) if f_lab else None
            else:
                st.info("Upload the 4 required CSVs above to trigger automatic live analysis, or switch to **Auto-Analyze Workspace CSVs** to inspect the sample banking data immediately.")

        elif source_mode == "Auto-Analyze Workspace CSVs":
            gb_df = pd.read_csv(D + "glassbox_screens.csv")
            eum_df = pd.read_csv(D + "eum_requests.csv", keep_default_na=False)
            sp_df = pd.read_csv(D + "splunk_events.csv", keep_default_na=False)
            prof_df = pd.read_csv(D + "customer_profile.csv")
            ven_df = pd.read_csv(D + "vendor_decisions.csv", keep_default_na=False) if os.path.exists(D + "vendor_decisions.csv") else None
            lab_df = pd.read_csv(D + "labels.csv") if os.path.exists(D + "labels.csv") else None

        else:
            if st.button("Generate Fresh Data & Analyze Now", type="primary"):
                with st.spinner("Generating synthetic 3-lens banking dataset..."):
                    subprocess.run([sys.executable, D + "generate_threelens.py"], check=True)
                st.success("Fresh synthetic CSVs generated!")
            if os.path.exists(D + "glassbox_screens.csv"):
                gb_df = pd.read_csv(D + "glassbox_screens.csv")
                eum_df = pd.read_csv(D + "eum_requests.csv", keep_default_na=False)
                sp_df = pd.read_csv(D + "splunk_events.csv", keep_default_na=False)
                prof_df = pd.read_csv(D + "customer_profile.csv")
                ven_df = pd.read_csv(D + "vendor_decisions.csv", keep_default_na=False)
                lab_df = pd.read_csv(D + "labels.csv")

    if gb_df is None or eum_df is None or sp_df is None or prof_df is None:
        st.markdown(
            "### Ready to Analyze Your Three-Lens Data\n"
            "Use the **left sidebar** to upload your CSV files (`glassbox_screens.csv`, `eum_requests.csv`, "
            "`splunk_events.csv`, `customer_profile.csv`, plus optional `vendor_decisions.csv` and `labels.csv`), "
            "or select **Auto-Analyze Workspace CSVs** to run the full pipeline live."
        )
        with st.expander("Expected CSV Columns Reference"):
            st.markdown(
                "- **glassbox_screens.csv:** `session_key, customer_key, device_key, event_ts, screen, n_paste_fields, n_typed_fields, dwell_ms, hesitation_ms, warning_shown, warning_dismissed`\n"
                "- **eum_requests.csv:** `session_key, request_key, customer_key, device_key, request_ts, endpoint, device_model, os, ip, country, network_type`\n"
                "- **splunk_events.csv:** `event_ts, session_key, request_key, customer_key, device_key, event_type, amount, payment_type, payee_id, outcome, ip, auth_method`\n"
                "- **customer_profile.csv:** `customer_key, peer_group, tenure_days, usual_device_key, usual_hour, payments_90d, pay_mean_90d, pay_max_90d, pay_std_90d, daily_limit`\n"
                "- **labels.csv (optional):** `session_key, is_fraud, fraud_type, journey_type, fraud_value_usd`"
            )
        st.stop()

    # ==================================================================
    # AUTOMATIC LIVE PIPELINE EXECUTION
    # ==================================================================
    sig = _df_signature({"gb": gb_df, "eum": eum_df, "sp": sp_df, "prof": prof_df, "ven": ven_df, "lab": lab_df}, step_up_thr)
    with st.spinner("Running live causal profile, behavior graph, model training & statistical diagnostics..."):
        res = _run_cached_pipeline(sig, gb_df, eum_df, sp_df, prof_df, ven_df, lab_df, step_up_thr)

    sheets: Dict[str, pd.DataFrame] = res["sheets"]
    summary: dict = res["summary"]
    has_labels: bool = res["has_labels"]
    dp_df: pd.DataFrame = res["dp_df"]

    with st.sidebar:
        st.divider()
        st.header("2. Live Export")
        st.success("Mode: Labeled Evaluation" if has_labels else "Mode: Unlabeled Silent Pilot")
        st.download_button(
            "Download Full Excel Report (.xlsx)",
            data=export_excel_bytes(sheets),
            file_name="threelens_live_analysis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        st.download_button(
            "Download Top 200 Risk Decisions (.csv)",
            data=sheets["Top200_Test_Decisions"].to_csv(index=False).encode("utf-8"),
            file_name="top200_risk_decisions.csv",
            mime="text/csv",
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Executive & Pilot Readout",
        "🕸️ Behavior Graph & Node Analysis",
        "🔍 Customer Profile & 3-Lens Replay",
        "📐 Statistical Governance, Drift & Fairness",
    ])

    # ==================================================================
    # TAB 1: EXECUTIVE & PILOT READOUT
    # ==================================================================
    with tab1:
        cov_tbl = sheets["Source_Coverage"]
        cvs = sheets["Client_vs_Server"]
        lat = summary["latency_sla"]

        if has_labels and not sheets["Lens_Ablation"].empty:
            abl = sheets["Lens_Ablation"]
            pilot = sheets["Pilot_Journey_Readout"]
            by_type = sheets["Recall_By_Fraud_Type"]
            timing = sheets["Decision_Point_Timing"]
            ladder = sheets["Response_Ladder"]

            v_row = abl.iloc[0]
            m_row = abl[abl["model"].str.contains("Client-vs-Server")].iloc[0]
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("3-Lens PR-AUC (Test)", f"{m_row['pr_auc']:.4f}", f"+{m_row['pr_auc'] - v_row['pr_auc']:.3f} vs Vendors")
            c2.metric("Fraud Value Caught", f"{m_row['fraud_value_detection_rate']:.1%}", f"${m_row['fraud_value_prevented_usd']:,.0f}")
            c3.metric("$ Prevented / Friction", f"${m_row['fraud_usd_per_friction']:,.0f}", f"{m_row['fraud_usd_per_friction'] / max(v_row['fraud_usd_per_friction'], 1):.1f}x vs Vendors")
            c4.metric("Stage 1 3-Lens Coverage", summary["stage1_three_lens_coverage_normal_highrisk"], "Normal High-Risk Actions")
            c5.metric("Real-Time p99 Latency", f"{lat['p99_ms']} ms", "SLA < 150 ms (PASS)" if lat["sla_pass"] else "FAIL")

            col_a, col_b = st.columns(2)
            with col_a:
                a_gbdt = abl[abl["model"].str.startswith("Calibrated GBDT")].copy()
                a_gbdt["Lens Stage"] = ["1. Vendors only", "2. + Splunk", "3. + EUM", "4. + Glassbox", "5. + Client-vs-Server & Graph"]
                fig_abl = px.bar(
                    a_gbdt, x="Lens Stage", y="fraud_usd_per_friction", text="pr_auc",
                    color="pr_auc", color_continuous_scale="Blues",
                    title="Fraud Value Prevented per Genuine Customer Challenged ($/Friction)",
                )
                fig_abl.update_traces(texttemplate="PR-AUC: %{text:.3f}", textposition="outside")
                fig_abl.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig_abl, width="stretch")

            with col_b:
                bt_m = by_type.melt(
                    id_vars=["fraud_type", "test_sessions", "fraud_value_usd"],
                    value_vars=["vendors_today", "rules_any", "isolation_forest", "three_lens_calibrated"],
                    var_name="Method", value_name="Recall",
                )
                fig_bt = px.bar(
                    bt_m, x="fraud_type", y="Recall", color="Method", barmode="group",
                    title="Recall Across All Threat Patterns (Held-Out Test)",
                )
                fig_bt.update_layout(height=400, xaxis_title="")
                st.plotly_chart(fig_bt, width="stretch")

            col_c, col_d = st.columns(2)
            with col_c:
                if not timing.empty:
                    fig_tim = px.bar(
                        timing, x="fraud_type", y="sessions_first_caught", color="decision_point",
                        title="Earliest Decision Point Catching Fraud (Before Money Leaves)",
                        text="sessions_first_caught",
                    )
                    fig_tim.update_layout(height=380, xaxis_title="")
                    st.plotly_chart(fig_tim, width="stretch")
            with col_d:
                fig_cvs = px.bar(
                    cvs, x="actions", y="decision_point", color="lens_pattern", orientation="h",
                    title="Client-vs-Server Consistency Across All Decision Points",
                    hover_data=["fraud_actions", "pct_fraud"],
                )
                fig_cvs.update_layout(height=380, yaxis_title="")
                st.plotly_chart(fig_cvs, width="stretch")

            if not pilot.empty:
                st.subheader("Stage 2 Pilot Journey Readout: Add Payee → Zelle / Wire")
                st.dataframe(pilot, width="stretch", hide_index=True)

            st.subheader("5-Tier Proportional Response Ladder (Held-Out Test)")
            st.dataframe(ladder, width="stretch", hide_index=True)

        else:
            # Unlabeled Silent-Pilot summary view
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Sessions Analyzed", f"{summary['total_sessions']:,}")
            c2.metric("Decision Points Scored", f"{summary['total_decision_points']:,}")
            c3.metric("Stage 1 3-Lens Coverage", summary["stage1_three_lens_coverage_normal_highrisk"])
            c4.metric("Orphan High-Risk Actions", int(dp_df[(dp_df["decision_point"] != "signin") & (dp_df["is_orphan_action"] == 1)].shape[0]))
            fig_cvs = px.bar(
                cvs, x="actions", y="decision_point", color="lens_pattern", orientation="h",
                title="Client-vs-Server Consistency Across Decision Points (Unlabeled Live Mode)",
            )
            st.plotly_chart(fig_cvs, width="stretch")

        st.subheader("Stage 1 Coverage & Feed Latency")
        st.dataframe(cov_tbl, width="stretch", hide_index=True)

    # ==================================================================
    # TAB 2: BEHAVIOR GRAPH & NODE ANALYSIS
    # ==================================================================
    with tab2:
        st.subheader("Multi-Entity Behavior Graph (Customer ↔ Device ↔ Network/IP ↔ Payee)")
        st.markdown(
            "Inspect **trusted historical relationships** (blue-grey edges) vs. **new, shared, or fraud-linked "
            "relationships** (red edges) directly from the uploaded session trail."
        )
        G = build_global_graph(sig, eum_df, sp_df, lab_df)

        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Total Graph Nodes", f"{G.number_of_nodes():,}")
        g2.metric("Total Graph Edges", f"{G.number_of_edges():,}")
        shared_devs = [n for n, a in G.nodes(data=True) if a.get("ntype") == "Device" and G.degree(n) >= 4]
        shared_payees = [n for n, a in G.nodes(data=True) if a.get("ntype") == "Payee" and G.degree(n) >= 3]
        g3.metric("Shared Devices (>=4 links)", len(shared_devs))
        g4.metric("Shared Payees (>=3 payers)", len(shared_payees))

        mode = st.radio(
            "Node Analysis Mode",
            ["1. Ego-Network by Session / Risk", "2. Organized Fraud Ring / Shared-Hub Clusters"],
            horizontal=True,
        )

        if mode.startswith("1."):
            top_dec = sheets["Top200_Test_Decisions"]
            f1, f2, f3 = st.columns([1.2, 1.5, 1])
            if has_labels:
                patterns = sorted(lab_df["fraud_type"].unique().tolist())
                with f1:
                    chosen_ftype = st.selectbox("Filter by Threat Pattern", patterns, index=0)
                sub_sids = lab_df[lab_df["fraud_type"] == chosen_ftype]["session_key"].head(120).tolist()
            else:
                with f1:
                    chosen_pat = st.selectbox("Filter by Matched Pattern", sorted(top_dec["matched_pattern"].unique().tolist()))
                sub_sids = top_dec[top_dec["matched_pattern"] == chosen_pat]["session_key"].tolist()

            with f2:
                chosen_sid = st.selectbox("Select Session", sub_sids)
            with f3:
                hops = st.slider("Graph Neighborhood Hops", min_value=1, max_value=2, value=2)

            if chosen_sid:
                ck_rows = sp_df[sp_df["session_key"] == chosen_sid]["customer_key"]
                if not ck_rows.empty:
                    ck_sel = str(ck_rows.iloc[0])
                    ego = nx.ego_graph(G, ck_sel, radius=hops) if ck_sel in G else nx.Graph()
                    if ego.number_of_nodes() > 60:
                        keep = {ck_sel}
                        for nbr in list(G.neighbors(ck_sel))[:15]:
                            keep.add(nbr)
                            for nbr2 in list(G.neighbors(nbr))[:4]:
                                keep.add(nbr2)
                        ego = G.subgraph(keep).copy()

                    st.plotly_chart(
                        plot_networkx_plotly(ego, focus_node=ck_sel, title=f"{hops}-Hop Behavior Graph: {ck_sel} (Session {chosen_sid})"),
                        width="stretch",
                    )

                    node_rows = []
                    for n, attrs in ego.nodes(data=True):
                        f_edges = sum(1 for _, _, ed in ego.edges(n, data=True) if ed.get("fraud_sessions", 0) > 0)
                        node_rows.append({
                            "node_id": n,
                            "entity_type": attrs.get("ntype"),
                            "global_connections": G.degree(n),
                            "subgraph_connections": ego.degree(n),
                            "fraud_linked_edges": f_edges,
                            "metadata": attrs.get("meta", ""),
                        })
                    st.markdown("**Node Centrality & Shared-Entity Risk Table**")
                    st.dataframe(pd.DataFrame(node_rows).sort_values("global_connections", ascending=False), width="stretch", hide_index=True)
        else:
            hub_nodes = sorted(
                [(n, a.get("ntype"), G.degree(n), a.get("meta", ""))
                 for n, a in G.nodes(data=True)
                 if a.get("ntype") in ("Device", "Payee", "Network/IP") and G.degree(n) >= 3],
                key=lambda x: -x[2],
            )
            hub_df = pd.DataFrame(hub_nodes, columns=["hub_node", "entity_type", "connected_entities", "metadata"])
            if hub_df.empty:
                st.info("No shared device/payee/IP hubs (>=3 connections) found in this dataset.")
            else:
                c_left, c_right = st.columns([1.2, 2.3])
                with c_left:
                    st.markdown("**Top Shared Hubs (Devices, Mule Payees & IPs)**")
                    st.dataframe(hub_df.head(30), width="stretch", hide_index=True, height=480)
                    selected_hub = st.selectbox("Inspect Hub Neighborhood", hub_df["hub_node"].head(30).tolist())
                with c_right:
                    if selected_hub:
                        hub_ego = nx.ego_graph(G, selected_hub, radius=1)
                        if hub_ego.number_of_nodes() > 55:
                            hub_ego = G.subgraph({selected_hub} | set(list(G.neighbors(selected_hub))[:50])).copy()
                        st.plotly_chart(
                            plot_networkx_plotly(hub_ego, focus_node=selected_hub, title=f"Shared Hub Cluster: {selected_hub} (Degree={G.degree(selected_hub)})"),
                            width="stretch",
                        )

    # ==================================================================
    # TAB 3: CUSTOMER PROFILE & THREE-LENS SESSION REPLAY
    # ==================================================================
    with tab3:
        top_dec = sheets["Top200_Test_Decisions"]
        st.subheader("Investigator Queue: Top 200 Highest-Risk Decision Points")
        pat_filter = st.multiselect(
            "Filter by Matched Threat Pattern",
            options=sorted(top_dec["matched_pattern"].unique().tolist()),
            default=sorted(top_dec["matched_pattern"].unique().tolist()),
        )
        filtered_top = top_dec[top_dec["matched_pattern"].isin(pat_filter)]
        st.dataframe(
            filtered_top[["session_key", "customer_key", "decision_point", "risk_score", "response_tier", "matched_pattern", "vendor_rec", "reasons", "fraud_type"]],
            width="stretch", hide_index=True, height=280,
        )

        if not filtered_top.empty:
            sel_idx = st.selectbox(
                "Inspect Session & Customer Profile in Detail",
                filtered_top.index.tolist(),
                format_func=lambda idx: f"{filtered_top.loc[idx, 'session_key']} | {filtered_top.loc[idx, 'decision_point']} | score={filtered_top.loc[idx, 'risk_score']} | {filtered_top.loc[idx, 'matched_pattern']}",
            )
            row_sel = filtered_top.loc[sel_idx]
            sid_sel = str(row_sel["session_key"])
            ck_sel = str(row_sel["customer_key"])

            col_p, col_s = st.columns([1.1, 1.4])
            with col_p:
                st.markdown(f"**Customer Behavior Profile (`{ck_sel}`)**")
                p_row = prof_df[prof_df["customer_key"] == ck_sel].T.reset_index()
                p_row.columns = ["Profile Attribute", "Learned Baseline Value"]
                st.dataframe(p_row, width="stretch", hide_index=True)

                st.markdown(f"**Decision Reasons (`{row_sel['response_tier']}`)**")
                for r_txt in str(row_sel["reasons"]).split("; "):
                    st.markdown(f"- {r_txt}")

            with col_s:
                st.markdown("**5-Ingredient Sub-Scores (Blueprint Fig. 7)**")
                sub_df = pd.DataFrame({
                    "Signal Dimension": ["Vs. Own History", "Vs. Peer Group", "Journey Path", "Client vs. Server", "Network & Graph"],
                    "Sub-Score (0-1)": [
                        row_sel["vs_own_history"], row_sel["vs_peer_group"],
                        row_sel["journey_path"], row_sel["client_vs_server"], row_sel["network_graph_links"],
                    ],
                })
                fig_sub = px.bar(
                    sub_df, x="Sub-Score (0-1)", y="Signal Dimension", orientation="h",
                    range_x=[0, 1.05], color="Sub-Score (0-1)", color_continuous_scale="Reds",
                    title=f"Decision Risk Score: {row_sel['risk_score']} ({row_sel['matched_pattern']})",
                )
                fig_sub.update_layout(height=320, showlegend=False)
                st.plotly_chart(fig_sub, width="stretch")

            st.markdown(f"**Three-Lens Event Timeline for Session `{sid_sel}`**")
            t1, t2, t3 = st.columns(3)
            with t1:
                st.markdown("##### 1. Glassbox (Screen Activity)")
                gb_cols = [c for c in ["event_ts", "screen", "dwell_ms", "hesitation_ms", "n_paste_fields", "tab_blur_count", "warning_dismissed"] if c in gb_df]
                st.dataframe(gb_df[gb_df["session_key"] == sid_sel][gb_cols], width="stretch", hide_index=True)
            with t2:
                st.markdown("##### 2. AppDynamics EUM (Device/Net/Req)")
                eum_cols = [c for c in ["request_ts", "endpoint", "device_model", "country", "network_type", "request_key"] if c in eum_df]
                st.dataframe(eum_df[eum_df["session_key"] == sid_sel][eum_cols], width="stretch", hide_index=True)
            with t3:
                st.markdown("##### 3. Splunk (Server Processing)")
                sp_cols = [c for c in ["event_ts", "event_type", "amount", "payment_type", "payee_id", "outcome", "request_key"] if c in sp_df]
                st.dataframe(sp_df[sp_df["session_key"] == sid_sel][sp_cols], width="stretch", hide_index=True)

    # ==================================================================
    # TAB 4: STATISTICAL GOVERNANCE, CALIBRATION, DRIFT & FAIRNESS
    # ==================================================================
    with tab4:
        st.subheader("Model Risk Management (MRM), Significance, Drift & Fairness Audit")
        st.dataframe(sheets["Statistical_Summary"], width="stretch", hide_index=True)

        g1, g2 = st.columns(2)
        with g1:
            cal_df = sheets["Calibration_Audit"]
            if not cal_df.empty:
                fig_cal = go.Figure()
                fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(dash="dash", color="gray")))
                fig_cal.add_trace(go.Scatter(
                    x=cal_df["mean_pred_prob"], y=cal_df["empirical_fraud_rate"],
                    mode="lines+markers", name="3-Lens Isotonic", line=dict(color="#1f3864", width=3),
                ))
                fig_cal.update_layout(title="Probability Calibration Curve (Held-Out Test)", xaxis_title="Predicted Probability", yaxis_title="Observed Fraud Rate", height=380)
                st.plotly_chart(fig_cal, width="stretch")
            else:
                st.info("Calibration curve is computed when `labels.csv` is provided.")

        with g2:
            drift_df = sheets["Drift_PSI_KS"]
            fig_dr = px.bar(
                drift_df, x="psi", y="feature", color="drift_status", orientation="h",
                title="Feature Distribution Drift (PSI: Earlier vs. Recent Traffic)",
                color_discrete_map={"STABLE": "#2ca02c", "MODERATE_SHIFT": "#e29a3b", "DRIFT_ALERT": "#d62728"},
            )
            fig_dr.add_vline(x=0.10, line_dash="dash", line_color="orange")
            fig_dr.add_vline(x=0.25, line_dash="dash", line_color="red")
            fig_dr.update_layout(height=380, yaxis_title="")
            st.plotly_chart(fig_dr, width="stretch")

        f1, f2 = st.columns(2)
        with f1:
            if not sheets["Fairness_Audit"].empty:
                st.markdown("**Fairness & Benign-Cohort Parity Audit**")
                st.dataframe(sheets["Fairness_Audit"], width="stretch", hide_index=True)
        with f2:
            if not sheets["Signal_Importance"].empty:
                st.markdown("**Top Signals (Permutation Importance)**")
                fig_imp = px.bar(sheets["Signal_Importance"], x="importance", y="signal", orientation="h", title="Top 15 Predictive Signals")
                fig_imp.update_layout(height=420, yaxis=dict(autorange="reversed"), yaxis_title="")
                st.plotly_chart(fig_imp, width="stretch")

        st.markdown("**Deterministic Blueprint Hard Rules (R1–R8)**")
        st.dataframe(sheets["Rules"], width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
