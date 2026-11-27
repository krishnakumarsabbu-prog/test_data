"""
CLI Runner for the Three-Lens Outlier Flow Analysis & Predictive/Statistical Pipeline.
Delegates all causal feature building, training, calibration, and statistical evaluation
to `outlier_flow.pipeline.run_full_pipeline` and writes Excel, PNG, JSON, and model artifacts.

Usage:
    py analyze_threelens.py
"""
from __future__ import annotations

import json
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from outlier_flow.pipeline import export_excel_bytes, run_full_pipeline

D = os.path.dirname(os.path.abspath(__file__)) + "/"


def main() -> None:
    gb = pd.read_csv(D + "glassbox_screens.csv", parse_dates=["event_ts"])
    eum = pd.read_csv(D + "eum_requests.csv", parse_dates=["request_ts"], keep_default_na=False)
    sp = pd.read_csv(D + "splunk_events.csv", parse_dates=["event_ts"], keep_default_na=False)
    ven = pd.read_csv(D + "vendor_decisions.csv", keep_default_na=False)
    prof = pd.read_csv(D + "customer_profile.csv")
    lab = pd.read_csv(D + "labels.csv")

    res = run_full_pipeline(gb=gb, eum=eum, sp=sp, prof=prof, ven=ven, lab=lab)
    sheets = res["sheets"]
    summary = res["summary"]

    if res["full_model"] is not None:
        with open(D + "model_artifact.pkl", "wb") as f:
            pickle.dump(res["full_model"], f)

    with open(D + "threelens_analysis.xlsx", "wb") as f:
        f.write(export_excel_bytes(sheets))

    with open(D + "executive_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Generate 4-panel Executive Chart
    abl_df = sheets["Lens_Ablation"]
    by_type_df = sheets["Recall_By_Fraud_Type"]
    cal_bins_df = sheets["Calibration_Audit"]
    cvs = sheets["Client_vs_Server"]
    cal_stats = res["cal_stats"]

    fig, ax = plt.subplots(2, 2, figsize=(16, 10))
    if not abl_df.empty:
        a_gbdt = abl_df[abl_df["model"].str.startswith("Calibrated GBDT")].copy()
        labels_short = ["Vendors\nonly", "+ Splunk\nProfile", "+ EUM\nHijack", "+ Glassbox\nJourney", "+ Client-vs-\nServer/Graph"]
        ax[0, 0].bar(labels_short, a_gbdt["pr_auc"], color=["#9aa5b1", "#7f9bbd", "#4c78a8", "#2f5a8a", "#1f3864"])
        v_pr = float(abl_df.loc[0, "pr_auc"])
        ax[0, 0].axhline(v_pr, ls="--", color="#c0392b", lw=1.2)
        ax[0, 0].text(0.05, v_pr + 0.02, f"Vendors today PR-AUC ({v_pr:.2f})", color="#c0392b", fontsize=9)
        for idx, v in enumerate(a_gbdt["pr_auc"]):
            ax[0, 0].text(idx, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
        ax[0, 0].set_ylim(0, 1.12)
        ax[0, 0].set_title("1. Predictive Lift by Lens (Calibrated PR-AUC, Held-Out Test)")
        ax[0, 0].set_ylabel("PR-AUC")

    if not by_type_df.empty:
        x = np.arange(len(by_type_df))
        bw = 0.22
        for j, (col, nm, cl) in enumerate([
            ("vendors_today", "Vendors today", "#9aa5b1"),
            ("rules_any", "Blueprint rules", "#e29a3b"),
            ("isolation_forest", "Isolation Forest", "#4c78a8"),
            ("three_lens_calibrated", "3-Lens Calibrated", "#1f3864"),
        ]):
            ax[0, 1].bar(x + (j - 1.5) * bw, by_type_df[col], bw, label=nm, color=cl)
        ax[0, 1].set_xticks(x)
        ax[0, 1].set_xticklabels([t.replace("_", "\n") for t in by_type_df["fraud_type"]], fontsize=8)
        ax[0, 1].set_ylim(0, 1.15)
        ax[0, 1].legend(fontsize=8, loc="lower left")
        ax[0, 1].set_title("2. Recall Across All 6 Blueprint Threat Patterns")

    if not cal_bins_df.empty:
        ax[1, 0].plot([0, 1], [0, 1], "--", color="#7f8c8d", label="Perfect calibration")
        ax[1, 0].plot(
            cal_bins_df["mean_pred_prob"], cal_bins_df["empirical_fraud_rate"], "o-", color="#1f3864", lw=2,
            label=f"3-Lens Isotonic (ECE={cal_stats.get('ece', 0):.4f})",
        )
        ax[1, 0].set_xlabel("Mean Predicted Fraud Probability")
        ax[1, 0].set_ylabel("Observed Fraud Rate")
        ax[1, 0].set_title("3. Probability Calibration Across Held-Out Test")
        ax[1, 0].legend(fontsize=9)

    pv = cvs.pivot(index="decision_point", columns="lens_pattern", values="actions").fillna(0)
    pv = pv.div(pv.sum(axis=1), axis=0)
    pv.plot(kind="barh", stacked=True, ax=ax[1, 1], color=["#1f3864", "#9aa5b1", "#e29a3b", "#c0392b"][:pv.shape[1]])
    ax[1, 1].set_title("4. Client-vs-Server Agreement by Decision Point")
    ax[1, 1].set_xlabel("Share of Server Actions")
    ax[1, 1].set_ylabel("")
    ax[1, 1].legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    plt.savefig(D + "threelens_analysis.png", dpi=140)
    plt.close(fig)

    pd.set_option("display.width", 240)
    pd.set_option("display.max_colwidth", 80)
    for title, key in [
        ("STAGE 1 COVERAGE & FEED LATENCY", "Source_Coverage"),
        ("PREDICTIVE ABLATION & BUSINESS METRICS (HELD-OUT TEST)", "Lens_Ablation"),
        ("STAGE 2 PILOT JOURNEY READOUT (Add Payee -> Zelle/Wire)", "Pilot_Journey_Readout"),
        ("RECALL BY FRAUD TYPE", "Recall_By_Fraud_Type"),
        ("DECISION POINT TIMING (EARLIEST INTERVENTION)", "Decision_Point_Timing"),
        ("5-TIER RESPONSE LADDER", "Response_Ladder"),
        ("FAIRNESS PARITY AUDIT", "Fairness_Audit"),
        ("DRIFT (PSI & KS)", "Drift_PSI_KS"),
        ("REAL-TIME SCORING LATENCY SLA", "Latency_SLA"),
    ]:
        df = sheets[key]
        if not df.empty:
            print(f"\n=== {title} ===")
            print(df.to_string(index=False))


if __name__ == "__main__":
    main()
