"""
AURALIS Model Performance View.
Displays empirical benchmark metrics, bootstrap confidence intervals,
threshold calibration disclosures, and explicit scientific disclosures.
Matches verified reports from reports/FINAL_EXPERIMENT_ANALYSIS.md and reports/CONFIDENCE_INTERVAL_ANALYSIS.md.
Renders pure HTML via render_html.
"""

from pathlib import Path
import pandas as pd
import streamlit as st

from components.cards import render_telemetry_card, render_scientific_callout
from components.icons import get_svg_icon
from components.html_utils import render_html
from inference import THRESHOLDS

ROOT_DIR = Path(__file__).resolve().parents[2]
REPORTS_DIR = ROOT_DIR / "reports"
EXP_A_REPORT_DIR = REPORTS_DIR / "exp_a"


def load_exp_a_metrics():
    metrics_path = EXP_A_REPORT_DIR / "metrics.csv"
    metrics = pd.read_csv(metrics_path)
    required = {
        "dataset", "section", "threshold", "roc_auc", "accuracy", "precision",
        "recall", "f1", "fpr", "tp", "tn", "fp", "fn", "n",
    }
    missing = required - set(metrics.columns)
    if missing:
        raise ValueError(f"Experiment A metrics are missing columns: {sorted(missing)}")
    if metrics.duplicated(["dataset", "section"]).any():
        raise ValueError("Experiment A metrics contain duplicate dataset/section rows")
    return metrics


def _metric_row(metrics, dataset, section):
    rows = metrics[(metrics["dataset"] == dataset) & (metrics["section"] == section)]
    if len(rows) != 1:
        raise ValueError(
            f"Expected one Experiment A metrics row for {dataset}/{section}, found {len(rows)}"
        )
    return rows.iloc[0]


def render_research_performance():
    """
    Renders the Model Performance & Benchmark Evaluation page.
    """
    exp_a_metrics = load_exp_a_metrics()
    target_macro = _metric_row(exp_a_metrics, "target_test", "macro")
    source_macro = _metric_row(exp_a_metrics, "source_test", "macro")

    st.markdown("### Model Benchmark Performance & Evaluation")
    st.markdown(
        "<p style='color:#94A3B8; margin-top:-6px; margin-bottom:14px; font-size:0.88rem;'>"
        "Experiment A held-out benchmark results on the MIMII DUE fan dataset. These aggregate results are separate "
        "from predictions on newly uploaded recordings; thresholds were calibrated on normal validation data."
        "</p>",
        unsafe_allow_html=True
    )

    # Explicit System Scope & Sensitivity Limitation Notice
    alert_icon = get_svg_icon('alert_triangle', 18, '#EF4444')
    scope_notice_html = f"""<div style="background:rgba(239, 68, 68, 0.06); border-left:3px solid #EF4444; border-radius:0 6px 6px 0; padding:16px 20px; margin-bottom:18px;">
    <div style="font-weight:700; color:#F87171; font-size:0.95rem; display:flex; align-items:center; gap:8px;">
        <span>{alert_icon}</span>
        <span>SYSTEM PERFORMANCE BOUNDARY & SCIENTIFIC DISCLOSURE</span>
    </div>
    <div style="color:#CBD5E1; font-size:0.86rem; line-height:1.6; margin-top:6px;">
        Experiment A achieved <b>{target_macro['recall']:.2%} target macro recall</b> and <b>{target_macro['fpr']:.2%} target macro FPR</b>
        at locked section-specific validation thresholds. It remains an <b>experimental acoustic anomaly detection prototype</b>,
        <b>not a validated predictive maintenance solution</b>. It provides unsupervised detection of generalized distribution shifts, 
        may miss anomalies, and does not classify failure modes, estimate remaining useful life (RUL), or predict impending breakdown.
    </div>
</div>"""
    render_html(scope_notice_html)

    # 5 Verified Core Metrics KPI Grid
    st.markdown("#### Target Test Split: Macro-Averaged Performance")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_telemetry_card(
            label="Macro ROC-AUC",
            value=f"{target_macro['roc_auc']:.4f}",
            subtext="Paired Δ vs baseline: +0.0249; 95% CI [-0.0065, +0.0567]",
            icon_name="performance",
            accent="cyan"
        )
    with col2:
        render_telemetry_card(
            label="Macro Recall",
            value=f"{target_macro['recall']:.2%}",
            subtext=f"{int(target_macro['tp'])}/300 held-out anomalies detected",
            icon_name="alert_triangle",
            accent="red"
        )
    with col3:
        render_telemetry_card(
            label="Macro Precision",
            value=f"{target_macro['precision']:.2%}",
            subtext="Held-out target benchmark",
            icon_name="check_circle",
            accent="amber"
        )
    with col4:
        render_telemetry_card(
            label="Macro F1-Score",
            value=f"{target_macro['f1']:.2%}",
            subtext="Held-out target benchmark",
            icon_name="activity",
            accent="default"
        )
    with col5:
        render_telemetry_card(
            label="Macro Accuracy",
            value=f"{target_macro['accuracy']:.2%}",
            subtext=f"Macro FPR {target_macro['fpr']:.2%}",
            icon_name="shield",
            accent="default"
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Comparative Model Benchmark Table
    st.markdown("#### Benchmark Comparison Across All Evaluated Architectures")
    st.markdown(
        "<p style='color:#64748B; font-size:0.8rem; margin-top:-6px;'>"
        "Experiment A is the current model. Other rows are retained as historical benchmark results."
        "</p>",
        unsafe_allow_html=True
    )

    historical = pd.read_csv(REPORTS_DIR / "FINAL_RESULTS.csv")
    historical = historical[historical["section"] == "macro"]
    historical_names = {
        "Section-specific MFCC CNN": "Original MFCC CNN (Historical baseline)",
        "MFCC frame-level P95": "MFCC frame-level P95 (Historical)",
        "MFCC + Isolation Forest": "MFCC + Isolation Forest (Historical)",
        "Section-specific Mel CNN": "Section-specific Mel CNN (Historical)",
        "Shared Mel CNN": "Shared Mel CNN (Historical)",
    }
    models_data = []
    for _, row in historical.iterrows():
        models_data.append({
            "Model Architecture": historical_names.get(
                row["experiment"], f"{row['experiment']} (Historical)"
            ),
            "Test Set": row["dataset"].replace("_", " ").title(),
            "ROC-AUC": row["roc_auc"],
            "Accuracy": f"{row['accuracy']:.2%}",
            "Precision": f"{row['precision']:.2%}",
            "Recall": f"{row['recall']:.2%}",
            "F1": f"{row['f1']:.2%}",
        })
    for dataset, macro in [("Source Test", source_macro), ("Target Test", target_macro)]:
        models_data.append({
            "Model Architecture": "Experiment A per-coefficient MFCC CNN (Current)",
            "Test Set": dataset,
            "ROC-AUC": macro["roc_auc"],
            "Accuracy": f"{macro['accuracy']:.2%}",
            "Precision": f"{macro['precision']:.2%}",
            "Recall": f"{macro['recall']:.2%}",
            "F1": f"{macro['f1']:.2%}",
        })
    st.dataframe(pd.DataFrame(models_data), use_container_width=True, hide_index=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Per-Section Breakdown Table
    col_sec1, col_sec2 = st.columns([1, 1])
    with col_sec1:
        st.markdown("#### Per-Section Performance (Target Test Split)")
        target_sections = exp_a_metrics[
            (exp_a_metrics["dataset"] == "target_test")
            & (exp_a_metrics["section"] != "macro")
        ]
        per_sec_data = [
            {
                "Section": row["section"],
                "ROC-AUC": row["roc_auc"],
                "Accuracy": f"{row['accuracy']:.2%}",
                "Precision": f"{row['precision']:.2%}",
                "Recall": f"{row['recall']:.2%}",
                "F1": f"{row['f1']:.2%}",
                "FPR": f"{row['fpr']:.2%}",
            }
            for _, row in target_sections.iterrows()
        ]
        per_sec_data.append({
            "Section": "Macro Mean",
            "ROC-AUC": target_macro["roc_auc"],
            "Accuracy": f"{target_macro['accuracy']:.2%}",
            "Precision": f"{target_macro['precision']:.2%}",
            "Recall": f"{target_macro['recall']:.2%}",
            "F1": f"{target_macro['f1']:.2%}",
            "FPR": f"{target_macro['fpr']:.2%}",
        })
        st.dataframe(pd.DataFrame(per_sec_data), use_container_width=True, hide_index=True)

    with col_sec2:
        st.markdown("#### Paired Bootstrap AUC Difference")
        paired_html = """<div style="background:#0E131F; border:1px solid #1E2638; border-radius:6px; padding:14px; font-size:0.84rem; color:#CBD5E1; line-height:1.6;">
    <div style="font-weight:600; color:#06B6D4; margin-bottom:4px;">
        Paired Comparison: Experiment A minus original baseline (Target Test)
    </div>
    <div style="font-family:'JetBrains Mono', monospace; font-size:0.88rem; margin-bottom:6px;">
        &bull; <strong>AUC Difference:</strong> <span style="color:#F59E0B;">+0.0249</span><br/>
        &bull; <strong>95% Paired Bootstrap CI:</strong> <span style="color:#F59E0B;">[-0.0065, +0.0567]</span>
    </div>
    <p style="color:#94A3B8; font-size:0.8rem; margin:0;">
        This interval describes the AUC difference, not a standalone Experiment A AUC confidence interval. It includes zero.
    </p>
</div>"""
        render_html(paired_html)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Experiment A is evaluated at its locked validation threshold only.
    st.markdown("#### Experiment A Locked Validation Operating Point")
    st.markdown(
        "<p style='color:#64748B; font-size:0.8rem; margin-top:-6px;'>"
        "Experiment A uses section-specific P95 thresholds calibrated on normal validation recordings; no test-set threshold sweep is used."
        "</p>",
        unsafe_allow_html=True
    )

    sens_data = [
        {
            "Validation Threshold": "P95 per section",
            "Threshold Policy": "Normal validation only",
            "Target Recall": f"{target_macro['recall']:.2%}",
            "Target Precision": f"{target_macro['precision']:.2%}",
            "Target F1": f"{target_macro['f1']:.2%}",
            "Target FPR": f"{target_macro['fpr']:.2%}",
            "FP": int(target_macro["fp"]),
            "FN": int(target_macro["fn"]),
            "TP": int(target_macro["tp"]),
            "TN": int(target_macro["tn"]),
        }
    ]
    st.dataframe(pd.DataFrame(sens_data), use_container_width=True, hide_index=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Experiment A report artifacts
    st.markdown("#### Empirical Evaluation Artifacts & Diagnostic Charts")
    
    report_tabs = st.tabs([
        "ROC Curves",
        "Confidence Intervals",
        "Confusion Matrices",
        "Score Distributions",
        "Threshold Calibration"
    ])

    with report_tabs[0]:
        img_path = EXP_A_REPORT_DIR / "roc_curves.png"
        if img_path.exists():
            st.image(str(img_path), caption="Experiment A ROC curves on source and target tests", use_container_width=True)

    with report_tabs[1]:
        st.markdown(
            "Experiment A minus original baseline target macro ROC-AUC difference: "
            "**+0.0249**, paired 95% CI **[-0.0065, +0.0567]**. "
            "This is an interval for the paired difference, not for Experiment A's AUC alone."
        )

    with report_tabs[2]:
        img_path = EXP_A_REPORT_DIR / "confusion_matrices.png"
        if img_path.exists():
            st.image(str(img_path), caption="Experiment A target-test confusion matrices at locked P95 thresholds", use_container_width=True)

    with report_tabs[3]:
        img_path = EXP_A_REPORT_DIR / "score_distributions.png"
        if img_path.exists():
            st.image(str(img_path), caption="Experiment A target-test scores by benchmark reference class", use_container_width=True)

    with report_tabs[4]:
        threshold_data = [
            {
                "Section": section,
                "Locked P95 Threshold": f"{threshold:.8f}",
                "Validation Normals": 101,
                "Observed Validation FPR": "4.95%",
            }
            for section, threshold in THRESHOLDS.items()
        ]
        st.dataframe(pd.DataFrame(threshold_data), use_container_width=True, hide_index=True)

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Detailed Explanation of Scientific Limitations
    st.markdown("#### Scientific Analysis of Detection Limitations")
    limitations_html = f"""<div style="background:#0E131F; border:1px solid #1E2638; border-radius:8px; padding:18px; font-size:0.86rem; color:#CBD5E1; line-height:1.65;">
    <div style="font-weight:600; color:#06B6D4; font-size:0.95rem; margin-bottom:8px;">
        Experiment A target macro recall is {target_macro['recall']:.2%} at locked P95 thresholds.
    </div>
    <p>
        1. <strong>Mean Pooling Dilution Across 10-Second Clips:</strong> The Autoencoder calculates average reconstruction error 
        across the entire 10-second recording. Many physical machinery defects exhibit brief, transient clicks, periodic friction, 
        or intermittent rubbing. Averaging over 626 temporal frames dilutes localized high-error spikes against the predominantly normal baseline noise.
    </p>
    <p>
        2. <strong>Acoustic Domain Shift (Source vs. Target):</strong> The MIMII DUE dataset benchmarks domain adaptation. 
        Target test recordings introduce shifts in ambient factory background noise, operational motor load, and microphone distance. 
        Because the autoencoder was trained strictly on normal recordings from the source domain, healthy sounds in the target domain 
        experience subtle distribution shifts that overlap with minor anomalies.
    </p>
    <p>
        3. <strong>Normal-Only Validation Constraint:</strong> The recorded validation evaluation had 
        5/101 normals per section above the P95 threshold (4.95%). 
        This validation calibration does not guarantee the same rate or high anomaly recall on held-out domains.
    </p>
    <p style="margin-bottom:0;">
        <strong>Industrial Recommendation:</strong> For production-grade predictive maintenance, this acoustic detector should be coupled 
        with multi-modal vibration accelerometers, thermal infrared telemetry, and temporal frame-level peak anomaly detection.
    </p>
</div>"""
    render_html(limitations_html)
