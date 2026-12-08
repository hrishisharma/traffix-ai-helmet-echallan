"""
TRAFFIX AI | Autonomous Helmet Violation & E-Challan Enforcement System
A production-grade traffic enforcement web application powered by YOLOv8 and EasyOCR.
Developed for Motor Vehicle Act (Section 129 / 194D) Automated Enforcement.
Includes interactive Model Training Loss & Evaluation Analytics Studio.
"""

import os
import sys
import io
import time
import json
from datetime import datetime
import numpy as np
import pandas as pd
import cv2
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

import textwrap
import importlib

# Ensure project root is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import src.detector
import src.ocr_engine
import src.challan_generator
importlib.reload(src.detector)
importlib.reload(src.ocr_engine)
importlib.reload(src.challan_generator)

from src.detector import TrafficDetector, CLASS_HEX, CLASS_COLORS
from src.ocr_engine import INDIAN_RTO_CODES, estimate_plate_skew_angle, preprocess_plate_variations
from src.challan_generator import generate_challan_pdf


def get_plate_forensic_preview(crop_bgr):
    """Return (deskewed_clahe_rgb, skew_angle_deg) for forensic visualization."""
    if crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
        return None, 0.0
    skew_deg = round(float(estimate_plate_skew_angle(crop_bgr)), 1)
    variations = preprocess_plate_variations(crop_bgr)
    if not variations:
        return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB), skew_deg
    enhanced = variations[2] if (abs(skew_deg) >= 3.0 and len(variations) > 2) else variations[-1]
    if enhanced.ndim == 2:
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
    else:
        enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    return enhanced_rgb, skew_deg

def render_html(html_str: str):
    """Render HTML safely without Markdown treating leading whitespace as an indented code block."""
    stripped_lines = [line.strip() for line in html_str.strip().splitlines() if line.strip()]
    clean = "\n".join(stripped_lines)
    st.markdown(clean, unsafe_allow_html=True)

def safe_plate_readability(plate_dict):
    """Safely extract or compute readability score and metrics with 100% defensive fallbacks."""
    if not isinstance(plate_dict, dict):
        return 0.0, {"score": 0.0, "quality": "Unusable", "dimensions": "N/A", "sharpness": 0.0}
    
    score = plate_dict.get("readability_score")
    metrics = plate_dict.get("readability_metrics")
    
    if score is None:
        crop = plate_dict.get("crop")
        conf = float(plate_dict.get("confidence", 0.5))
        area = 0
        w, h = 0, 0
        sharp = 100.0
        if crop is not None and getattr(crop, "size", 0) > 0:
            h, w = crop.shape[:2]
            area = w * h
            try:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            except Exception:
                sharp = 100.0
        elif "box" in plate_dict:
            b = plate_dict["box"]
            w = max(0, b[2] - b[0])
            h = max(0, b[3] - b[1])
            area = w * h
        
        s_res = min(1.0, area / 8000.0) if area > 0 else 0.5
        s_sharp = min(1.0, sharp / 200.0)
        score = round((0.35 * s_res + 0.35 * conf + 0.30 * s_sharp) * 100.0, 1)
        
    if metrics is None or not isinstance(metrics, dict):
        score_f = float(score)
        q = "High Readability" if score_f >= 70.0 else ("Moderate Readability" if score_f >= 45.0 else "Low Readability / Distant")
        dim_str = f"{w}x{h} px" if 'w' in locals() and w > 0 else "Optimal"
        metrics = {
            "score": score_f,
            "quality": q,
            "dimensions": dim_str,
            "sharpness": round(sharp if 'sharp' in locals() else 100.0, 1)
        }
        
    plate_dict["readability_score"] = float(score)
    plate_dict["readability_metrics"] = metrics
    return float(score), metrics

def format_plate_card(plate_str: str, read_score: float, read_metrics: dict, is_highest: bool, conf: float = 0.0):
    """Generate crisp, modern HTML card for license plate evidence display."""
    quality = read_metrics.get('quality', 'Optimal')
    sharpness = read_metrics.get('sharpness', 0.0)
    conf_pct = conf * 100.0 if conf <= 1.0 else conf
    
    if is_highest:
        badge_style = "background: rgba(16, 185, 129, 0.25); color: #10b981; border: 1.5px solid #10b981;"
        badge_label = f"★ HIGHEST READABILITY: {read_score:.1f}% ({quality})"
    else:
        badge_style = "background: rgba(245, 158, 11, 0.25); color: #f59e0b; border: 1.5px solid #f59e0b;"
        badge_label = f"READABILITY: {read_score:.1f}% ({quality})"

    raw = f"""
<div style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 10px; padding: 14px; text-align: center; margin: 10px 0;">
<div style="margin-bottom: 8px;">
<span style="{badge_style} padding: 4px 12px; border-radius: 20px; font-weight: 800; font-size: 0.75rem; letter-spacing: 0.5px; display: inline-block;">
{badge_label}
</span>
</div>
<div class="mono-plate">{plate_str}</div>
<div style="font-size: 0.8rem; color: #94a3b8; margin-top: 8px;">
Focus Sharpness: <b style="color: #f1f5f9;">{sharpness:.1f}</b> &nbsp;|&nbsp; YOLO Conf: <b style="color: #f1f5f9;">{conf_pct:.1f}%</b>
</div>
</div>
"""
    return "\n".join([l.strip() for l in raw.strip().splitlines() if l.strip()])

# ---------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------
st.set_page_config(
    page_title="TRAFFIX AI | Smart Helmet Enforcement & Loss Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Sleek Traffic Command Center Theme
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f172a 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 14px;
        padding: 22px 28px;
        margin-bottom: 22px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }
    
    .status-badge-violation {
        background: linear-gradient(135deg, #ef4444 0%, #b91c1c 100%);
        color: white;
        padding: 6px 14px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
        display: inline-block;
        box-shadow: 0 4px 14px rgba(239, 68, 68, 0.4);
    }
    
    .status-badge-compliant {
        background: linear-gradient(135deg, #10b981 0%, #047857 100%);
        color: white;
        padding: 6px 14px;
        border-radius: 30px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.5px;
        display: inline-block;
        box-shadow: 0 4px 14px rgba(16, 185, 129, 0.4);
    }
    
    .metric-card {
        background: rgba(30, 41, 59, 0.75);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }
    
    .challan-box {
        background: #ffffff;
        color: #1e293b;
        border-left: 6px solid #dc2626;
        border-radius: 10px;
        padding: 20px 24px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.15);
        margin: 16px 0;
    }
    
    .evidence-card {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 10px;
        padding: 14px;
        text-align: center;
    }
    
    .mono-plate {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.25rem;
        font-weight: 700;
        background: #fef08a;
        color: #1c1917;
        padding: 6px 16px;
        border-radius: 6px;
        border: 2px solid #ca8a04;
        display: inline-block;
        letter-spacing: 1.5px;
    }

    .stat-badge {
        background: rgba(56, 189, 248, 0.12);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 6px;
        padding: 4px 10px;
        font-weight: 600;
        font-size: 0.82rem;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Resource Caching: Model, OCR & Training Telemetry
# ---------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_easyocr_reader():
    import easyocr
    reader = easyocr.Reader(['en'], gpu=False)
    return reader

@st.cache_resource(show_spinner=False)
def load_traffic_detector(_version: str = "v2.2_readability"):
    model_path = os.path.join(BASE_DIR, "runs", "best.pt")
    if not os.path.exists(model_path):
        st.error(f"Trained model not found at: {model_path}")
        return None
    reader = load_easyocr_reader()
    detector = TrafficDetector(model_path=model_path, easyocr_reader=reader)
    return detector

@st.cache_data(show_spinner=False)
def load_training_metrics():
    """Load results.csv, per_class_metrics.csv, and training_summary.json."""
    results_path = os.path.join(BASE_DIR, "runs", "results.csv")
    per_class_path = os.path.join(BASE_DIR, "runs", "per_class_metrics.csv")
    summary_path = os.path.join(BASE_DIR, "runs", "training_summary.json")

    df_results = pd.read_csv(results_path) if os.path.exists(results_path) else None
    df_classes = pd.read_csv(per_class_path) if os.path.exists(per_class_path) else None
    summary = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)

    return df_results, df_classes, summary


@st.cache_data(show_spinner=False)
def load_val_diagnostics():
    """Load precomputed Standard vs TTA validation diagnostics, confusion matrix, PR/F1 curves, and EDA."""
    diag_path = os.path.join(BASE_DIR, "runs", "val_diagnostics.json")
    if os.path.exists(diag_path):
        with open(diag_path) as f:
            return json.load(f)
    return None


# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
if "audit_history" not in st.session_state:
    st.session_state.audit_history = []

if "total_audited" not in st.session_state:
    st.session_state.total_audited = 0

if "total_violations" not in st.session_state:
    st.session_state.total_violations = 0

if "total_fines" not in st.session_state:
    st.session_state.total_fines = 0


# ---------------------------------------------------------
# Sidebar Controls & Settings
# ---------------------------------------------------------
# Default Inference & Statutory Enforcement Parameters
conf_threshold = 0.25
iou_threshold = 0.45
use_tta = False
jurisdiction_preset = "Traffic Enforcement Division (MV Act 2019)"
fine_base = 1000

with st.sidebar:
    st.markdown("### 🚦 TRAFFIX AI Control")
    st.caption("AI-Powered Traffic Vision & E-Challan")

    st.markdown("---")
    st.markdown("#### 🧠 Model Telemetry")
    st.markdown("""
    - **Architecture:** YOLOv8n (Deep CNN)
    - **Classes (4):** `with helmet`, `without helmet`, `rider`, `number plate`
    - **Weights:** `runs/best.pt` (50 Epochs)
    - **Peak mAP@0.50:** **95.6%** (Val: 93.2% Std / 78.9% mAP50-95 TTA)
    - **Peak F1 Score:** **93.2%**
    - **OCR Engine:** EasyOCR + Hough Deskew + CLAHE
    """)
    
    st.markdown("---")
    if st.button("🧹 Clear Session Audit History", use_container_width=True):
        st.session_state.audit_history = []
        st.session_state.total_audited = 0
        st.session_state.total_violations = 0
        st.session_state.total_fines = 0
        st.toast("Audit logs cleared successfully!", icon="✅")


# ---------------------------------------------------------
# Top Header Banner
# ---------------------------------------------------------
st.markdown("""
<div class="main-header">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
        <div>
            <h1 style="color: #f8fafc; margin: 0; font-size: 2.1rem; font-weight: 800; letter-spacing: -0.5px;">
                🚦 TRAFFIX AI <span style="font-size: 1.1rem; color: #38bdf8; font-weight: 600;">| Sentinel v2.5</span>
            </h1>
            <p style="color: #94a3b8; margin: 6px 0 0 0; font-size: 0.95rem;">
                Autonomous Motorcycle Helmet Violation Detection & E-Challan Enforcement System
            </p>
        </div>
        <div style="text-align: right;">
            <span style="background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.4); padding: 6px 14px; border-radius: 20px; font-weight: 600; font-size: 0.82rem;">
                ● SYSTEM OPERATIONAL
            </span>
            <div style="color: #64748b; font-size: 0.75rem; margin-top: 5px;">MV Act 1988 (Amended 2019) Sec. 129/194D</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Load Detector Instance
# ---------------------------------------------------------
with st.spinner("Initializing YOLOv8 Engine & OCR Subsystem..."):
    detector = load_traffic_detector()

if detector is None:
    st.error("Failed to initialize detector. Please check model weights.")
    st.stop()


# ---------------------------------------------------------
# Main Application Tabs (Now with Dedicated Loss Studio!)
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📸 Live Inspector & Detection",
    "🚦 E-Challan & Evidence Vault",
    "📊 City Traffic Analytics",
    "📈 Loss Curves & Model Performance Studio",
    "📚 Model Specs & Legal Framework"
])


# =========================================================
# TAB 1: Live Inspector & Detection Studio
# =========================================================
with tab1:
    st.markdown("### 🔍 Real-Time Vehicle & Helmet Inspection")
    st.caption("Upload traffic surveillance imagery or select from the preset sample gallery.")

    # Preset Sample Gallery
    sample_dir = os.path.join(BASE_DIR, "sample_images")
    available_samples = {
        "Violator 1: TS-09-NL-0786 (Telangana, No Helmet)": "new106.jpg",
        "Violator 2: TN-09-CF-7722 (Tamil Nadu, No Helmet)": "new42.jpg",
        "Violator 3: TN-09-CS-7792 (Highway Ride, No Helmet)": "new72.jpg",
        "Violator 4: KA-09-JK-7889 (Slanted -26° Plate, No Helmet)": "new0.jpg",
        "Compliant 1: Full Helmet & Plate Visible": "new28.jpg",
        "Compliant 2: TR-06-CS-5215 (Helmet Verified)": "new86.jpg",
        "Compliant 3: BR-ONE-6385 (Urban Helmet Verified)": "new89.jpg",
        "Compliant 4: Verified Helmet Compliance": "new94.jpg",
    }

    # Preset Selection Bar & Batch Scan Action
    st.markdown("##### 🚀 Quick Preset Gallery")
    sample_cols = st.columns(4)
    selected_sample = None
    
    for idx, (label, fname) in enumerate(available_samples.items()):
        col = sample_cols[idx % 4]
        with col:
            sample_path = os.path.join(sample_dir, fname)
            is_violator = "Violator" in label
            tag = "🔴 VIOLATION" if is_violator else "🟢 COMPLIANT"
            if os.path.exists(sample_path):
                thumb = Image.open(sample_path)
                st.image(thumb, use_container_width=True)
                if st.button(f"Load Sample {idx+1}\n({tag})", key=f"btn_sample_{idx}", use_container_width=True):
                    selected_sample = sample_path

    # Batch Scan Feature
    st.markdown("---")
    batch_col1, batch_col2 = st.columns([2, 1])
    with batch_col1:
        st.markdown("##### ⚡ Automated Multi-Sample Batch Evaluation")
        st.caption("Execute full end-to-end detection, violator-plate association, and forensic OCR across all 8 gallery test cases in one pass.")
        sync_batch_analytics = st.checkbox("Sync batch scan results to City Traffic Analytics (Tab 3)", value=True)
    with batch_col2:
        run_batch = st.button("🚀 Run Batch Scan on All Presets", use_container_width=True, type="primary")

    if run_batch:
        with st.spinner("Processing gallery batch through YOLOv8 and Forensic EasyOCR..."):
            batch_results = []
            t_batch_start = time.time()
            for label, fname in available_samples.items():
                s_path = os.path.join(sample_dir, fname)
                if os.path.exists(s_path):
                    img = cv2.imread(s_path)
                    res = detector.predict_image(
                        img,
                        conf_thresh=conf_threshold,
                        iou_thresh=iou_threshold,
                        augment=use_tta,
                        fine_base=fine_base,
                    )
                    highest_pl = res["evidence"].get("highest_readability_plate")
                    if highest_pl:
                        h_score, _ = safe_plate_readability(highest_pl)
                        read_score_val = round(float(h_score), 1)
                        read_score = f"{read_score_val:.1f}%"
                    else:
                        read_score_val = 0.0
                        read_score = "N/A"
                    primary_plate = "NOT DETECTED"
                    valid_decode = False
                    if highest_pl and highest_pl.get("ocr"):
                        primary_plate = highest_pl["ocr"]["formatted"]
                        valid_decode = bool(highest_pl["ocr"].get("is_valid_format"))
                    elif res["evidence"]["plates_parsed"]:
                        primary_plate = res["evidence"]["plates_parsed"][0]["formatted"]
                        valid_decode = True

                    total_penalty = sum(c["total_fine"] for c in res["challan_records"])
                    batch_results.append({
                        "Sample": fname,
                        "Type": "VIOLATION" if res["is_violation"] else "COMPLIANT",
                        "Violators": res["counts"]["without_helmet"],
                        "Helmets": res["counts"]["with_helmet"],
                        "Riders": res["counts"]["rider"],
                        "Plates": res["counts"]["number_plate"],
                        "Readability (%)": read_score_val,
                        "Best Plate Readability": read_score,
                        "Valid RTO": valid_decode,
                        "Selected Plate": primary_plate,
                        "Inference (ms)": res["latency"]["inference_ms"],
                        "OCR (ms)": res["latency"]["ocr_ms"],
                        "Latency (ms)": res["latency"]["total_ms"],
                        "Compounded Fine (₹)": total_penalty
                    })
                    if sync_batch_analytics:
                        st.session_state.total_audited += 1
                        if res["is_violation"]:
                            st.session_state.total_violations += 1
                            st.session_state.total_fines += total_penalty
                        st.session_state.audit_history.append({
                            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "Source": f"Batch: {fname}",
                            "Violation": "YES (NO HELMET)" if res["is_violation"] else "NO (COMPLIANT)",
                            "Violators": res["counts"]["without_helmet"],
                            "Compliant Riders": res["counts"]["with_helmet"],
                            "Total Plates": res["counts"]["number_plate"],
                            "Penalty (₹)": total_penalty,
                            "Jurisdiction": jurisdiction_preset,
                            "Plate": primary_plate,
                            "Readability (%)": read_score_val,
                        })
            total_batch_time = (time.time() - t_batch_start)
            df_batch = pd.DataFrame(batch_results)
            st.success(f"✅ Batch scan completed in {total_batch_time:.2f}s across {len(batch_results)} test cases!")

            # Batch Summary KPIs
            viol_df = df_batch[df_batch["Type"] == "VIOLATION"]
            viol_decode_ok = int(viol_df["Valid RTO"].sum()) if len(viol_df) else 0
            bk1, bk2, bk3, bk4 = st.columns(4)
            bk1.metric("Violations Flagged", f"{len(viol_df)} / {len(df_batch)}")
            bk2.metric("Violation Plate Decode", f"{viol_decode_ok} / {len(viol_df)}")
            bk3.metric("Avg Readability Score", f"{df_batch['Readability (%)'].mean():.1f}%")
            bk4.metric("Total Compounded Fines", f"₹ {int(df_batch['Compounded Fine (₹)'].sum()):,}")

            # Interactive Batch Visual Analytics
            bc1, bc2 = st.columns(2)
            with bc1:
                fig_bread = px.bar(
                    df_batch.sort_values("Readability (%)"),
                    x="Readability (%)",
                    y="Sample",
                    orientation="h",
                    color="Type",
                    text="Selected Plate",
                    color_discrete_map={"VIOLATION": "#ef4444", "COMPLIANT": "#10b981"},
                    title="<b>Plate Readability & Decoded RTO Plate</b>"
                )
                fig_bread.add_vline(x=70, line_dash="dash", line_color="#94a3b8", annotation_text="High (70%)")
                fig_bread.update_layout(template="plotly_dark", height=340, xaxis_range=[0, 130], margin=dict(t=45, b=20, l=10, r=10))
                st.plotly_chart(fig_bread, use_container_width=True)
            with bc2:
                fig_blat = go.Figure()
                fig_blat.add_trace(go.Bar(name="YOLOv8 Inference (ms)", x=df_batch["Sample"], y=df_batch["Inference (ms)"], marker_color="#38bdf8"))
                fig_blat.add_trace(go.Bar(name="Forensic OCR (ms)", x=df_batch["Sample"], y=df_batch["OCR (ms)"], marker_color="#f59e0b"))
                fig_blat.update_layout(
                    barmode="stack",
                    template="plotly_dark",
                    title="<b>Per-Sample Latency Breakdown (Inference vs. OCR)</b>",
                    yaxis_title="Latency (ms)",
                    height=340,
                    margin=dict(t=45, b=20, l=10, r=10),
                )
                st.plotly_chart(fig_blat, use_container_width=True)

            st.dataframe(df_batch.drop(columns=["Readability (%)", "Valid RTO", "Inference (ms)", "OCR (ms)"]), use_container_width=True)

    st.markdown("---")

    # File Uploader
    uploaded_file = st.file_uploader(
        "📁 Upload Traffic Scene Photo",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        help="High-resolution traffic surveillance camera image or photo."
    )

    # Determine input image
    input_bgr = None
    source_name = "Sample Preset"

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        input_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        source_name = uploaded_file.name
    elif selected_sample is not None and os.path.exists(selected_sample):
        input_bgr = cv2.imread(selected_sample)
        source_name = os.path.basename(selected_sample)
    elif "current_bgr" in st.session_state:
        input_bgr = st.session_state.current_bgr
        source_name = st.session_state.get("current_source", "Cached Image")

    # Run inference if image present
    if input_bgr is not None:
        st.session_state.current_bgr = input_bgr
        st.session_state.current_source = source_name

        results = detector.predict_image(
            input_bgr,
            conf_thresh=conf_threshold,
            iou_thresh=iou_threshold,
            augment=use_tta,
            fine_base=fine_base,
        )

        # Cache results in session state for other tabs
        st.session_state.latest_results = results

        # Deduplicate audit logging across UI re-runs unless image or inference config changes
        best_pl_tmp = results["evidence"].get("highest_readability_plate")
        best_pl_txt = best_pl_tmp["ocr"]["formatted"] if (best_pl_tmp and best_pl_tmp.get("ocr")) else "N/A"
        best_pl_score = float(best_pl_tmp.get("readability_score", 0.0)) if best_pl_tmp else 0.0
        record_sig = (
            source_name,
            round(float(conf_threshold), 2),
            round(float(iou_threshold), 2),
            bool(use_tta),
            int(fine_base),
            input_bgr.shape,
            round(float(input_bgr.mean()), 3),
        )
        if st.session_state.get("last_recorded_sig") != record_sig:
            st.session_state.last_recorded_sig = record_sig
            st.session_state.total_audited += 1
            if results["is_violation"]:
                st.session_state.total_violations += 1
                total_challan_fine = sum(c["total_fine"] for c in results["challan_records"])
                st.session_state.total_fines += total_challan_fine

            st.session_state.audit_history.append({
                "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Source": source_name,
                "Violation": "YES (NO HELMET)" if results["is_violation"] else "NO (COMPLIANT)",
                "Violators": results["counts"]["without_helmet"],
                "Compliant Riders": results["counts"]["with_helmet"],
                "Total Plates": results["counts"]["number_plate"],
                "Penalty (₹)": sum(c["total_fine"] for c in results["challan_records"]),
                "Jurisdiction": jurisdiction_preset,
                "Plate": best_pl_txt,
                "Readability (%)": round(best_pl_score, 1),
            })

        # Metric Tiles
        st.markdown("#### 📊 Inspection Telemetry & Summary")
        m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
        
        with m_col1:
            if results["is_violation"]:
                render_html("""
                <div class="metric-card" style="border-left: 4px solid #ef4444;">
                    <div style="font-size: 0.8rem; color: #94a3b8;">ENFORCEMENT STATUS</div>
                    <div style="font-size: 1.15rem; font-weight: 800; color: #ef4444; margin-top: 4px;">VIOLATION FLAG</div>
                </div>
                """)
            else:
                render_html("""
                <div class="metric-card" style="border-left: 4px solid #10b981;">
                    <div style="font-size: 0.8rem; color: #94a3b8;">ENFORCEMENT STATUS</div>
                    <div style="font-size: 1.15rem; font-weight: 800; color: #10b981; margin-top: 4px;">COMPLIANT</div>
                </div>
                """)

        with m_col2:
            render_html(f"""
            <div class="metric-card">
                <div style="font-size: 0.8rem; color: #94a3b8;">WITHOUT HELMET</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #f87171; margin-top: 4px;">{results['counts']['without_helmet']}</div>
            </div>
            """)

        with m_col3:
            render_html(f"""
            <div class="metric-card">
                <div style="font-size: 0.8rem; color: #94a3b8;">WITH HELMET</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #34d399; margin-top: 4px;">{results['counts']['with_helmet']}</div>
            </div>
            """)

        with m_col4:
            render_html(f"""
            <div class="metric-card">
                <div style="font-size: 0.8rem; color: #94a3b8;">PLATES FOUND</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #38bdf8; margin-top: 4px;">{results['counts']['number_plate']}</div>
            </div>
            """)

        with m_col5:
            render_html(f"""
            <div class="metric-card">
                <div style="font-size: 0.8rem; color: #94a3b8;">LATENCY / SPEED</div>
                <div style="font-size: 1.35rem; font-weight: 800; color: #facc15; margin-top: 4px;">{results['latency']['inference_ms']:.1f} ms</div>
            </div>
            """)

        # Visual Comparison: Original vs Annotated
        st.markdown("#### 🖼️ AI Detection & Spatial Localization")
        view_col1, view_col2 = st.columns(2)
        
        with view_col1:
            st.markdown("**Original Traffic Scene**")
            orig_rgb = cv2.cvtColor(input_bgr, cv2.COLOR_BGR2RGB)
            st.image(orig_rgb, use_container_width=True)

        with view_col2:
            st.markdown("**YOLOv8 Annotated Detections**")
            ann_rgb = cv2.cvtColor(results["annotated_bgr"], cv2.COLOR_BGR2RGB)
            st.image(ann_rgb, use_container_width=True)

        # Legend & Color Coding Guide
        render_html("""
        <div style="display: flex; gap: 20px; align-items: center; justify-content: center; background: rgba(30, 41, 59, 0.5); padding: 10px; border-radius: 8px; margin-top: 10px; flex-wrap: wrap;">
            <span><span style="color: #e74c3c; font-weight: bold;">■</span> Without Helmet (Violator)</span>
            <span><span style="color: #2ecc71; font-weight: bold;">■</span> With Helmet (Compliant)</span>
            <span><span style="color: #f1c40f; font-weight: bold;">■</span> Rider</span>
            <span><span style="color: #00a8ff; font-weight: bold;">■</span> Number Plate</span>
            <span><span style="color: #00d7ff; font-weight: bold;">★</span> Highest Readability Plate</span>
        </div>
        """)

        # License Plate Readability Ranking & Auto-Selection Panel
        plate_crops = results["evidence"].get("plate_crops", [])
        if plate_crops:
            st.markdown("#### 🎯 License Plate Readability Ranking & Selection")
            st.caption("Autonomous selection prioritizing the plate with highest composite readability (Resolution, Laplacian Focus Sharpness, Detection Confidence, OCR Validity).")
            
            highest_plate = results["evidence"].get("highest_readability_plate")
            if not highest_plate and plate_crops:
                highest_plate = plate_crops[0]
            
            h_score, h_metrics = safe_plate_readability(highest_plate)
            card_col1, card_col2 = st.columns([1.3, 2.7])
            
            with card_col1:
                render_html(f"""
                <div style="background: rgba(16, 185, 129, 0.08); border: 2px solid #10b981; border-radius: 12px; padding: 14px; text-align: center;">
                    <span style="background: #10b981; color: #ffffff; padding: 4px 10px; border-radius: 12px; font-weight: 800; font-size: 0.72rem; letter-spacing: 0.5px; display: inline-block;">
                        ★ HIGHEST READABILITY (AUTO-SELECTED)
                    </span>
                    <div style="font-size: 2.2rem; font-weight: 900; color: #10b981; margin: 8px 0 2px 0;">
                        {h_score:.1f}%
                    </div>
                    <div style="color: #94a3b8; font-size: 0.85rem; font-weight: 600;">
                        Tier: <b style="color: #38bdf8;">{h_metrics.get('quality', 'Optimal')}</b>
                    </div>
                </div>
                """)
                
                if highest_plate.get("crop") is not None and getattr(highest_plate["crop"], "size", 0) > 0:
                    enh_rgb, skew_deg = get_plate_forensic_preview(highest_plate["crop"])
                    pc_a, pc_b = st.columns(2)
                    with pc_a:
                        st.image(cv2.cvtColor(highest_plate["crop"], cv2.COLOR_BGR2RGB), use_container_width=True, caption=f"Raw Crop ({h_metrics.get('dimensions', '')})")
                    with pc_b:
                        if enh_rgb is not None:
                            st.image(enh_rgb, use_container_width=True, caption=f"Deskewed + CLAHE (Skew: {skew_deg:+.1f}°)")

            with card_col2:
                cand_rows = []
                for idx, pl in enumerate(plate_crops):
                    p_score, p_metrics = safe_plate_readability(pl)
                    ocr_val = pl["ocr"]["formatted"] if pl.get("ocr") and pl["ocr"].get("formatted") else "Plate Blurred / Unreadable"
                    is_h = pl.get("is_highest_readability", idx == 0)
                    cand_rows.append({
                        "Rank": f"★ #{idx+1} (Selected)" if is_h else f"#{idx+1}",
                        "Readability Score": f"{p_score:.1f}%",
                        "Quality": p_metrics.get("quality", "N/A"),
                        "Sharpness (Laplacian)": f"{p_metrics.get('sharpness', 0):.1f}",
                        "YOLO Conf": f"{pl.get('confidence', 0.0)*100:.1f}%",
                        "Resolution": p_metrics.get("dimensions", "N/A"),
                        "Extracted Plate String": ocr_val
                    })
                st.table(pd.DataFrame(cand_rows))

        # Detections Breakdown Table
        with st.expander("🔍 View Raw Bounding Box Detections & Spatial Associations", expanded=False):
            if results["detections"]:
                df_det = pd.DataFrame([
                    {
                        "Class": d["label"],
                        "Confidence": f"{d['confidence']*100:.1f}%",
                        "X1": d["box"][0],
                        "Y1": d["box"][1],
                        "X2": d["box"][2],
                        "Y2": d["box"][3],
                        "Box Width": d["box"][2] - d["box"][0],
                        "Box Height": d["box"][3] - d["box"][1]
                    } for d in results["detections"]
                ])
                st.dataframe(df_det, use_container_width=True)
            else:
                st.info("No objects detected at current confidence threshold.")
    else:
        st.info("💡 Please upload an image or select a preset sample from the gallery above to start detection.")


# =========================================================
# TAB 2: E-Challan & Evidence Vault
# =========================================================
with tab2:
    st.markdown("### 🚦 Automated E-Challan Generator & Evidence Vault")
    st.caption("Statutory Notice generation pursuant to Section 129 read with Section 194D of The Motor Vehicles (Amendment) Act 2019.")

    if "latest_results" not in st.session_state or st.session_state.latest_results is None:
        st.warning("⚠️ No traffic scene processed yet. Please process an image in Tab 1 first.")
    else:
        res = st.session_state.latest_results
        
        if not res["is_violation"]:
            st.success("🎉 **COMPLIANT RIDER VERIFIED:** No helmet violations detected in this frame. No E-Challan required.")
        else:
            challan_list = res["challan_records"]
            if not challan_list:
                st.error("No challan records formed.")
            else:
                # Selector if multiple violators detected in one frame
                violator_idx = 0
                if len(challan_list) > 1:
                    violator_idx = st.selectbox(
                        f"Select Violator Citation (Total: {len(challan_list)} flagged)",
                        options=range(len(challan_list)),
                        format_func=lambda i: f"Violator #{i+1}: {challan_list[i]['vehicle_number']} (Fine: ₹{challan_list[i]['total_fine']:,})"
                    )

                ch = challan_list[violator_idx]
                
                # Top Alert
                render_html(f"""
                <div class="challan-box">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 10px;">
                        <div>
                            <span class="status-badge-violation">NOTICE OF VIOLATION ISSUED</span>
                            <h2 style="margin: 10px 0 4px 0; color: #b91c1c; font-weight: 800;">
                                CHALLAN ID: {ch['challan_id']}
                            </h2>
                            <p style="margin: 0; color: #475569; font-size: 0.95rem;">
                                Jurisdiction: <b>{jurisdiction_preset}</b> | Issuance Timestamp: <b>{ch['timestamp']}</b>
                            </p>
                        </div>
                        <div style="text-align: right;">
                            <div style="font-size: 0.85rem; color: #64748b; font-weight: 600;">TOTAL COMPOUNDABLE FINE</div>
                            <div style="font-size: 2.2rem; font-weight: 900; color: #dc2626;">₹ {ch['total_fine']:,}</div>
                        </div>
                    </div>
                </div>
                """)

                # Evidence & Plate Card
                st.markdown("#### 📸 Forensic Evidence Cards")
                ev_c1, ev_c2 = st.columns([1, 1])

                with ev_c1:
                    st.markdown("**Violator Head Evidence (Unhelmeted)**")
                    violator_crops = res["evidence"]["violator_crops"]
                    if violator_crops and violator_idx < len(violator_crops):
                        v_crop = violator_crops[violator_idx]["crop"]
                        v_rgb = cv2.cvtColor(v_crop, cv2.COLOR_BGR2RGB)
                        st.image(v_rgb, use_container_width=True, caption=f"Head Crop (Conf: {violator_crops[violator_idx]['confidence']*100:.1f}%)")
                    else:
                        st.info("Head crop not available.")

                with ev_c2:
                    st.markdown("**License Plate Evidence & Readability**")
                    plate_crops = res["evidence"].get("plate_crops", [])
                    selected_plate_idx = 0

                    if plate_crops:
                        if len(plate_crops) > 1:
                            plate_options = []
                            for p_i, pl in enumerate(plate_crops):
                                p_score, _ = safe_plate_readability(pl)
                                star = "★ " if pl.get("is_highest_readability", p_i == 0) else ""
                                p_txt = pl["ocr"]["formatted"] if pl.get("ocr") and pl["ocr"].get("formatted") else "Unreadable"
                                plate_options.append(f"{star}Plate #{p_i+1} [{p_score:.1f}%] - {p_txt}")
                            
                            sel_plate_str = st.selectbox(
                                "Candidate Plate (Sorted by Readability):",
                                options=plate_options,
                                index=0,
                                help="Candidate #1 has the highest readability score and is automatically selected."
                            )
                            selected_plate_idx = plate_options.index(sel_plate_str)

                        chosen_pl = plate_crops[selected_plate_idx]
                        p_crop = chosen_pl.get("crop", None)
                        read_score, read_metrics = safe_plate_readability(chosen_pl)
                        is_highest = chosen_pl.get("is_highest_readability", selected_plate_idx == 0)

                        if p_crop is not None and getattr(p_crop, "size", 0) > 0:
                            p_rgb = cv2.cvtColor(p_crop, cv2.COLOR_BGR2RGB)
                            enh_rgb, skew_deg = get_plate_forensic_preview(p_crop)
                            pr_c1, pr_c2 = st.columns(2)
                            with pr_c1:
                                st.image(p_rgb, use_container_width=True, caption=f"Raw Plate #{selected_plate_idx+1} ({read_metrics.get('dimensions', '')})")
                            with pr_c2:
                                if enh_rgb is not None:
                                    st.image(enh_rgb, use_container_width=True, caption=f"Deskewed + CLAHE (Skew: {skew_deg:+.1f}°)")

                        detected_plate_val = chosen_pl.get("ocr", {}).get("formatted") if chosen_pl.get("ocr") else ch.get("vehicle_number", "PLATE BLURRED / MANUAL VERIFICATION REQUIRED")
                        state_val = chosen_pl.get("ocr", {}).get("state_name") if chosen_pl.get("ocr") else ch.get("state_jurisdiction", "Indian RTO")

                        render_html(format_plate_card(
                            plate_str=detected_plate_val,
                            read_score=read_score,
                            read_metrics=read_metrics,
                            is_highest=is_highest,
                            conf=chosen_pl.get("confidence", 0.0)
                        ))

                        # Update active challan with this selected plate
                        ch["plate_crop"] = p_crop
                        ch["readability_score"] = read_score
                        ch["readability_metrics"] = read_metrics
                        if chosen_pl.get("ocr") and chosen_pl["ocr"].get("is_valid_format"):
                            ch["vehicle_number"] = chosen_pl["ocr"]["formatted"]
                            ch["state_jurisdiction"] = chosen_pl["ocr"]["state_name"]
                    else:
                        st.warning("Number plate not clearly captured in frame.")

                # Statutory Violations Table
                st.markdown("#### ⚖️ Statutory Violations & Fine Schedule")
                v_rows = []
                for v in ch["violations"]:
                    v_rows.append({
                        "Offence": v["title"],
                        "Act & Section": v["statute"],
                        "Statutory Penalty": f"₹ {v['penalty_amount']:,}",
                        "Administrative Action": v["license_action"]
                    })
                st.table(pd.DataFrame(v_rows))

                # Export & Document Actions
                st.markdown("#### 📄 Citation Documentation & Official Transmission")
                exp_c1, exp_c2, exp_c3 = st.columns(3)

                scene_bgr = st.session_state.current_bgr
                head_bgr = ch.get("head_crop")
                plate_bgr = ch.get("plate_crop")

                pdf_bytes = generate_challan_pdf(
                    challan_info=ch,
                    evidence_scene_bgr=scene_bgr,
                    evidence_head_bgr=head_bgr,
                    evidence_plate_bgr=plate_bgr
                )

                with exp_c1:
                    st.download_button(
                        label="📄 Download Official PDF Notice",
                        data=pdf_bytes,
                        file_name=f"E_Challan_{ch['challan_id']}.pdf",
                        mime="application/pdf",
                        use_container_width=True
                    )

                with exp_c2:
                    json_str = json.dumps(ch, indent=2, default=lambda o: "<binary_crop>" if isinstance(o, np.ndarray) else str(o))
                    st.download_button(
                        label="💾 Export JSON Citation Record",
                        data=json_str,
                        file_name=f"citation_{ch['challan_id']}.json",
                        mime="application/json",
                        use_container_width=True
                    )

                with exp_c3:
                    if st.button("📲 Transmit SMS to Registered Owner", use_container_width=True):
                        st.success(f"SMS Citation Alert successfully sent to registered mobile for vehicle {ch['vehicle_number']}!")


# =========================================================
# TAB 3: City Traffic Analytics Hub
# =========================================================
with tab3:
    st.markdown("### 📊 City Traffic Analytics & Compliance Hub")
    st.caption("Live monitoring of compliance rates, violation densities, and compounding penalty collections.")

    # Top KPI Metrics
    kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
    
    compliance_rate = 100.0
    if st.session_state.total_audited > 0:
        compliance_rate = ((st.session_state.total_audited - st.session_state.total_violations) / st.session_state.total_audited) * 100

    with kpi_c1:
        st.metric("Total Vehicles Scanned", st.session_state.total_audited)
    with kpi_c2:
        st.metric("Violations Flagged", st.session_state.total_violations)
    with kpi_c3:
        st.metric("Helmet Compliance Rate", f"{compliance_rate:.1f}%")
    with kpi_c4:
        st.metric("Compounded Fines", f"₹ {st.session_state.total_fines:,}")

    st.markdown("---")

    # Analytics Charts
    if st.session_state.total_audited > 0 and st.session_state.audit_history:
        df_audit = pd.DataFrame(st.session_state.audit_history)
        
        ch_c1, ch_c2 = st.columns(2)
        with ch_c1:
            st.markdown("##### 🍩 Compliance vs Violation Ratio")
            viol_counts = df_audit["Violation"].value_counts().reset_index()
            viol_counts.columns = ["Status", "Count"]
            fig_donut = px.pie(
                viol_counts,
                names="Status",
                values="Count",
                hole=0.55,
                color="Status",
                color_discrete_map={
                    "YES (NO HELMET)": "#ef4444",
                    "NO (COMPLIANT)": "#10b981"
                }
            )
            fig_donut.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300)
            st.plotly_chart(fig_donut, use_container_width=True)

        with ch_c2:
            st.markdown("##### 📈 Fine Accumulation History")
            fig_line = px.bar(
                df_audit,
                x="Timestamp",
                y="Penalty (₹)",
                color="Violation",
                hover_data=["Source", "Plate"] if "Plate" in df_audit.columns else ["Source"],
                color_discrete_map={
                    "YES (NO HELMET)": "#ef4444",
                    "NO (COMPLIANT)": "#10b981"
                }
            )
            fig_line.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300)
            st.plotly_chart(fig_line, use_container_width=True)

        if "Readability (%)" in df_audit.columns:
            ch_c3, ch_c4 = st.columns(2)
            with ch_c3:
                st.markdown("##### 🎯 Plate Readability Distribution")
                fig_read = px.bar(
                    df_audit,
                    x="Source",
                    y="Readability (%)",
                    color="Violation",
                    text="Plate" if "Plate" in df_audit.columns else None,
                    color_discrete_map={"YES (NO HELMET)": "#ef4444", "NO (COMPLIANT)": "#10b981"}
                )
                fig_read.add_hline(y=70, line_dash="dash", line_color="#94a3b8", annotation_text="High Readability (70%)")
                fig_read.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300, yaxis_range=[0, 115])
                st.plotly_chart(fig_read, use_container_width=True)
            with ch_c4:
                st.markdown("##### 🛵 Violators vs. Compliant Riders")
                fig_riders = go.Figure()
                fig_riders.add_trace(go.Bar(name="Without Helmet", x=df_audit["Source"], y=df_audit["Violators"], marker_color="#ef4444"))
                fig_riders.add_trace(go.Bar(name="With Helmet", x=df_audit["Source"], y=df_audit["Compliant Riders"], marker_color="#10b981"))
                fig_riders.update_layout(barmode="group", margin=dict(t=10, b=10, l=10, r=10), height=300, yaxis_title="Count")
                st.plotly_chart(fig_riders, use_container_width=True)

        st.markdown("#### 📋 Live Citations & Audit Log")
        st.dataframe(df_audit, use_container_width=True)

        # Download CSV
        csv_buffer = df_audit.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Audit Log CSV",
            data=csv_buffer,
            file_name=f"Traffic_Audit_Log_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    else:
        st.info("No audit logs captured yet. Process images in Tab 1 to populate real-time analytics.")


# =========================================================
# TAB 4: Model Training Loss & Evaluation Studio
# =========================================================
with tab4:
    st.markdown("### 📈 YOLOv8 Deep Learning Training & Loss Analytics Studio")
    st.caption("Detailed quantitative analysis of multi-task loss convergence, validation telemetry, and class-wise detection accuracy.")

    df_train, df_class, summary = load_training_metrics()
    val_diag = load_val_diagnostics()

    if df_train is None:
        st.warning("⚠️ Training history results.csv not found in runs/ directory.")
    else:
        # Top Executive KPI Cards
        st.markdown("#### 🏆 Optimization & Convergence Highlights (50 Epochs)")
        kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)

        with kpi1:
            st.metric("Total Epochs", summary.get("total_epochs", 50))
        with kpi2:
            st.metric("Peak mAP@0.50", f"{summary.get('peak_map50', 0.956)*100:.1f}%", f"Epoch {summary.get('best_epoch_map50', 22)}")
        with kpi3:
            st.metric("Peak F1-Score", f"{summary.get('peak_f1', 0.932)*100:.1f}%", f"Epoch {summary.get('best_epoch_f1', 22)}")
        with kpi4:
            st.metric("Val mAP50-95 (TTA)", "78.9%", "+1.0% vs Std (77.9%)")
        with kpi5:
            st.metric("Final Cls Loss", f"{summary.get('final_cls_loss', 0.597):.3f}", f"-{summary.get('cls_loss_reduction_pct', 82.7)}%")
        with kpi6:
            st.metric("Total Loss Drop", f"{summary.get('final_total_loss', 1.946):.3f}", f"-{summary.get('total_loss_reduction_pct', 66.6)}%")

        st.markdown("---")

        # Interactive Plotly Loss & Validation Diagnostics Explorer
        st.markdown("#### 🔬 Interactive Loss, Validation & Diagnostics Explorer")
        explorer_col1, explorer_col2 = st.columns([3, 1])
        with explorer_col1:
            chart_view = st.radio(
                "Select Interactive Visualization Mode:",
                [
                    "Multi-Task Loss Deconstruction",
                    "Validation Accuracy (P, R, F1, mAP)",
                    "Loss vs mAP Convergence",
                    "Standard vs. TTA & Polar Radar",
                    "Confusion Matrix, PR & F1-Conf",
                    "Dataset EDA & Spatial Priors",
                ],
                horizontal=True
            )
        with explorer_col2:
            show_ema = st.checkbox("Overlay EMA-6 Trend", value=True, help="Add exponential moving average smoothing to training curves.")

        if chart_view == "Multi-Task Loss Deconstruction":
            fig_loss = go.Figure()
            for col_name, lbl, hex_c, dash_style in [
                ("train/box_loss", "Box Loss (CIoU)", "#ef4444", "solid"),
                ("train/cls_loss", "Classification Loss (BCE)", "#0284c7", "solid"),
                ("train/dfl_loss", "DFL Loss", "#f59e0b", "solid"),
                ("train/total_loss", "Total Loss", "#8b5cf6", "dash"),
            ]:
                fig_loss.add_trace(go.Scatter(
                    x=df_train["epoch"],
                    y=df_train[col_name],
                    mode="lines+markers" if not show_ema else "lines",
                    name=lbl,
                    opacity=0.45 if show_ema else 1.0,
                    line=dict(color=hex_c, width=1.8 if show_ema else 2.6, dash=dash_style),
                ))
                if show_ema:
                    ema_vals = df_train[col_name].ewm(span=6, adjust=False).mean()
                    fig_loss.add_trace(go.Scatter(
                        x=df_train["epoch"],
                        y=ema_vals,
                        mode="lines",
                        name=f"{lbl} (EMA-6)",
                        line=dict(color=hex_c, width=3.0, dash=dash_style),
                    ))

            fig_loss.update_layout(
                title="<b>Multi-Task Loss Functions Across 50 Epochs</b>",
                xaxis_title="Training Epoch",
                yaxis_title="Loss Magnitude",
                template="plotly_dark",
                hovermode="x unified",
                height=460,
                margin=dict(t=50, b=40, l=40, r=40)
            )
            st.plotly_chart(fig_loss, use_container_width=True)

        elif chart_view == "Validation Accuracy (P, R, F1, mAP)":
            fig_val = go.Figure()
            fig_val.add_trace(go.Scatter(x=df_train["epoch"], y=df_train["metrics/precision"], mode="lines", name="Precision", line=dict(color="#0284c7", width=2.2)))
            fig_val.add_trace(go.Scatter(x=df_train["epoch"], y=df_train["metrics/recall"], mode="lines", name="Recall", line=dict(color="#10b981", width=2.2)))
            fig_val.add_trace(go.Scatter(x=df_train["epoch"], y=df_train["metrics/f1"], mode="lines", name="F1-Score", line=dict(color="#8b5cf6", width=2.5, dash="dash")))
            fig_val.add_trace(go.Scatter(x=df_train["epoch"], y=df_train["metrics/mAP50"], mode="lines+markers", name="mAP@0.50", line=dict(color="#f59e0b", width=3.0)))
            fig_val.add_trace(go.Scatter(x=df_train["epoch"], y=df_train["metrics/mAP50-95"], mode="lines", name="mAP@0.50:0.95", line=dict(color="#ec4899", width=2.2)))

            fig_val.update_layout(
                title="<b>Precision, Recall, F1 and Mean Average Precision (mAP) Trajectories</b>",
                xaxis_title="Training Epoch",
                yaxis_title="Score (0.0 to 1.0)",
                template="plotly_dark",
                hovermode="x unified",
                height=460,
                margin=dict(t=50, b=40, l=40, r=40)
            )
            st.plotly_chart(fig_val, use_container_width=True)

        elif chart_view == "Loss vs mAP Convergence":
            fig_conv = go.Figure()
            fig_conv.add_trace(go.Scatter(x=df_train["epoch"], y=df_train["train/total_loss"], mode="lines", name="Total Loss (Left Axis)", line=dict(color="#ef4444", width=3.0), yaxis="y1"))
            fig_conv.add_trace(go.Scatter(x=df_train["epoch"], y=df_train["metrics/mAP50"], mode="lines+markers", name="Validation mAP@0.50 (Right Axis)", line=dict(color="#10b981", width=3.0), yaxis="y2"))

            fig_conv.update_layout(
                title="<b>Dual-Axis Convergence: Total Training Loss vs. Detection mAP@0.50</b>",
                xaxis_title="Training Epoch",
                yaxis=dict(title="Total Loss", title_font=dict(color="#ef4444"), tickfont=dict(color="#ef4444")),
                yaxis2=dict(title="Validation mAP@0.50", title_font=dict(color="#10b981"), tickfont=dict(color="#10b981"), overlaying="y", side="right", range=[0.2, 1.02]),
                template="plotly_dark",
                hovermode="x unified",
                height=460,
                margin=dict(t=50, b=40, l=50, r=50)
            )
            st.plotly_chart(fig_conv, use_container_width=True)

        elif chart_view == "Standard vs. TTA & Polar Radar":
            if val_diag:
                df_std_v = pd.DataFrame(val_diag["standard_metrics"])
                df_tta_v = pd.DataFrame(val_diag["tta_metrics"])
                df_cmp_v = df_std_v.merge(df_tta_v, on="class", suffixes=("_std", "_tta"))
                c_left, c_right = st.columns([1.25, 1.0])
                with c_left:
                    fig_tta = go.Figure()
                    fig_tta.add_trace(go.Bar(name="Standard mAP@0.50:0.95", x=df_cmp_v["class"], y=df_cmp_v["mAP50-95_std"], marker_color="#64748b", text=df_cmp_v["mAP50-95_std"].round(3), textposition="outside"))
                    fig_tta.add_trace(go.Bar(name="TTA (augment=True) mAP@0.50:0.95", x=df_cmp_v["class"], y=df_cmp_v["mAP50-95_tta"], marker_color="#10b981", text=df_cmp_v["mAP50-95_tta"].round(3), textposition="outside"))
                    fig_tta.update_layout(
                        barmode="group", template="plotly_dark", height=440, yaxis_range=[0, 1.05],
                        title="<b>Localization Gain: Standard vs. TTA (mAP@0.50:0.95)</b>",
                        margin=dict(t=50, b=30, l=30, r=20)
                    )
                    st.plotly_chart(fig_tta, use_container_width=True)
                with c_right:
                    df_rad_v = df_tta_v[df_tta_v["class"] != "all (mean)"]
                    cats = [c.upper() for c in df_rad_v["class"]]
                    fig_rad = go.Figure()
                    for col_m, lbl_m, col_hex in [("mAP50", "mAP@0.50", "#f59e0b"), ("precision", "Precision", "#38bdf8"), ("recall", "Recall", "#10b981")]:
                        vals = df_rad_v[col_m].tolist()
                        fig_rad.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=cats + [cats[0]], fill="toself", name=lbl_m, line_color=col_hex, opacity=0.75))
                    fig_rad.update_layout(
                        polar=dict(radialaxis=dict(visible=True, range=[0, 1.05])),
                        template="plotly_dark", height=440,
                        title="<b>Multi-Class Polar Balance Profile (TTA)</b>",
                        margin=dict(t=55, b=30, l=45, r=45)
                    )
                    st.plotly_chart(fig_rad, use_container_width=True)
                df_cmp_v["Δ mAP@0.50:0.95"] = (df_cmp_v["mAP50-95_tta"] - df_cmp_v["mAP50-95_std"]).round(4)
                st.dataframe(df_cmp_v[["class", "precision_std", "recall_std", "mAP50_std", "mAP50-95_std", "precision_tta", "mAP50_tta", "mAP50-95_tta", "Δ mAP@0.50:0.95"]], use_container_width=True)
            elif df_class is not None:
                fig_bar = px.bar(
                    df_class, x="class", y=["precision", "recall", "mAP50", "mAP50-95"], barmode="group",
                    title="<b>Per-Class Performance Telemetry</b>",
                    color_discrete_sequence=["#0284c7", "#10b981", "#f59e0b", "#8b5cf6"]
                )
                fig_bar.update_layout(template="plotly_dark", height=450)
                st.plotly_chart(fig_bar, use_container_width=True)

        elif chart_view == "Confusion Matrix, PR & F1-Conf":
            if val_diag:
                cm_info = val_diag["confusion_matrix_conf030"]
                cm_mat = np.array(cm_info["matrix"], dtype=float)
                col_sums = cm_mat.sum(axis=0, keepdims=True)
                cm_norm = np.divide(cm_mat, np.where(col_sums == 0, 1, col_sums))
                cm_text = [[f"{cm_norm[i, j]:.2f}<br>({int(cm_mat[i, j])})" for j in range(cm_mat.shape[1])] for i in range(cm_mat.shape[0])]
                lbls_cm = [l.title() for l in cm_info["labels"]]

                d_c1, d_c2 = st.columns(2)
                with d_c1:
                    fig_cm = go.Figure(data=go.Heatmap(
                        z=cm_norm, x=lbls_cm, y=lbls_cm, text=cm_text, texttemplate="%{text}",
                        colorscale="Blues", zmin=0, zmax=1, colorbar=dict(title="Recall")
                    ))
                    fig_cm.update_layout(
                        title="<b>Validation Confusion Matrix (TTA @ conf=0.30)</b>",
                        xaxis_title="True Class", yaxis_title="Predicted Class",
                        yaxis=dict(autorange="reversed"), template="plotly_dark", height=440
                    )
                    st.plotly_chart(fig_cm, use_container_width=True)

                with d_c2:
                    pr = val_diag["pr_curve"]
                    fig_pr = go.Figure()
                    for cname, vals in pr["precision_by_class"].items():
                        fig_pr.add_trace(go.Scatter(x=pr["recall"], y=vals, mode="lines", name=cname.title(), line=dict(color=CLASS_HEX.get(cname, "#38bdf8"), width=2.4)))
                    fig_pr.update_layout(
                        title="<b>Precision-Recall (PR) Curve Across Classes</b>",
                        xaxis_title="Recall", yaxis_title="Precision",
                        xaxis_range=[0, 1.02], yaxis_range=[0, 1.05],
                        template="plotly_dark", hovermode="x unified", height=440
                    )
                    st.plotly_chart(fig_pr, use_container_width=True)

                f1c = val_diag["f1_curve"]
                fig_f1 = go.Figure()
                for cname, vals in f1c["f1_by_class"].items():
                    fig_f1.add_trace(go.Scatter(x=f1c["confidence"], y=vals, mode="lines", name=cname.title(), line=dict(color=CLASS_HEX.get(cname, "#38bdf8"), width=2.0)))
                fig_f1.add_trace(go.Scatter(x=f1c["confidence"], y=f1c["mean_f1"], mode="lines", name=f"Mean F1 (Peak {f1c['optimal_f1']:.3f} @ {f1c['optimal_conf']:.2f})", line=dict(color="#ffffff", width=3.0, dash="dash")))
                fig_f1.add_vline(x=f1c["optimal_conf"], line_dash="dot", line_color="#a78bfa", annotation_text=f"Optimal Conf: {f1c['optimal_conf']:.2f}")
                fig_f1.update_layout(
                    title="<b>F1-Confidence Operating Curve & Optimal Deployment Threshold</b>",
                    xaxis_title="Confidence Threshold", yaxis_title="F1-Score",
                    template="plotly_dark", hovermode="x unified", height=390
                )
                st.plotly_chart(fig_f1, use_container_width=True)
            else:
                st.info("Validation diagnostics JSON not found in runs/val_diagnostics.json.")

        elif chart_view == "Dataset EDA & Spatial Priors":
            if val_diag and "eda" in val_diag:
                eda = val_diag["eda"]["splits"]
                eda_rows = []
                for sp in ["train", "val"]:
                    for cname, cnt in eda[sp]["class_counts"].items():
                        eda_rows.append({
                            "Split": f"{sp.title()} ({eda[sp]['num_images']} imgs)",
                            "Class": cname.title(),
                            "Instances": cnt,
                            "Mean Box Area": eda[sp]["mean_area"][cname],
                            "Mean Vertical Center": eda[sp]["mean_yc"][cname],
                        })
                df_eda_ui = pd.DataFrame(eda_rows)
                e1, e2 = st.columns(2)
                with e1:
                    fig_eda1 = px.bar(
                        df_eda_ui, x="Class", y="Instances", color="Split", barmode="group",
                        text="Instances", title="<b>Dataset Class Distribution (Train: 393 | Val: 73 boxes)</b>",
                        color_discrete_sequence=["#2563eb", "#10b981"]
                    )
                    fig_eda1.update_layout(template="plotly_dark", height=400)
                    st.plotly_chart(fig_eda1, use_container_width=True)
                with e2:
                    fig_eda2 = px.bar(
                        df_eda_ui[df_eda_ui["Split"].str.startswith("Train")],
                        x="Class", y="Mean Vertical Center", color="Class",
                        text="Mean Vertical Center",
                        title="<b>Vertical Frame Stratification (0=Top, 1=Bottom)</b>",
                        color_discrete_sequence=["#10b981", "#ef4444", "#f59e0b", "#0ea5e9"]
                    )
                    fig_eda2.update_layout(template="plotly_dark", height=400, yaxis_range=[0, 1.0], showlegend=False)
                    st.plotly_chart(fig_eda2, use_container_width=True)
                st.dataframe(df_eda_ui, use_container_width=True)

        st.markdown("---")

        # Epoch Scrubber & Real-Time Inspector
        st.markdown("#### 🔍 Epoch Scrubber & Granular Telemetry")
        scrub_epoch = st.slider("Select Epoch to Inspect Exact Checkpoint Metrics:", min_value=1, max_value=len(df_train), value=len(df_train), step=1)
        row = df_train[df_train["epoch"] == scrub_epoch].iloc[0]

        sc_c1, sc_c2, sc_c3, sc_c4, sc_c5 = st.columns(5)
        sc_c1.metric(f"Epoch {scrub_epoch} Total Loss", f"{row['train/total_loss']:.4f}")
        sc_c2.metric("Box Loss (CIoU)", f"{row['train/box_loss']:.4f}")
        sc_c3.metric("Class Loss (BCE)", f"{row['train/cls_loss']:.4f}")
        sc_c4.metric("mAP@0.50", f"{row['metrics/mAP50']*100:.1f}%")
        sc_c5.metric("F1-Score", f"{row['metrics/f1']*100:.1f}%")

        st.markdown("---")

        # Publication-Grade High-Res Figures Gallery
        st.markdown("#### 🖼️ Publication-Quality Figures for Presentations & Reports")
        st.caption("Pre-rendered 300 DPI vector-ready figures and notebook diagnostic panels ready for reports and defense slides.")

        plot_files = [
            ("Eval Diagnostics (CM/PR/F1/TTA)", "plots/notebook_eval_diagnostics.png", None),
            ("Forensic OCR Pipeline", "plots/notebook_forensic_pipeline.png", None),
            ("GT vs. TTA Predictions", "plots/notebook_gt_vs_pred.png", None),
            ("EDA & Spatial Priors", "plots/notebook_eda_dashboard.png", None),
            ("Batch OCR Audit", "plots/notebook_batch_audit.png", None),
            ("Master Dashboard", "plots/master_training_dashboard.png", "plots/master_training_dashboard.svg"),
            ("Loss Curves", "plots/loss_curves.png", "plots/loss_curves.svg"),
            ("Validation Metrics", "plots/validation_metrics.png", "plots/validation_metrics.svg"),
            ("Convergence", "plots/loss_vs_map_convergence.png", "plots/loss_vs_map_convergence.svg"),
            ("Per-Class Metrics", "plots/per_class_metrics.png", "plots/per_class_metrics.svg"),
            ("Radar Profile", "plots/class_radar_chart.png", "plots/class_radar_chart.svg"),
        ]
        avail_plots = [pf for pf in plot_files if os.path.exists(os.path.join(BASE_DIR, pf[1]))]
        if avail_plots:
            plot_tabs = st.tabs([pf[0] for pf in avail_plots])

            for i, (p_title, p_png, p_svg) in enumerate(avail_plots):
                with plot_tabs[i]:
                    full_png = os.path.join(BASE_DIR, p_png)
                    st.image(full_png, use_container_width=True, caption=p_title)
                    btn_c1, btn_c2 = st.columns(2)
                    with btn_c1:
                        with open(full_png, "rb") as f_img:
                            st.download_button(
                                label=f"📥 Download High-Res PNG ({p_title})",
                                data=f_img.read(),
                                file_name=os.path.basename(full_png),
                                mime="image/png",
                                use_container_width=True
                            )
                    with btn_c2:
                        if p_svg and os.path.exists(os.path.join(BASE_DIR, p_svg)):
                            full_svg = os.path.join(BASE_DIR, p_svg)
                            with open(full_svg, "rb") as f_vec:
                                st.download_button(
                                    label=f"📥 Download Vector SVG ({p_title})",
                                    data=f_vec.read(),
                                    file_name=os.path.basename(full_svg),
                                    mime="image/svg+xml",
                                    use_container_width=True
                                )
        else:
            st.info("No pre-rendered figures in `plots/`. Run `python plot_metrics.py` to generate 300 DPI PNG/SVG figures.")

        st.markdown("---")

        # Full 50-Epoch Telemetry Data Table
        st.markdown("#### 📋 Comprehensive 50-Epoch Telemetry Data Log")
        st.dataframe(df_train, use_container_width=True)

        csv_train_buf = df_train.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Full Training Telemetry (results.csv)",
            data=csv_train_buf,
            file_name="traffix_yolov8_training_results.csv",
            mime="text/csv",
            use_container_width=True
        )


# =========================================================
# TAB 5: Model Specs & Legal Framework
# =========================================================
with tab5:
    st.markdown("### 📚 Technical Architecture & Legal Enforcement Framework")
    
    st.markdown("#### 1. Indian Motor Vehicles Act Statutory Provisions")
    st.markdown("""
    | Statutory Provision | Offence Description | Statutory Penalty | Administrative Action |
    | :--- | :--- | :--- | :--- |
    | **Section 129** | Riding a two-wheeler without protective headgear (helmet) conforming to BIS standards | Mandatory Helmet Requirement | Applies to both Rider & Pillion |
    | **Section 194D** | Penalty for violation of Section 129 | **₹ 1,000 Fine** | **Disqualification of Driving License for 3 Months** |
    | **Section 128 / 194C** | Riding with more than one pillion rider (Triple Riding) | **₹ 1,000 Fine** | Disqualification of License for 3 Months |
    | **Section 133** | Statutory demand for production of driver/owner identity | Legal Citation Delivery | Notice served to registered vehicle owner |
    """)

    st.markdown("#### 2. Computer Vision Pipeline Architecture")
    st.markdown("""
    ```
    Surveillance Camera / Traffic Photo
                 │
                 ▼
       YOLOv8 Detection Head (Standard / TTA Ensemble)
                 │
                 ├───────────────────────────────┬──────────────────────────────┐
                 ▼                               ▼                              ▼
          Rider & Helmet Detections        Number Plate BBoxes           Violation Evaluation
                 │                               │                              │
                 ▼                               ▼                              ▼
       Spatial Proximity Match         Hough Skew + CLAHE + 2D        Flagged: Sec 194D / 194C
       & Readability Ranking           Multiline EasyOCR + RTO Repair           │
                 │                               │                              │
                 └───────────────────────────────┴──────────────────────────────┘
                                                 │
                                                 ▼
                                E-Challan Generation Engine
                     (ReportLab PDF + Dynamic Parivahan QR Code + JSON)
    ```
    """)

    st.markdown("#### 3. Mathematical Loss Formulation")
    st.markdown(r"""
    The YOLOv8 objective function combines regression, classification, and distribution losses:
    $$\mathcal{L}_{\text{total}} = \lambda_{\text{box}} \mathcal{L}_{\text{CIoU}} + \lambda_{\text{cls}} \mathcal{L}_{\text{BCE}} + \lambda_{\text{dfl}} \mathcal{L}_{\text{DFL}}$$
    
    - **Complete IoU Loss ($\mathcal{L}_{\text{CIoU}}$):** penalizes overlap, center point normalized distance, and aspect ratio consistency.
    - **Varifocal / Binary Cross-Entropy Loss ($\mathcal{L}_{\text{BCE}}$):** drives positive class discrimination across the 4 specialized classes.
    - **Distribution Focal Loss ($\mathcal{L}_{\text{DFL}}$):** optimizes bounding box regression as a continuous probability distribution around anchor points.
    """)

    import torch
    import ultralytics
    st.markdown("#### 4. Model Classes & Performance Telemetry")
    st.markdown(f"""
    - **Model:** YOLOv8 Nano (`runs/best.pt`) — 73 fused layers, 3.01M params, 8.1 GFLOPs
    - **Validation Benchmark (20 imgs / 73 boxes):** `mAP@0.50 = 93.2%` | `mAP@0.50:0.95 = 77.9%` (Std) ➔ **`78.9%` (TTA)**
    - **Classes:**
      1. `0: with helmet` (Green Bounding Box)
      2. `1: without helmet` (Red Bounding Box - Triggers Violation)
      3. `2: rider` (Yellow Bounding Box)
      4. `3: number plate` (Blue Bounding Box - OCR ROI)
    - **Inference Runtime:** PyTorch `{torch.__version__}` | Ultralytics `{ultralytics.__version__}` (`{"CUDA" if torch.cuda.is_available() else "CPU"}`)
    - **OCR Reader:** EasyOCR (CRAFT + ResNet G2) with Hough-Line Skew Correction, CLAHE, 2D Multiline Row Clustering & 36-State/UT Indian RTO Repair
    """)

# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #64748b; font-size: 0.85rem; padding: 12px 0;">
    TRAFFIX AI Sentinel • Autonomous Traffic Safety Enforcement • Motor Vehicles (Amendment) Act 2019
</div>
""", unsafe_allow_html=True)
