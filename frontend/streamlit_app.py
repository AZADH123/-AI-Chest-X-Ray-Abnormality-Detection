"""
frontend/streamlit_app.py
──────────────────────────
Streamlit UI for the AI Chest X-Ray Abnormality Detection System.

Features:
  - Drag-and-drop X-ray image upload
  - Real-time abnormality detection
  - Side-by-side original vs annotated view
  - Grad-CAM heatmap visualization
  - Downloadable JSON report

Run:
    streamlit run frontend/streamlit_app.py
    # OR:
    python app.py --mode streamlit
"""

from __future__ import annotations

import base64
import io
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import requests
import streamlit as st
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ─── Configuration ────────────────────────────────────────────────────────────
API_BASE     = "http://127.0.0.1:8000/api"
API_TIMEOUT  = 60  # seconds

CLASS_NAMES = [
    "Aortic enlargement", "Atelectasis", "Calcification", "Cardiomegaly",
    "Clavicle fracture", "Consolidation", "Edema", "Emphysema",
    "Enlarged PA", "ILD", "Infiltration", "Lung Opacity",
    "Lung cavity", "Lung cyst", "Mediastinal shift", "Nodule/Mass",
    "Pleural effusion", "Pleural thickening", "Pneumothorax", "Pulmonary fibrosis",
    "Rib fracture", "Other lesion", "No finding",
]

SEVERITY_COLORS = {
    "high":    "#FF3232",
    "medium":  "#FF9500",
    "low":     "#34C759",
    "unknown": "#8E8E93",
}


# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title = "AI Chest X-Ray Scanner",
    page_icon  = "🫁",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)


# ─── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .main { background: #0a0a0f; }

    /* Header */
    .app-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        border-radius: 16px;
        padding: 2rem 2.5rem;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .app-header h1 {
        color: #fff;
        font-size: 2rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        background: linear-gradient(90deg, #00d4ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .app-header p { color: #9999bb; margin: 0; font-size: 0.95rem; }

    /* Cards */
    .card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
        backdrop-filter: blur(10px);
    }
    .card-title {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #00d4ff;
        margin-bottom: 0.75rem;
    }

    /* Detection badge */
    .det-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 6px;
        font-size: 0.75rem;
        font-weight: 600;
        margin: 2px;
    }
    .sev-high   { background: rgba(255,50,50,0.2);   color: #FF5555; border: 1px solid rgba(255,50,50,0.4);   }
    .sev-medium { background: rgba(255,149,0,0.2);  color: #FF9500; border: 1px solid rgba(255,149,0,0.4);  }
    .sev-low    { background: rgba(52,199,89,0.2);  color: #34C759; border: 1px solid rgba(52,199,89,0.4);  }

    /* Status indicators */
    .status-ok    { color: #34C759; font-weight: 600; }
    .status-warn  { color: #FF9500; font-weight: 600; }
    .status-error { color: #FF3232; font-weight: 600; }

    /* Metrics */
    .metric-row {
        display: flex;
        gap: 1rem;
        flex-wrap: wrap;
        margin-bottom: 0.75rem;
    }
    .metric-box {
        background: rgba(0,212,255,0.06);
        border: 1px solid rgba(0,212,255,0.2);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        text-align: center;
        flex: 1;
        min-width: 80px;
    }
    .metric-val { font-size: 1.5rem; font-weight: 700; color: #00d4ff; }
    .metric-lbl { font-size: 0.7rem; color: #9999bb; text-transform: uppercase; letter-spacing: 0.05em; }

    /* Disclaimer */
    .disclaimer {
        background: rgba(255,149,0,0.08);
        border: 1px solid rgba(255,149,0,0.3);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        color: #cc7700;
        font-size: 0.82rem;
        line-height: 1.5;
    }

    /* Streamlit overrides */
    .stButton > button {
        background: linear-gradient(135deg, #00d4ff, #7b2ff7);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.95rem;
        padding: 0.6rem 1.5rem;
        transition: opacity 0.2s;
        width: 100%;
    }
    .stButton > button:hover { opacity: 0.85; }
    div[data-testid="stFileUploader"] > section {
        border: 2px dashed rgba(0,212,255,0.4) !important;
        border-radius: 12px !important;
        background: rgba(0,212,255,0.03) !important;
    }
    .stTabs [data-baseweb="tab"] { color: #9999bb; }
    .stTabs [data-baseweb="tab"][aria-selected="true"] { color: #00d4ff; }
</style>
""", unsafe_allow_html=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def b64_to_pil(b64_string: str) -> Image.Image:
    img_bytes = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(img_bytes))


def check_api_health() -> dict | None:
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def upload_image(file_bytes: bytes, filename: str) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE}/upload",
            files   = {"file": (filename, file_bytes, "image/png")},
            timeout = API_TIMEOUT,
        )
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"Upload failed: {resp.json().get('detail', resp.text)}")
    except requests.exceptions.ConnectionError:
        st.error("⚠ Cannot connect to API. Make sure the backend is running:\n`python app.py`")
    except Exception as e:
        st.error(f"Upload error: {e}")
    return None


def run_prediction(file_id: str, filename: str) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE}/predict",
            json    = {"file_id": file_id, "filename": filename},
            timeout = API_TIMEOUT,
        )
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"Prediction failed: {resp.json().get('detail', resp.text)}")
    except Exception as e:
        st.error(f"Prediction error: {e}")
    return None


def run_heatmap(file_id: str) -> dict | None:
    try:
        resp = requests.post(
            f"{API_BASE}/heatmap",
            json    = {"file_id": file_id, "method": "EigenCAM"},
            timeout = API_TIMEOUT,
        )
        if resp.status_code == 200:
            return resp.json()
        else:
            st.error(f"Heatmap failed: {resp.json().get('detail', resp.text)}")
    except Exception as e:
        st.error(f"Heatmap error: {e}")
    return None


# ─── Sidebar ─────────────────────────────────────────────────────────────────

def render_sidebar():
    with st.sidebar:
        st.markdown("## ⚙️ Settings")

        # API Status
        st.markdown("### 🔌 API Status")
        health = check_api_health()
        if health:
            st.markdown('<span class="status-ok">● Connected</span>', unsafe_allow_html=True)
            col1, col2 = st.columns(2)
            with col1:
                st.caption("Model Loaded")
                st.markdown(
                    f'<span class="{"status-ok" if health["model_loaded"] else "status-warn"}">{"✅ Yes" if health["model_loaded"] else "⚠ Demo"}</span>',
                    unsafe_allow_html=True
                )
            with col2:
                st.caption("GPU")
                gpu_txt = health.get("gpu_name", "None") or "CPU only"
                st.markdown(f'<small>{gpu_txt[:18]}</small>', unsafe_allow_html=True)

            if health.get("demo_mode"):
                st.warning("⚠ Running in DEMO MODE\nTrain a model for real detections.")
        else:
            st.markdown('<span class="status-error">● Disconnected</span>', unsafe_allow_html=True)
            st.error("Start the backend:\n```\npython app.py\n```")

        st.divider()

        # Instructions
        st.markdown("### 📋 How to Use")
        st.markdown("""
1. **Upload** a chest X-ray (PNG/JPG/DICOM)
2. Click **Analyze** to run detection
3. View **bounding boxes** on findings
4. Check the **Heatmap** tab for Grad-CAM
5. **Download** the report (JSON/PDF)
        """)

        st.divider()

        st.markdown("### ℹ️ About")
        st.caption(
            "AI-assisted screening system for detecting radiological "
            "abnormalities in chest X-rays. Uses YOLOv8 + EigenCAM."
        )
        st.caption("Version 1.0.0 | Educational use only")


# ─── Main UI ─────────────────────────────────────────────────────────────────

def main():
    render_sidebar()

    # Header
    st.markdown("""
    <div class="app-header">
        <h1>🫁 AI Chest X-Ray Abnormality Detection</h1>
        <p>AI-assisted radiological screening powered by YOLOv8 · EigenCAM Explainability · Local & Offline</p>
    </div>
    """, unsafe_allow_html=True)

    # Disclaimer
    st.markdown("""
    <div class="disclaimer">
        ⚕ <strong>Medical Disclaimer:</strong> This system is an AI-assisted screening tool for
        educational and research purposes only. It is <strong>NOT</strong> a substitute for
        professional radiological evaluation. Always consult a qualified radiologist.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Upload Section ────────────────────────────────────────────────────
    st.markdown('<div class="card"><div class="card-title">📤 Upload X-Ray Image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drag & drop a chest X-ray image",
        type        = ["png", "jpg", "jpeg", "dcm"],
        label_visibility = "collapsed",
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is None:
        st.info("👆 Upload a chest X-ray image to begin analysis.")
        _show_sample_info()
        return

    # ── Process Upload ────────────────────────────────────────────────────
    file_bytes = uploaded_file.read()
    filename   = uploaded_file.name

    # Show preview immediately
    preview_col, info_col = st.columns([2, 1])
    with preview_col:
        st.markdown('<div class="card"><div class="card-title">🖼 Preview</div>', unsafe_allow_html=True)
        img = Image.open(io.BytesIO(file_bytes))
        st.image(img, width='stretch', caption=filename)
        st.markdown("</div>", unsafe_allow_html=True)

    with info_col:
        st.markdown('<div class="card"><div class="card-title">📊 Image Info</div>', unsafe_allow_html=True)
        w, h = img.size
        st.markdown(f"""
        - **File**: {filename}
        - **Size**: {len(file_bytes)/1024:.1f} KB
        - **Dimensions**: {w} × {h} px
        - **Mode**: {img.mode}
        """)
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Analyze Button ─────────────────────────────────────────────
        analyze_clicked = st.button("🔍 Analyze X-Ray", type="primary", use_container_width=True)

    if not analyze_clicked and "last_result" not in st.session_state:
        return

    if analyze_clicked:
        # Upload to API
        with st.spinner("Uploading image..."):
            upload_resp = upload_image(file_bytes, filename)

        if upload_resp is None:
            return

        file_id = upload_resp["file_id"]
        st.session_state["file_id"]   = file_id
        st.session_state["filename"]  = filename

        # Run detection
        with st.spinner("🧠 Running AI detection..."):
            t0 = time.time()
            prediction = run_prediction(file_id, filename)
            elapsed    = time.time() - t0

        if prediction is None:
            return

        st.session_state["last_result"] = prediction
        st.session_state["elapsed"]     = elapsed

    # ── Display Results ───────────────────────────────────────────────────
    prediction = st.session_state.get("last_result")
    file_id    = st.session_state.get("file_id")

    if prediction is None:
        return

    st.divider()
    st.markdown("## 📋 Detection Results")

    # Summary metrics
    detections  = prediction.get("detections", [])
    n_det       = len(detections)
    high_count  = sum(1 for d in detections if d.get("severity") == "high")
    mid_count   = sum(1 for d in detections if d.get("severity") == "medium")
    low_count   = sum(1 for d in detections if d.get("severity") == "low")
    inf_ms      = prediction.get("inference_ms", 0)

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-box">
            <div class="metric-val">{n_det}</div>
            <div class="metric-lbl">Findings</div>
        </div>
        <div class="metric-box">
            <div class="metric-val" style="color:#FF5555">{high_count}</div>
            <div class="metric-lbl">High</div>
        </div>
        <div class="metric-box">
            <div class="metric-val" style="color:#FF9500">{mid_count}</div>
            <div class="metric-lbl">Medium</div>
        </div>
        <div class="metric-box">
            <div class="metric-val" style="color:#34C759">{low_count}</div>
            <div class="metric-lbl">Low</div>
        </div>
        <div class="metric-box">
            <div class="metric-val" style="font-size:1.1rem">{inf_ms:.0f}ms</div>
            <div class="metric-lbl">Inference</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if prediction.get("demo_mode"):
        st.warning("⚠ **DEMO MODE**: These detections are simulated. Train a model for real analysis.")

    # Summary text
    if prediction.get("summary"):
        st.markdown(f'<div class="card"><div class="card-title">📝 AI Summary</div>{prediction["summary"]}</div>', unsafe_allow_html=True)

    # ── Tabs: Detection | Heatmap | Report ────────────────────────────────
    tab_detect, tab_heat, tab_report = st.tabs(["🎯 Detection", "🌡 Heatmap", "📄 Report"])

    with tab_detect:
        _render_detection_tab(prediction, img)

    with tab_heat:
        _render_heatmap_tab(file_id)

    with tab_report:
        _render_report_tab(prediction, file_id)


def _render_detection_tab(prediction: dict, original_img: Image.Image):
    """Render detection results with bounding box visualization."""
    detections = prediction.get("detections", [])

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.markdown('<div class="card-title">🖼 Annotated X-Ray</div>', unsafe_allow_html=True)
        annotated_b64 = prediction.get("annotated_b64", "")
        if annotated_b64:
            annotated_img = b64_to_pil(annotated_b64)
            st.image(annotated_img, width='stretch', caption="AI Annotated — Bounding boxes show detected regions")
        else:
            st.image(original_img, width='stretch')

    with col_right:
        st.markdown('<div class="card-title">🔎 Detected Findings</div>', unsafe_allow_html=True)

        if not detections:
            st.success("✅ No significant abnormalities detected.")
        else:
            for i, det in enumerate(detections):
                severity  = det.get("severity", "unknown")
                cls_name  = det.get("class_name", "Unknown")
                conf      = det.get("confidence", 0)
                bbox      = det.get("bbox", {})
                sev_cls   = f"sev-{severity}"

                st.markdown(f"""
                <div class="card" style="margin-bottom:0.5rem; padding:0.75rem 1rem;">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.4rem;">
                        <strong style="color:#fff; font-size:0.9rem;">{i+1}. {cls_name}</strong>
                        <span class="det-badge {sev_cls}">{severity.upper()}</span>
                    </div>
                    <div style="display:flex; gap:1rem; color:#9999bb; font-size:0.8rem;">
                        <span>Confidence: <strong style="color:#00d4ff">{conf:.1%}</strong></span>
                    </div>
                    <div style="color:#666; font-size:0.72rem; margin-top:0.3rem;">
                        Box: ({bbox.get('x1',0):.0f},{bbox.get('y1',0):.0f}) → ({bbox.get('x2',0):.0f},{bbox.get('y2',0):.0f})
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # Confidence bar
                st.progress(conf, text="")

        st.markdown("<br>", unsafe_allow_html=True)

        # Color legend
        st.markdown('<div class="card-title">🎨 Severity Legend</div>', unsafe_allow_html=True)
        for sev, color in SEVERITY_COLORS.items():
            if sev != "unknown":
                threshold = {"high": "≥75%", "medium": "50–74%", "low": "<50%"}.get(sev, "")
                st.markdown(
                    f'<span style="color:{color}; font-weight:600;">■ {sev.upper()}</span>'
                    f' <span style="color:#666; font-size:0.8rem;">Confidence {threshold}</span><br>',
                    unsafe_allow_html=True
                )


def _render_heatmap_tab(file_id: str | None):
    """Render Grad-CAM heatmap visualization."""
    if file_id is None:
        st.info("Run detection first to generate heatmap.")
        return

    generate_btn = st.button("🌡 Generate EigenCAM Heatmap", use_container_width=True)

    heatmap_data = st.session_state.get("heatmap_data")

    if generate_btn:
        with st.spinner("Generating Grad-CAM heatmap..."):
            heatmap_data = run_heatmap(file_id)
            if heatmap_data:
                st.session_state["heatmap_data"] = heatmap_data

    if heatmap_data:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="card-title">🌡 Activation Heatmap</div>', unsafe_allow_html=True)
            heatmap_img = b64_to_pil(heatmap_data["heatmap_b64"])
            st.image(heatmap_img, width='stretch', caption="EigenCAM activation map")

        with col2:
            st.markdown('<div class="card-title">🔀 Heatmap Overlay</div>', unsafe_allow_html=True)
            overlay_img = b64_to_pil(heatmap_data["overlay_b64"])
            st.image(overlay_img, width='stretch', caption="Original X-ray + heatmap overlay")

        st.markdown("""
        <div class="card" style="margin-top:0.75rem;">
            <div class="card-title">ℹ Heatmap Interpretation</div>
            <ul style="color:#9999bb; font-size:0.85rem; margin:0; padding-left:1.2rem;">
                <li><strong style="color:#FF5555">Red/Hot</strong> — high model attention, likely pathological regions</li>
                <li><strong style="color:#FF9500">Yellow</strong> — moderate attention</li>
                <li><strong style="color:#4488FF">Blue/Cool</strong> — low attention, likely normal tissue</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Click the button above to generate the EigenCAM explainability heatmap.")


def _render_report_tab(prediction: dict, file_id: str | None):
    """Render and allow downloading of the detection report."""
    st.markdown('<div class="card-title">📄 Detection Report</div>', unsafe_allow_html=True)

    report_data = {
        "file_id":          file_id,
        "filename":         prediction.get("filename", ""),
        "timestamp":        prediction.get("timestamp", ""),
        "model_version":    prediction.get("model_version", ""),
        "demo_mode":        prediction.get("demo_mode", False),
        "num_detections":   prediction.get("num_detections", 0),
        "summary":          prediction.get("summary", ""),
        "detections":       prediction.get("detections", []),
        "inference_ms":     prediction.get("inference_ms", 0),
    }

    report_json = json.dumps(report_data, indent=2, default=str)
    st.json(report_data)

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label     = "⬇️ Download JSON Report",
            data      = report_json.encode(),
            file_name = f"xray_report_{(file_id or 'report')[:8]}.json",
            mime      = "application/json",
            use_container_width = True,
        )
    with col2:
        # PDF via API
        if file_id:
            pdf_url = f"{API_BASE}/report/{file_id}/pdf"
            st.link_button("📄 Download PDF Report", pdf_url, use_container_width=True)


def _show_sample_info():
    """Show placeholder info when no image is uploaded."""
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="card">
            <div class="card-title">🎯 Detection</div>
            <p style="color:#9999bb; font-size:0.85rem;">
                YOLOv8 detects 22 types of chest radiological findings
                including nodules, masses, consolidation, and pleural abnormalities.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card">
            <div class="card-title">🌡 Explainability</div>
            <p style="color:#9999bb; font-size:0.85rem;">
                EigenCAM heatmaps show exactly which regions of the X-ray
                the AI is focusing on, making detections interpretable.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="card">
            <div class="card-title">📊 Metrics</div>
            <p style="color:#9999bb; font-size:0.85rem;">
                Each detection includes confidence score (0–100%),
                severity classification, and precise bounding box coordinates.
            </p>
        </div>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
