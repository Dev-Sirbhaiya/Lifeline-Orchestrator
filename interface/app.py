"""
Streamlit dashboard for Lifeline CTG risk orchestration.

This app wraps the agents in an interactive UI that allows selecting
different training modes for each modality (numeric, vision, audio) and
choosing a reinforcement learning escalation profile. It presents the
results clearly for non‑technical audiences with definitions and charts.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix

# Ensure project root is importable when running "streamlit run interface/app.py"
CURR = Path(__file__).resolve()
ROOT = CURR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from agents.ingestion_qc import IngestionQCAgent
from agents.numerics import CTGNumericsAgent
from agents.vision import StripVisionAgent
from agents.audio import AudioAnomalyAgent
from agents.fusion import FusionArbiter, StackingFusionArbiter
from agents.rl import RLEscalationAgent
from utils.metrics import compute_core_metrics

# -------------------------------------------------------------------
# Page configuration
# -------------------------------------------------------------------
st.set_page_config(page_title="Lifeline Orchestrator", layout="wide", page_icon="🩺")
st.title("Lifeline Orchestrator — CTG Risk Dashboard")

DATA_PATH = ROOT / "data" / "ctg.xlsx"

# -------------------------------------------------------------------
# Sidebar: controls
# -------------------------------------------------------------------
with st.sidebar:
    st.header("🔧 Controls")
    st.caption("Dataset file expected at:")
    st.markdown("``data/ctg.xlsx`` (sheet: **Raw Data**)\n")
    # Model modes
    st.subheader("Model Modes")
    v_mode = st.selectbox("Vision", ["standard", "high"], index=0, help="Higher mode = longer CNN training")
    a_mode = st.selectbox("Audio",  ["standard", "high"], index=0, help="Higher mode = longer audio training")
    n_mode = st.selectbox("Numerics", ["standard", "high"], index=0, help="Higher mode = larger ensembles and more synthetic data")
    rl_prof = st.selectbox("RL profile", ["original", "conservative", "aggressive"], index=0, help="Escalation policy behaviour")
    st.subheader("Data Sampling")
    st.caption("Larger sample = slower but stronger training.")

# -------------------------------------------------------------------
# Load data & quality control
# -------------------------------------------------------------------
if not DATA_PATH.exists():
    st.error("❌ Missing dataset. Place **ctg.xlsx** in `data/` (sheet name 'Raw Data').")
    st.stop()

st.info("📥 Loading data & running QC…")
df, quality = IngestionQCAgent().process(str(DATA_PATH))
st.success(f"✅ Loaded **{len(df)} rows** | QC score ≈ **{quality.get('overall_quality_score', 0):.2f}**")

# Subset slider
N = st.sidebar.slider("Subset size", min_value=100, max_value=int(len(df)), value=min(500, int(len(df))), step=50)
df = df.sample(N, random_state=42).reset_index(drop=True)
st.caption("⚡ Training on a subset for speed. Increase for stronger results.")

# -------------------------------------------------------------------
# Split data
# -------------------------------------------------------------------
df_train, df_test = train_test_split(df, test_size=0.2, stratify=df['NSP'], random_state=42)

# -------------------------------------------------------------------
# Train agents
# -------------------------------------------------------------------
with st.spinner("🧠 Training individual agents…"):
    num = CTGNumericsAgent(use_synthetic=True, mode=n_mode)
    vis = StripVisionAgent(epochs=8, mode=v_mode)
    aud = AudioAnomalyAgent(epochs=12, mode=a_mode)
    m_num = num.train(df_train)
    m_vis = vis.train(df_train)
    m_aud = aud.train(df_train)

# -------------------------------------------------------------------
# Metric definitions
# -------------------------------------------------------------------
st.markdown("### 📊 What do these metrics mean?")
with st.expander("Metric definitions", expanded=False):
    st.markdown("""
* **Balanced Accuracy** – Average recall across all classes. Robust to class imbalance.
* **Macro F1** – Average F1 score across classes. Balances precision and recall.
* **Pathologic Recall** – Recall on the high‑risk class. Higher is safer.
* **Uncertainty (entropy)** – How uncertain the fused model is (0 = confident, 1 = very uncertain).
* **Disagreement** – Fraction of agents disagreeing on the predicted class (0 = all agree, 1 = all disagree).
    """)

# -------------------------------------------------------------------
# Agent metrics display
# -------------------------------------------------------------------
st.markdown("### 🤖 Agent metrics (on training)")
col1, col2, col3 = st.columns(3)

def show_agent_metrics(col, title: str, metrics: dict):
    col.markdown(f"#### {title}")
    col.metric("Balanced Accuracy", f"{metrics.get('balanced_accuracy', 0):.3f}")
    col.metric("Macro F1", f"{metrics.get('macro_f1', 0):.3f}")
    pr = metrics.get('pathologic_recall')
    col.metric("Pathologic Recall", f"{pr:.3f}" if pr is not None else "N/A")

show_agent_metrics(col1, "Numeric", m_num)
show_agent_metrics(col2, "Vision", m_vis)
show_agent_metrics(col3, "Audio", m_aud)

# -------------------------------------------------------------------
# Prepare validation/test for fusion
# -------------------------------------------------------------------
df_val, df_test2 = train_test_split(df_test, test_size=0.5, stratify=df_test['NSP'], random_state=7)
P_val = {
    "Numeric": num.predict_proba(df_val),
    "Vision": vis.predict_proba(df_val),
    "Audio": aud.predict_proba(df_val),
}
P_test = {
    "Numeric": num.predict_proba(df_test2),
    "Vision": vis.predict_proba(df_test2),
    "Audio": aud.predict_proba(df_test2),
}
y_true = df_test2['NSP'].values

# -------------------------------------------------------------------
# Fusion: Weighted baseline
# -------------------------------------------------------------------
perf = {"Numeric": m_num, "Vision": m_vis, "Audio": m_aud}
fus = FusionArbiter(); fus.fit_weights(perf)
fused_old, unc_old, dis_old = fus.fuse_proba(P_test)
y_pred_old = fused_old.argmax(1)
old_metrics = compute_core_metrics(y_true, y_pred_old)

# -------------------------------------------------------------------
# Fusion: Learned stacking with performance weighting
# -------------------------------------------------------------------
stacker = StackingFusionArbiter()

try:
    stacker.fit(P_val, df_val['NSP'].values, perf=perf)
except TypeError:
    stacker.fit(P_val, df_val['NSP'].values)
fused_new = stacker.predict_proba(P_test)
fused_unc = stacker.entropy(fused_new)
fused_dis = stacker.disagreement(P_test)
y_pred_new = fused_new.argmax(1)
new_metrics = compute_core_metrics(y_true, y_pred_new)

# -------------------------------------------------------------------
# Fusion comparison table
# -------------------------------------------------------------------
st.markdown("### 🔁 Fusion comparison")
fusion_df = pd.DataFrame({
    "Metric": ["Balanced Accuracy", "Macro F1", "Pathologic Recall"],
    "Stacking (learned)": [
        round(new_metrics.get("balanced_accuracy", 0), 3),
        round(new_metrics.get("macro_f1", 0), 3),
        round(new_metrics.get("pathologic_recall", 0) if new_metrics.get("pathologic_recall") is not None else 0, 3),
    ],
    "Weighted (baseline)": [
        round(old_metrics.get("balanced_accuracy", 0), 3),
        round(old_metrics.get("macro_f1", 0), 3),
        round(old_metrics.get("pathologic_recall", 0) if old_metrics.get("pathologic_recall") is not None else 0, 3),
    ],
    "Best Single (Numeric)": [
        round(m_num.get("balanced_accuracy", 0), 3),
        round(m_num.get("macro_f1", 0), 3),
        round(m_num.get("pathologic_recall", 0) if m_num.get("pathologic_recall") is not None else 0, 3),
    ],
})
st.dataframe(fusion_df, use_container_width=True)

def fusion_takeaway() -> str:
    if new_metrics.get("balanced_accuracy", 0) > m_num.get("balanced_accuracy", 0):
        return "✅ **Learned fusion beats Numeric** – multimodal synergy wins."
    if old_metrics.get("balanced_accuracy", 0) > m_num.get("balanced_accuracy", 0):
        return "✅ **Weighted fusion beats Numeric** – simple weighting helps."
    return "ℹ️ **Numeric remains strongest** – other modalities may add noise."

st.caption(fusion_takeaway())

# -------------------------------------------------------------------
# Confusion matrix
# -------------------------------------------------------------------
st.markdown("### 🧩 Confusion matrix (Stacking fusion)")
cm = confusion_matrix(y_true, y_pred_new, labels=[0, 1, 2])
cm_df = pd.DataFrame(cm, index=[f"True {c}" for c in [0, 1, 2]], columns=[f"Pred {c}" for c in [0, 1, 2]])
st.dataframe(cm_df, use_container_width=True)
st.caption("Rows are true classes; columns are predicted classes.")

# -------------------------------------------------------------------
# RL recommendations
# -------------------------------------------------------------------
st.markdown("### 🎮 RL recommendations (first 10 cases)")
rl_agent = RLEscalationAgent(profile=rl_prof)
rl_sample = rl_agent.recommend(fused_new[:10], fused_unc[:10])
st.json({"actions": rl_sample})

# -------------------------------------------------------------------
# Single test case inspection
# -------------------------------------------------------------------
st.markdown("### 🔎 Inspect a single test case")
idx = st.number_input("Row index", 0, len(df_test2) - 1, 0)
idx_int = int(idx)
row_proba = fused_new[idx_int]
row_unc = fused_unc[idx_int]
row_dis = fused_dis[idx_int]
pred_class = int(np.argmax(row_proba))
true_class = int(y_true[idx_int])
col_left, col_right = st.columns([0.4, 0.6])
with col_left:
    st.write("**Predicted probabilities:**", row_proba.round(4).tolist())
    st.write("**Uncertainty (entropy):**", float(row_unc))
    st.write("**Agent disagreement:**", float(row_dis))
    st.write("**Predicted class:**", pred_class)
    st.write("**True class:**", true_class)
    st.write("**RL decision:**", rl_agent.recommend(row_proba[None, :], np.array([row_unc]))[0])
with col_right:
    # probability bar chart
    bar_df = pd.DataFrame({"class": [0, 1, 2], "probability": row_proba})
    bar_df = bar_df.set_index("class")
    st.bar_chart(bar_df)

st.caption("Tip: increase subset size and switch to high modes to strengthen Vision/Audio if fusion underperforms.")