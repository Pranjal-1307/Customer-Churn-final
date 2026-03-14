
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# 🔮 ChurnVision — Premium Customer Churn Analytics Dashboard
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

# ─────────────────────────── Page Config ───────────────────────────
st.set_page_config(
    page_title="Telecom Customer Churn Analysis",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────── Theme Constants ───────────────────────────
CYAN     = "#00d4ff"
PURPLE   = "#7c3aed"
MAGENTA  = "#e91e8a"
EMERALD  = "#10b981"
ROSE     = "#f43f5e"
AMBER    = "#f59e0b"
SLATE    = "#94a3b8"
BG_DARK  = "#0f0f1a"
BG_CARD  = "rgba(255,255,255,0.04)"
NEON_COLORS = [CYAN, PURPLE, MAGENTA, "#06b6d4", "#a78bfa", "#fb7185", EMERALD, AMBER]

# ─────────────────────────── CSS Theme ───────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

    /* ─── Global ─── */
    .stApp {
        font-family: 'Inter', sans-serif;
        background: linear-gradient(160deg, #0f0f1a 0%, #1a1a2e 40%, #16213e 100%);
        color: #e2e8f0;
    }
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 0rem; padding-bottom: 1rem; max-width: 1400px; }

    /* ─── Header ─── */
    .dash-header {
        background: linear-gradient(135deg, rgba(124,58,237,0.15) 0%, rgba(0,212,255,0.08) 50%, rgba(233,30,138,0.1) 100%);
        border: 1px solid rgba(0,212,255,0.15);
        border-radius: 16px;
        padding: 20px 32px;
        margin: 0.5rem 0 1.2rem 0;
        display: flex; align-items: center; justify-content: space-between;
        backdrop-filter: blur(20px);
    }
    .dash-header .title {
        font-size: 1.8rem; font-weight: 800;
        background: linear-gradient(135deg, #00d4ff 0%, #7c3aed 50%, #e91e8a 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
    }
    .dash-header .subtitle { color: #94a3b8; font-size: 0.85rem; font-weight: 400; margin-top: 2px; }

    /* ─── Dataset Pill ─── */
    .dataset-pill {
        display: inline-flex; align-items: center; gap: 6px;
        background: linear-gradient(135deg, rgba(0,212,255,0.15), rgba(124,58,237,0.15));
        border: 1px solid rgba(0,212,255,0.3);
        padding: 6px 16px; border-radius: 50px;
        font-size: 0.8rem; font-weight: 600; color: #00d4ff;
        margin-bottom: 16px;
    }

    /* ─── Tabs ─── */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: rgba(255,255,255,0.03);
        padding: 5px;
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,0.06);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px; color: #94a3b8; font-weight: 600;
        font-size: 0.85rem; padding: 10px 20px;
        background: transparent; border: none;
        transition: all 0.3s ease;
    }
    .stTabs [data-baseweb="tab"]:hover { color: #00d4ff; background: rgba(0,212,255,0.05); }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0,212,255,0.2), rgba(124,58,237,0.2)) !important;
        color: #00d4ff !important;
        border: 1px solid rgba(0,212,255,0.3) !important;
        box-shadow: 0 0 20px rgba(0,212,255,0.1);
    }
    .stTabs [data-baseweb="tab-highlight"],
    .stTabs [data-baseweb="tab-border"] { display: none; }

    /* ─── KPI Card ─── */
    .kpi-card {
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px; padding: 20px 16px;
        text-align: center; position: relative; overflow: hidden;
        transition: all 0.3s ease;
    }
    .kpi-card::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #00d4ff, #7c3aed, #e91e8a);
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: rgba(0,212,255,0.25);
        box-shadow: 0 8px 32px rgba(0,212,255,0.1);
    }
    .kpi-value {
        font-size: 1.8rem; font-weight: 800;
        background: linear-gradient(135deg, #00d4ff, #7c3aed);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        line-height: 1.2; margin-bottom: 4px;
    }
    .kpi-label { font-size: 0.7rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 1px; }

    /* high-risk accent */
    .kpi-card.accent-rose::before { background: linear-gradient(90deg, #f43f5e, #e91e8a); }
    .kpi-card.accent-rose .kpi-value {
        background: linear-gradient(135deg, #f43f5e, #e91e8a);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .kpi-card.accent-emerald::before { background: linear-gradient(90deg, #10b981, #06b6d4); }
    .kpi-card.accent-emerald .kpi-value {
        background: linear-gradient(135deg, #10b981, #06b6d4);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }

    /* ─── Glass Card ─── */
    .glass-card {
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px; padding: 24px;
        margin-bottom: 16px;
    }
    .glass-card h3 {
        font-size: 1.1rem; font-weight: 700; margin-bottom: 16px;
        background: linear-gradient(135deg, #00d4ff, #7c3aed);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }

    /* ─── Section Title ─── */
    .section-title {
        font-size: 1rem; font-weight: 700; color: #e2e8f0;
        margin: 20px 0 12px 0; padding-bottom: 8px;
        border-bottom: 2px solid rgba(0,212,255,0.2);
    }

    /* ─── Insight Card ─── */
    .insight-card {
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px; padding: 28px 32px;
        margin-bottom: 16px; position: relative; overflow: hidden;
    }
    .insight-card::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #00d4ff, #7c3aed, #e91e8a);
    }
    .insight-card h3 {
        font-size: 1.15rem; font-weight: 700;
        background: linear-gradient(135deg, #00d4ff, #7c3aed);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 14px;
    }
    .insight-card ul { padding-left: 18px; }
    .insight-card li { margin-bottom: 10px; line-height: 1.65; color: #cbd5e1; font-size: 0.92rem; }
    .insight-card strong { color: #00d4ff; font-weight: 700; }

    /* ─── Prediction Result ─── */
    .pred-result {
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 20px; padding: 36px; text-align: center;
        position: relative; overflow: hidden; margin-top: 16px;
    }
    .pred-result::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; height: 4px;
        background: linear-gradient(90deg, #00d4ff, #7c3aed, #e91e8a);
    }
    .pred-result .prob { font-size: 3.5rem; font-weight: 900; margin: 12px 0; }
    .pred-result .verdict {
        font-size: 1.2rem; font-weight: 700; padding: 10px 28px;
        border-radius: 50px; display: inline-block; margin-top: 12px;
    }

    /* ─── Model Card ─── */
    .model-card {
        background: rgba(255,255,255,0.04);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px; padding: 24px;
        margin-bottom: 16px; position: relative; overflow: hidden;
    }
    .model-card::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #00d4ff, #7c3aed);
    }
    .model-card h4 {
        background: linear-gradient(135deg, #00d4ff, #7c3aed);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        font-weight: 700; margin-bottom: 14px; font-size: 1.1rem;
    }
    .metric-grid {
        display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px;
    }
    .metric-item {
        text-align: center;
        background: rgba(0,212,255,0.06);
        border: 1px solid rgba(0,212,255,0.12);
        border-radius: 12px; padding: 14px 8px;
    }
    .metric-item .val { font-size: 1.3rem; font-weight: 800; color: #00d4ff; }
    .metric-item .lbl { font-size: 0.65rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }

    /* ─── Divider ─── */
    .neon-divider {
        height: 2px;
        background: linear-gradient(90deg, #00d4ff, #7c3aed, #e91e8a, transparent);
        border: none; margin: 14px 0; border-radius: 2px; opacity: 0.5;
    }

    /* ─── Selectbox, radio ─── */
    .stSelectbox label, .stRadio label, .stNumberInput label {
        font-weight: 600; color: #94a3b8 !important; font-size: 0.78rem;
        text-transform: uppercase; letter-spacing: 0.3px;
    }

    /* ─── Best Model Badge ─── */
    .best-badge {
        display: inline-flex; align-items: center; gap: 6px;
        background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(6,182,212,0.15));
        border: 1px solid rgba(16,185,129,0.3);
        padding: 8px 20px; border-radius: 50px;
        font-size: 0.9rem; font-weight: 700; color: #10b981;
    }

    /* ─── Feature Importance Table ─── */
    .feat-table {
        width: 100%; border-collapse: collapse;
    }
    .feat-table th {
        text-align: left; padding: 10px 12px; font-size: 0.75rem;
        color: #64748b; text-transform: uppercase; letter-spacing: 0.5px;
        border-bottom: 1px solid rgba(255,255,255,0.08);
    }
    .feat-table td {
        padding: 8px 12px; font-size: 0.85rem; color: #cbd5e1;
        border-bottom: 1px solid rgba(255,255,255,0.04);
    }
    .feat-table tr:hover { background: rgba(0,212,255,0.04); }
    .feat-rank {
        display: inline-flex; align-items: center; justify-content: center;
        width: 24px; height: 24px; border-radius: 8px;
        background: rgba(0,212,255,0.12); color: #00d4ff;
        font-weight: 700; font-size: 0.75rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────── Header ───────────────────────────
st.markdown("""
<div class="dash-header">
    <div>
        <div class="title">Telecom Customer Churn Analysis</div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────── Dataset Selector ───────────────────────────
sel_col, _, _ = st.columns([1.2, 1, 4])
with sel_col:
    dataset_choice = st.selectbox("🗂️ Dataset", ["Telco", "Cell2Cell"], key="ds")

ds_key = "telco" if dataset_choice == "Telco" else "cell2cell"
model_dir_key = "telco" if ds_key == "telco" else "cell"
processed_dir = f"data/processed_{model_dir_key}"

# ─────────────────────────── Data Loading ───────────────────────────
@st.cache_data
def load_raw(name):
    df = pd.read_csv(f"data/{name}.csv")
    df.columns = df.columns.str.strip()
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(0, inplace=True)
    # Standardize churn column to string Yes/No
    if 'Churn' in df.columns:
        if df['Churn'].dtype in ['int64', 'float64']:
            df['Churn'] = df['Churn'].map({1: 'Yes', 0: 'No'})
    return df

@st.cache_data
def load_model_data(dkey):
    pdir = f"data/processed_{'telco' if dkey == 'telco' else 'cell'}"
    mdir = f"models/{'telco' if dkey == 'telco' else 'cell'}"
    X = np.load(os.path.join(pdir, 'X_test.npy'), allow_pickle=True)
    y = np.load(os.path.join(pdir, 'y_test.npy'), allow_pickle=True)
    models = {
        'Logistic Regression': joblib.load(os.path.join(mdir, 'logreg.pkl')),
        'Random Forest': joblib.load(os.path.join(mdir, 'rf.pkl')),
        'XGBoost': joblib.load(os.path.join(mdir, 'xgb.pkl'))
    }
    return X, y, models

@st.cache_data
def load_top_features(dkey):
    fpath = f"models/{'telco' if dkey == 'telco' else 'cell'}/top_features.csv"
    if os.path.exists(fpath):
        return pd.read_csv(fpath)
    return None

df_raw = load_raw(ds_key)

# ─────────────────────────── Helpers ───────────────────────────
def kpi_card(value, label, accent=""):
    cls = f"kpi-card {accent}" if accent else "kpi-card"
    return f'<div class="{cls}"><div class="kpi-value">{value}</div><div class="kpi-label">{label}</div></div>'

def format_currency(val):
    if val >= 1_000_000: return f"${val/1_000_000:.2f}M"
    elif val >= 1_000: return f"${val/1_000:.1f}K"
    return f"${val:.2f}"

def dark_layout(fig, height=360):
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", size=11, color="#94a3b8"),
        margin=dict(l=40, r=20, t=50, b=40),
        height=height,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5,
            font=dict(size=10, color="#94a3b8"),
            bgcolor="rgba(0,0,0,0)"
        ),
        title_font=dict(size=14, color="#e2e8f0"),
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(255,255,255,0.08)", tickfont=dict(color="#64748b"))
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.04)", linecolor="rgba(255,255,255,0.08)", tickfont=dict(color="#64748b"))
    return fig

def get_cat_cols(df):
    return df.select_dtypes(include='object').columns.drop('Churn', errors='ignore').tolist()

def get_num_cols(df):
    return df.select_dtypes(include=['int64', 'float64']).columns.tolist()

def get_charge_col(df):
    for c in ['MonthlyCharges', 'MonthlyRevenue']:
        if c in df.columns: return c
    return None

def get_total_col(df):
    for c in ['TotalCharges', 'TotalRecurringCharge']:
        if c in df.columns: return c
    return None

def get_tenure_col(df):
    for c in ['tenure', 'MonthsInService']:
        if c in df.columns: return c
    return None

charge_col = get_charge_col(df_raw)
total_col = get_total_col(df_raw)
tenure_col = get_tenure_col(df_raw)
cat_cols = get_cat_cols(df_raw)
num_cols = get_num_cols(df_raw)

# ─────────────────────────── Tabs ───────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📊 Data Analysis",
    "🔮 Predict Churn",
    "📋 Model Evaluation"
])


# ═══════════════════════════════════════════════════════════════════
#  TAB 1 — DATA ANALYSIS DASHBOARD
# ═══════════════════════════════════════════════════════════════════
with tab1:
    st.markdown(f'<div class="dataset-pill">📊 {dataset_choice} Dataset</div>', unsafe_allow_html=True)

    # ── KPI Row ──
    total = len(df_raw)
    churned = df_raw[df_raw['Churn'] == 'Yes'].shape[0]
    stayed = total - churned
    churn_rate = churned / total if total > 0 else 0
    avg_charge = df_raw[charge_col].mean() if charge_col else 0
    avg_tenure = df_raw[tenure_col].mean() if tenure_col else 0
    revenue_risk = df_raw[df_raw['Churn']=='Yes'][charge_col].sum() if charge_col else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1: st.markdown(kpi_card(f"{total:,}", "Total Customers"), unsafe_allow_html=True)
    with k2: st.markdown(kpi_card(f"{churned:,}", "Churned", "accent-rose"), unsafe_allow_html=True)
    with k3: st.markdown(kpi_card(f"{churn_rate:.1%}", "Churn Rate", "accent-rose"), unsafe_allow_html=True)
    with k4: st.markdown(kpi_card(format_currency(revenue_risk), "Revenue at Risk", "accent-rose"), unsafe_allow_html=True)
    with k5: st.markdown(kpi_card(f"{avg_tenure:.0f} mo", "Avg Tenure", "accent-emerald"), unsafe_allow_html=True)

    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    # ── Section 1: Churn Distribution ──
    st.markdown('<div class="section-title">📈 Churn Distribution</div>', unsafe_allow_html=True)
    cd1, cd2 = st.columns(2)
    with cd1:
        churn_counts = df_raw['Churn'].value_counts().reset_index()
        churn_counts.columns = ['Churn', 'Count']
        fig = px.pie(churn_counts, names='Churn', values='Count',
                     color_discrete_sequence=[CYAN, ROSE],
                     title="Churn Proportion", hole=0.55)
        fig.update_traces(textposition='outside', textinfo='label+percent+value',
                          textfont=dict(color='#94a3b8'))
        st.plotly_chart(dark_layout(fig, 340), use_container_width=True, key="eda_churn_donut")

    with cd2:
        fig = px.bar(churn_counts, x='Churn', y='Count', color='Churn',
                     color_discrete_sequence=[CYAN, ROSE],
                     title="Churned vs Retained")
        fig.update_layout(showlegend=False)
        fig.update_traces(texttemplate='%{y:,}', textposition='outside',
                          textfont=dict(color='#94a3b8'))
        st.plotly_chart(dark_layout(fig, 340), use_container_width=True, key="eda_churn_bar")

    # ── Section 2: Demographic Analysis ──
    st.markdown('<div class="section-title">👥 Demographic Analysis</div>', unsafe_allow_html=True)
    if ds_key == 'telco':
        demo_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents']
    else:
        demo_cols = [c for c in ['CreditRating', 'MaritalStatus', 'Occupation', 'PrizmCode'] if c in df_raw.columns]

    demo_cols_valid = [c for c in demo_cols if c in df_raw.columns]
    if demo_cols_valid:
        cols_per_row = min(len(demo_cols_valid), 4)
        demo_row = st.columns(cols_per_row)
        for i, col in enumerate(demo_cols_valid[:4]):
            with demo_row[i]:
                df_plot = df_raw.copy()
                if col == 'SeniorCitizen':
                    df_plot[col] = df_plot[col].map({0: 'No', 1: 'Yes'})
                grp = df_plot.groupby([col, 'Churn']).size().reset_index(name='Count')
                fig = px.bar(grp, x=col, y='Count', color='Churn', barmode='group',
                             color_discrete_sequence=[CYAN, ROSE],
                             title=f"Churn by {col}")
                fig.update_layout(showlegend=(i==0))
                fig.update_xaxes(tickangle=45 if len(df_raw[col].unique()) > 4 else 0)
                st.plotly_chart(dark_layout(fig, 320), use_container_width=True, key=f"eda_demo_{i}")

    # ── Section 3: Service-Level Analysis ──
    st.markdown('<div class="section-title">🛠️ Service-Level Analysis</div>', unsafe_allow_html=True)
    if ds_key == 'telco':
        svc_cols = ['InternetService', 'OnlineSecurity', 'TechSupport', 'StreamingTV',
                    'StreamingMovies', 'OnlineBackup', 'DeviceProtection', 'Contract', 'PaymentMethod']
    else:
        svc_cols = [c for c in ['HandsetWebCapable', 'MadeCallToRetentionTeam', 'NewCellphoneUser',
                                'NotNewCellphoneUser', 'ChildrenInHH', 'HandsetRefurbished',
                                'TruckOwner', 'RVOwner', 'Homeownership', 'BuysViaMailOrder']
                    if c in df_raw.columns]

    svc_valid = [c for c in svc_cols if c in df_raw.columns]
    for row_start in range(0, len(svc_valid), 4):
        row_items = svc_valid[row_start:row_start+4]
        svc_row = st.columns(len(row_items))
        for i, svc in enumerate(row_items):
            with svc_row[i]:
                grp = df_raw.groupby([svc, 'Churn']).size().reset_index(name='Count')
                fig = px.bar(grp, x=svc, y='Count', color='Churn', barmode='group',
                             color_discrete_sequence=[CYAN, ROSE], title=svc)
                fig.update_layout(showlegend=False)
                fig.update_xaxes(title="", tickangle=45)
                st.plotly_chart(dark_layout(fig, 290), use_container_width=True,
                               key=f"eda_svc_{row_start}_{i}")

    # ── Section 4: Financial Analysis ──
    st.markdown('<div class="section-title">💰 Financial Analysis</div>', unsafe_allow_html=True)
    fin1, fin2 = st.columns(2)

    if charge_col:
        with fin1:
            fig = px.box(df_raw, x='Churn', y=charge_col, color='Churn',
                         color_discrete_sequence=[CYAN, ROSE],
                         title=f"{charge_col} Distribution by Churn")
            fig.update_layout(showlegend=False)
            st.plotly_chart(dark_layout(fig, 340), use_container_width=True, key="eda_fin_box1")

    if total_col and charge_col:
        with fin2:
            fig = px.scatter(df_raw.sample(min(2000, len(df_raw)), random_state=42),
                             x=charge_col, y=total_col, color='Churn',
                             color_discrete_sequence=[CYAN, ROSE],
                             title=f"{charge_col} vs {total_col}",
                             opacity=0.5)
            fig.update_layout(showlegend=True)
            st.plotly_chart(dark_layout(fig, 340), use_container_width=True, key="eda_fin_scatter")
    elif ds_key == 'cell2cell' and 'MonthlyMinutes' in df_raw.columns:
        with fin2:
            fig = px.scatter(df_raw.sample(min(2000, len(df_raw)), random_state=42),
                             x='MonthlyMinutes', y='MonthlyRevenue', color='Churn',
                             color_discrete_sequence=[CYAN, ROSE],
                             title="Monthly Minutes vs Revenue",
                             opacity=0.5)
            st.plotly_chart(dark_layout(fig, 340), use_container_width=True, key="eda_fin_scatter_cell")

    # ── Section 5: Tenure Analysis ──
    if tenure_col:
        st.markdown('<div class="section-title">⏳ Tenure Analysis</div>', unsafe_allow_html=True)
        ten1, ten2 = st.columns(2)
        with ten1:
            fig = px.histogram(df_raw, x=tenure_col, color='Churn', barmode='overlay',
                               color_discrete_sequence=[CYAN, ROSE],
                               title=f"{tenure_col} Distribution by Churn",
                               nbins=30, opacity=0.7)
            st.plotly_chart(dark_layout(fig, 340), use_container_width=True, key="eda_tenure_hist")

        with ten2:
            df_t = df_raw.copy()
            max_t = df_t[tenure_col].max()
            if max_t > 60:
                bins = [0, 6, 12, 24, 36, 48, 60, int(max_t) + 1]
                labels = ['0-6m', '6-12m', '1-2yr', '2-3yr', '3-4yr', '4-5yr', '5+yr']
            else:
                bins = [0, 6, 12, 24, 36, 48, 60, 72]
                labels = ['0-6m', '6-12m', '1-2yr', '2-3yr', '3-4yr', '4-5yr', '5-6yr']
            df_t['tenure_grp'] = pd.cut(df_t[tenure_col], bins=bins, labels=labels, include_lowest=True)
            rate_by_tenure = df_t.groupby('tenure_grp', observed=False).apply(
                lambda x: (x['Churn'] == 'Yes').mean(), include_groups=False
            ).reset_index(name='Churn Rate')
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=rate_by_tenure['tenure_grp'], y=rate_by_tenure['Churn Rate'],
                mode='lines+markers+text',
                line=dict(color=CYAN, width=3),
                marker=dict(size=10, color=PURPLE, line=dict(width=2, color=CYAN)),
                text=[f"{v:.0%}" for v in rate_by_tenure['Churn Rate']],
                textposition='top center', textfont=dict(color='#94a3b8', size=10)
            ))
            fig.update_layout(title="Churn Rate by Tenure Group")
            fig.update_yaxes(tickformat='.0%')
            st.plotly_chart(dark_layout(fig, 340), use_container_width=True, key="eda_tenure_rate")

    # ── Section 6: Correlation Analysis ──
    st.markdown('<div class="section-title">🔗 Correlation Analysis</div>', unsafe_allow_html=True)
    corr_df = df_raw[num_cols].copy()
    # Add Churn as numeric
    corr_df['Churn_Num'] = (df_raw['Churn'] == 'Yes').astype(int)
    corr_matrix = corr_df.corr()
    # Select top correlated features with churn
    churn_corr = corr_matrix['Churn_Num'].drop('Churn_Num').abs().sort_values(ascending=False)
    top_corr_feats = churn_corr.head(10).index.tolist() + ['Churn_Num']
    sub_corr = corr_matrix.loc[top_corr_feats, top_corr_feats]

    fig = px.imshow(sub_corr, text_auto='.2f',
                    color_continuous_scale=['#1a1a2e', '#0f3460', '#00d4ff', '#7c3aed', '#e91e8a'],
                    title="Top Feature Correlations with Churn")
    fig.update_layout(coloraxis_showscale=True)
    fig.update_coloraxes(colorbar=dict(tickfont=dict(color='#64748b')))
    st.plotly_chart(dark_layout(fig, 480), use_container_width=True, key="eda_corr")

    # ── Section 7: Key Insights & Recommendations ──
    st.markdown('<div class="section-title">💡 Insights & Recommendations</div>', unsafe_allow_html=True)
    ins1, ins2 = st.columns(2)

    if ds_key == 'telco':
        fiber_churned = df_raw[(df_raw.get('InternetService', pd.Series()) == 'Fiber optic') & (df_raw['Churn'] == 'Yes')].shape[0] if 'InternetService' in df_raw.columns else 0
        fiber_pct = fiber_churned / churned if churned > 0 else 0
        mtm_churned = df_raw[(df_raw.get('Contract', pd.Series()) == 'Month-to-month') & (df_raw['Churn'] == 'Yes')].shape[0] if 'Contract' in df_raw.columns else 0
        mtm_pct = mtm_churned / churned if churned > 0 else 0
        no_sec = df_raw[(df_raw.get('OnlineSecurity', pd.Series()) == 'No') & (df_raw['Churn'] == 'Yes')].shape[0] if 'OnlineSecurity' in df_raw.columns else 0
        no_tech = df_raw[(df_raw.get('TechSupport', pd.Series()) == 'No') & (df_raw['Churn'] == 'Yes')].shape[0] if 'TechSupport' in df_raw.columns else 0

        with ins1:
            st.markdown(f"""
            <div class="insight-card">
                <h3>📋 Key Findings</h3>
                <ul>
                    <li><strong>{churned:,}</strong> customers churned — churn rate is <strong>{churn_rate:.0%}</strong>.</li>
                    <li><strong>{mtm_pct:.0%}</strong> of churned customers were on <strong>Month-to-Month</strong> contracts.</li>
                    <li><strong>{fiber_pct:.0%}</strong> of churned customers used <strong>Fiber Optic</strong> internet.</li>
                    <li>Churned customers without <strong>Online Security</strong>: <strong>{no_sec:,}</strong>.</li>
                    <li>Churned customers without <strong>Tech Support</strong>: <strong>{no_tech:,}</strong>.</li>
                    <li>Revenue at risk from churned customers: <strong>{format_currency(revenue_risk)}</strong>.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        with ins2:
            st.markdown("""
            <div class="insight-card">
                <h3>💡 Recommendations</h3>
                <ul>
                    <li>Incentivize migration from <strong>Month-to-Month</strong> to <strong>1-Year / 2-Year</strong> contracts.</li>
                    <li>Investigate <strong>Fiber Optic</strong> service quality — highest churn rate among ISP types.</li>
                    <li>Bundle <strong>Online Security</strong> and <strong>Tech Support</strong> as default or discounted add-ons.</li>
                    <li>Focus retention campaigns on customers in their <strong>first 12 months</strong>.</li>
                    <li>Offer targeted discounts to <strong>high-value</strong> month-to-month customers.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    else:
        avg_rev_churned = df_raw[df_raw['Churn']=='Yes']['MonthlyRevenue'].mean() if 'MonthlyRevenue' in df_raw.columns else 0
        avg_rev_stayed = df_raw[df_raw['Churn']=='No']['MonthlyRevenue'].mean() if 'MonthlyRevenue' in df_raw.columns else 0
        avg_calls_churned = df_raw[df_raw['Churn']=='Yes']['CustomerCareCalls'].mean() if 'CustomerCareCalls' in df_raw.columns else 0
        avg_calls_stayed = df_raw[df_raw['Churn']=='No']['CustomerCareCalls'].mean() if 'CustomerCareCalls' in df_raw.columns else 0
        avg_months_churned = df_raw[df_raw['Churn']=='Yes']['MonthsInService'].mean() if 'MonthsInService' in df_raw.columns else 0

        with ins1:
            st.markdown(f"""
            <div class="insight-card">
                <h3>📋 Key Findings — Cell2Cell</h3>
                <ul>
                    <li><strong>{churned:,}</strong> customers churned out of <strong>{total:,}</strong> — rate: <strong>{churn_rate:.0%}</strong>.</li>
                    <li>Churned avg monthly revenue: <strong>${avg_rev_churned:.2f}</strong> vs retained: <strong>${avg_rev_stayed:.2f}</strong>.</li>
                    <li>Churned avg care calls: <strong>{avg_calls_churned:.1f}</strong> vs retained: <strong>{avg_calls_stayed:.1f}</strong>.</li>
                    <li>Average tenure of churned: <strong>{avg_months_churned:.0f} months</strong>.</li>
                    <li>Revenue at risk: <strong>{format_currency(revenue_risk)}</strong>.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
        with ins2:
            st.markdown("""
            <div class="insight-card">
                <h3>💡 Recommendations</h3>
                <ul>
                    <li>Focus retention on customers in their <strong>first 12 months</strong> of service.</li>
                    <li>Proactively reach out to customers with <strong>high customer care call volumes</strong>.</li>
                    <li>Offer <strong>loyalty incentives</strong> and contract lock-ins to reduce early churn.</li>
                    <li>Investigate <strong>overage minutes</strong> and <strong>dropped calls</strong> as dissatisfaction drivers.</li>
                    <li>Build a <strong>retention scoring model</strong> to prioritize at-risk customers.</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
#  TAB 2 — PREDICT CHURN
# ═══════════════════════════════════════════════════════════════════
with tab2:
    st.markdown(f'<div class="dataset-pill">🔮 Predict — {dataset_choice}</div>', unsafe_allow_html=True)
    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    pc1, pc2 = st.columns([2.5, 1])

    with pc2:
        st.markdown('<div class="glass-card"><h3>🤖 Model Selection</h3></div>', unsafe_allow_html=True)
        model_choice = st.radio(
            "Choose Model",
            ["Logistic Regression", "Random Forest", "XGBoost"],
            horizontal=False, key="pred_model",
            label_visibility="collapsed"
        )

    model_map = {"Logistic Regression": "logreg", "Random Forest": "rf", "XGBoost": "xgb"}
    preprocessor_path = f"{processed_dir}/preprocessor.pkl"

    if os.path.exists(preprocessor_path):
        preprocessor = joblib.load(preprocessor_path)
        num_feature_names = list(preprocessor.transformers_[0][2])
        cat_feature_names = list(preprocessor.transformers_[1][2])
        all_features = num_feature_names + cat_feature_names

        df_ref = df_raw.drop('Churn', axis=1, errors='ignore')

        # ── Reverse-map top features to original columns ──
        top_feats_df = load_top_features(ds_key)
        important_original_cols = set()
        if top_feats_df is not None:
            all_top_feats = set()
            for col_name in ['LogReg_Top', 'RF_Top', 'XGB_Top']:
                if col_name in top_feats_df.columns:
                    all_top_feats.update(top_feats_df[col_name].dropna().tolist())
            for feat_name in all_top_feats:
                # Numeric features have their original name directly
                if feat_name in num_feature_names:
                    important_original_cols.add(feat_name)
                # One-hot encoded: format is x{index}_{value} → map to cat_feature_names[index]
                elif feat_name.startswith('x') and '_' in feat_name:
                    prefix = feat_name.split('_')[0]  # e.g., 'x12'
                    try:
                        cat_idx = int(prefix[1:])
                        if cat_idx < len(cat_feature_names):
                            important_original_cols.add(cat_feature_names[cat_idx])
                    except ValueError:
                        pass

        # Remove ID columns — not useful for user input
        important_original_cols.discard('CustomerID')
        important_original_cols.discard('customerID')

        # Fallback: if mapping yielded nothing, use all features
        if not important_original_cols:
            important_original_cols = set(all_features)

        # Sort to keep a stable order: numeric first, then categorical
        important_num = [f for f in num_feature_names if f in important_original_cols]
        important_cat = [f for f in cat_feature_names if f in important_original_cols]
        important_features = important_num + important_cat

        # Pre-compute defaults for ALL features (used to fill non-shown columns)
        defaults = {}
        for feat in all_features:
            if feat in num_feature_names:
                defaults[feat] = float(df_ref[feat].median()) if feat in df_ref.columns else 0.0
            else:
                defaults[feat] = df_ref[feat].mode().iloc[0] if (feat in df_ref.columns and not df_ref[feat].mode().empty) else "No"

        with pc1:
            with st.form("prediction_form"):
                st.markdown("### 📝 Enter Customer Details")
                st.caption(f"Showing **{len(important_features)} key features** identified by feature selection. Other features use default values.")
                user_input = {}
                form_cols = st.columns(3)
                for idx, feat in enumerate(important_features):
                    col_idx = idx % 3
                    label = feat.replace("_", " ").title()
                    with form_cols[col_idx]:
                        if feat in num_feature_names:
                            if feat in df_ref.columns:
                                med_val = float(df_ref[feat].median())
                                min_val = float(df_ref[feat].min())
                                max_val = float(df_ref[feat].max())
                            else:
                                med_val, min_val, max_val = 0.0, 0.0, 1000.0
                            user_input[feat] = st.number_input(
                                label, min_value=min_val, max_value=max_val * 2,
                                value=med_val, step=1.0, key=f"p_{feat}"
                            )
                        else:
                            if feat in df_ref.columns:
                                options = sorted(df_ref[feat].dropna().unique().tolist())
                                mode_val = df_ref[feat].mode().iloc[0] if not df_ref[feat].mode().empty else options[0]
                                default_idx = options.index(mode_val) if mode_val in options else 0
                            else:
                                options = ["Yes", "No"]
                                default_idx = 0
                            user_input[feat] = st.selectbox(label, options, index=default_idx, key=f"p_{feat}")
                submitted = st.form_submit_button("🔮  Predict Churn Risk", use_container_width=True)

        if submitted:
            try:
                model = joblib.load(f"models/{model_dir_key}/{model_map[model_choice]}.pkl")
                # Merge user input with defaults for all features
                full_input = {feat: defaults[feat] for feat in all_features}
                full_input.update(user_input)
                input_df = pd.DataFrame([full_input])
                x_in = preprocessor.transform(input_df)
                pred = model.predict(x_in)[0]
                prob = model.predict_proba(x_in)[0][1]
                if pred == 0:
                    color = EMERALD; emoji = "✅"; verdict = "Low Risk — Customer Likely to Stay"
                    bg = "rgba(16,185,129,0.12)"; border_c = "rgba(16,185,129,0.3)"
                else:
                    color = ROSE; emoji = "⚠️"; verdict = "High Risk — Customer Likely to Churn"
                    bg = "rgba(244,63,94,0.12)"; border_c = "rgba(244,63,94,0.3)"

                st.markdown(f"""
                <div class="pred-result" style="border-color:{border_c};">
                    <p style="font-size: 0.9rem; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 1px;">Churn Probability</p>
                    <div class="prob" style="color: {color};">{prob*100:.1f}%</div>
                    <div class="verdict" style="background: {bg}; color: {color}; border: 1px solid {border_c};">
                        {emoji} {verdict}
                    </div>
                    <p style="margin-top: 20px; color: #64748b; font-size: 0.82rem;">
                        Model: <strong style="color:#00d4ff">{model_choice}</strong> &nbsp;|&nbsp;
                        Dataset: <strong style="color:#7c3aed">{dataset_choice}</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
    else:
        st.error("⚠️ Preprocessor file not found. Run `preprocess.py` first.")


# ═══════════════════════════════════════════════════════════════════
#  TAB 3 — MODEL EVALUATION
# ═══════════════════════════════════════════════════════════════════
with tab3:
    st.markdown(f'<div class="dataset-pill">📋 Model Evaluation — {dataset_choice}</div>', unsafe_allow_html=True)
    st.markdown('<div class="neon-divider"></div>', unsafe_allow_html=True)

    try:
        X_test, y_test, models = load_model_data(ds_key)

        # ── Metrics summary ──
        summary_rows = []
        preds_dict = {}
        probas_dict = {}
        for name, model in models.items():
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            preds_dict[name] = y_pred
            probas_dict[name] = y_proba
            summary_rows.append({
                'Model': name,
                'Accuracy': accuracy_score(y_test, y_pred),
                'Precision': precision_score(y_test, y_pred),
                'Recall': recall_score(y_test, y_pred),
                'F1-Score': f1_score(y_test, y_pred),
                'ROC AUC': roc_auc_score(y_test, y_proba)
            })
        summary_df = pd.DataFrame(summary_rows)

        # Best model
        best_f1_model = summary_df.loc[summary_df['F1-Score'].idxmax(), 'Model']
        best_f1_val = summary_df['F1-Score'].max()
        best_auc_model = summary_df.loc[summary_df['ROC AUC'].idxmax(), 'Model']
        best_auc_val = summary_df['ROC AUC'].max()

        b1, b2 = st.columns(2)
        with b1:
            st.markdown(f'<div class="best-badge">🏆 Best F1-Score: {best_f1_model} ({best_f1_val:.4f})</div>', unsafe_allow_html=True)
        with b2:
            st.markdown(f'<div class="best-badge">🏆 Best ROC AUC: {best_auc_model} ({best_auc_val:.4f})</div>', unsafe_allow_html=True)

        st.markdown("")

        # ── Comparison bar chart ──
        st.markdown('<div class="section-title">📊 Performance Comparison</div>', unsafe_allow_html=True)
        melted = summary_df.melt(id_vars='Model', var_name='Metric', value_name='Score')
        fig = px.bar(melted, x='Metric', y='Score', color='Model', barmode='group',
                     color_discrete_sequence=[CYAN, PURPLE, MAGENTA],
                     title="Model Metrics Comparison")
        fig.update_yaxes(range=[0, 1])
        fig.update_traces(texttemplate='%{y:.3f}', textposition='outside',
                          textfont=dict(size=9, color='#94a3b8'))
        st.plotly_chart(dark_layout(fig, 400), use_container_width=True, key="eval_compare")

        # ── Per-model cards ──
        for name in models.keys():
            row = summary_df[summary_df['Model'] == name].iloc[0]
            is_best = name == best_f1_model
            badge = ' 🏆' if is_best else ''
            st.markdown(f"""
            <div class="model-card">
                <h4>🔹 {name}{badge}</h4>
                <div class="metric-grid">
                    <div class="metric-item"><div class="val">{row['Accuracy']:.3f}</div><div class="lbl">Accuracy</div></div>
                    <div class="metric-item"><div class="val">{row['Precision']:.3f}</div><div class="lbl">Precision</div></div>
                    <div class="metric-item"><div class="val">{row['Recall']:.3f}</div><div class="lbl">Recall</div></div>
                    <div class="metric-item"><div class="val">{row['F1-Score']:.3f}</div><div class="lbl">F1-Score</div></div>
                    <div class="metric-item"><div class="val">{row['ROC AUC']:.3f}</div><div class="lbl">ROC AUC</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        # ── ROC Curves — All models overlaid ──
        st.markdown('<div class="section-title">📈 ROC Curves</div>', unsafe_allow_html=True)
        roc1, roc2 = st.columns([1.5, 1])
        with roc1:
            fig = go.Figure()
            roc_colors = [CYAN, PURPLE, MAGENTA]
            for i, (name, model) in enumerate(models.items()):
                fpr, tpr, _ = roc_curve(y_test, probas_dict[name])
                auc_val = roc_auc_score(y_test, probas_dict[name])
                fig.add_trace(go.Scatter(
                    x=fpr, y=tpr, mode='lines',
                    name=f'{name} (AUC={auc_val:.3f})',
                    line=dict(color=roc_colors[i], width=2.5)
                ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode='lines',
                name='Random', line=dict(dash='dash', color='rgba(255,255,255,0.15)', width=1)
            ))
            fig.update_layout(title="ROC Curve — All Models",
                              xaxis_title="False Positive Rate",
                              yaxis_title="True Positive Rate")
            st.plotly_chart(dark_layout(fig, 400), use_container_width=True, key="eval_roc_all")

        # ── Confusion Matrices ──
        st.markdown('<div class="section-title">🔢 Confusion Matrices</div>', unsafe_allow_html=True)
        cm_cols = st.columns(3)
        for i, (name, model) in enumerate(models.items()):
            with cm_cols[i]:
                cm = confusion_matrix(y_test, preds_dict[name])
                fig = px.imshow(cm, text_auto=True,
                                labels=dict(x="Predicted", y="Actual"),
                                x=['No Churn', 'Churn'], y=['No Churn', 'Churn'],
                                color_continuous_scale=['#1a1a2e', '#0f3460', '#00d4ff', '#7c3aed'],
                                title=name)
                fig.update_layout(coloraxis_showscale=False)
                st.plotly_chart(dark_layout(fig, 340), use_container_width=True, key=f"eval_cm_{i}")

        # ── Feature Importance (from top_features.csv) ──
        st.markdown('<div class="section-title">⚡ Top Features by Selection Method</div>', unsafe_allow_html=True)
        top_feats_df = load_top_features(ds_key)
        if top_feats_df is not None:
            fi_cols = st.columns(3)
            methods_list = [
                ('LogReg_Top', 'Logistic Regression', '|Coefficient|', CYAN),
                ('RF_Top', 'Random Forest', 'Gini Importance', PURPLE),
                ('XGB_Top', 'XGBoost', 'Gain Importance', MAGENTA)
            ]
            for fi_col, (col_name, method_name, method_type, color) in zip(fi_cols, methods_list):
                with fi_col:
                    if col_name in top_feats_df.columns:
                        feats = top_feats_df[col_name].dropna().tolist()
                    else:
                        feats = []
                    rows_html = ""
                    for rank, feat_name in enumerate(feats, 1):
                        rows_html += f'<tr><td><span class="feat-rank">{rank}</span></td><td>{feat_name}</td></tr>'
                    st.markdown(f"""
                    <div class="glass-card">
                        <h3>{method_name}</h3>
                        <p style="font-size:0.75rem; color:#64748b; margin-bottom:12px;">{method_type}</p>
                        <table class="feat-table">
                            <thead><tr><th>#</th><th>Feature</th></tr></thead>
                            <tbody>{rows_html}</tbody>
                        </table>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.info("ℹ️ Run `feature_selection.py` to generate top features data.")

    except Exception as e:
        st.error(f"Error loading model data: {e}")
        st.info("Make sure `preprocess.py` and `train_model.py` have been run for the selected dataset.")
