"""
Interfaz interactiva de Mantenimiento Predictivo Industrial.
Ejecutar con: python -m streamlit run app.py
"""

import math
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split

from src.generate_sensor_data import generate_sensor_dataset
from src.train_model import DATA_PATH, engineer_features

st.set_page_config(
    page_title="Predictive Maintenance Monitor",
    layout="wide",
    initial_sidebar_state="expanded",
)


def apply_theme(dark_mode: bool) -> dict:
    if dark_mode:
        bg = "#0B0F14"
        surface = "#121820"
        border = "#1F2937"
        text = "#E5E7EB"
        muted = "#9CA3AF"
        template = "plotly_dark"
    else:
        bg = "#F4F6F8"
        surface = "#FFFFFF"
        border = "#E5E7EB"
        text = "#111827"
        muted = "#6B7280"
        template = "plotly_white"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

        #MainMenu, footer {{visibility: hidden;}}
        header {{background: transparent !important;}}

        .stApp {{
            background-color: {bg};
            color: {text};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        .kpi-card {{
            background-color: {surface};
            border: 1px solid {border};
            border-top: 3px solid #007BC0;
            border-radius: 8px;
            padding: 16px 18px;
        }}
        .kpi-card.alert {{
            border-top-color: #E20015;
        }}
        .kpi-label {{
            color: {muted};
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 6px;
        }}
        .kpi-value {{
            color: {text};
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.85rem;
            font-weight: 700;
            line-height: 1.1;
        }}
        .status-bar {{
            background-color: {surface};
            border: 1px solid {border};
            border-left: 4px solid #007BC0;
            border-radius: 6px;
            padding: 12px 16px;
            font-size: 0.9rem;
            margin: 14px 0 20px 0;
        }}
        .status-bar.warn {{ border-left-color: #D97706; }}
        .status-bar.crit {{ border-left-color: #E20015; }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return {"template": template, "surface": surface, "border": border, "text": text, "muted": muted}


def render_kpi(label: str, value: str, alert: bool = False) -> None:
    cls = "kpi-card alert" if alert else "kpi-card"
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_and_train():
    if not DATA_PATH.exists():
        generate_sensor_dataset(n_samples=10000, output_path=DATA_PATH)

    df_raw = pd.read_csv(DATA_PATH)
    df = engineer_features(df_raw)

    drop_cols = ["udi", "machine_failure", "twf", "hdf", "pwf", "osf"]
    X = df.drop(columns=drop_cols)
    y = df["machine_failure"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    cm = confusion_matrix(y_test, y_pred)

    return model, list(X.columns), df_raw, roc_auc, cm


model, feature_cols, df_raw, roc_auc, cm = load_and_train()

# --- Sidebar ---
st.sidebar.markdown("**APARIENCIA**")
dark_mode = st.sidebar.toggle("Modo Oscuro", value=True)
theme = apply_theme(dark_mode)

st.sidebar.divider()
st.sidebar.markdown("**TELEMETRÍA DE SENSORES**")

m_type = st.sidebar.selectbox("Tipo de Máquina", ["L", "M", "H"], index=0)
air_temp = st.sidebar.slider("Temperatura del Aire (K)", 294.0, 306.0, 300.0, 0.1)
process_temp = st.sidebar.slider("Temperatura de Proceso (K)", 304.0, 316.0, 310.0, 0.1)
rpm = st.sidebar.slider("Velocidad Rotacional (RPM)", 1100.0, 2200.0, 1500.0, 10.0)
torque = st.sidebar.slider("Torque (Nm)", 5.0, 80.0, 40.0, 0.5)
tool_wear = st.sidebar.slider("Desgaste de Herramienta (min)", 0.0, 250.0, 120.0, 1.0)

temp_diff = process_temp - air_temp
power_w = torque * (rpm * 2 * math.pi / 60.0)
wear_torque = tool_wear * torque

input_data = {
    "air_temp_k": air_temp,
    "process_temp_k": process_temp,
    "rotational_speed_rpm": rpm,
    "torque_nm": torque,
    "tool_wear_min": tool_wear,
    "temp_diff_k": temp_diff,
    "power_w": power_w,
    "wear_torque_product": wear_torque,
    "machine_type_L": 1 if m_type == "L" else 0,
    "machine_type_M": 1 if m_type == "M" else 0,
}
input_df = pd.DataFrame([[input_data.get(col, 0) for col in feature_cols]], columns=feature_cols)
fail_prob = model.predict_proba(input_df)[0][1] * 100

# --- Header ---
st.markdown("## PREDICTIVE MAINTENANCE MONITOR")
st.caption("Evaluación de riesgo de falla en tiempo real · Random Forest Classifier")

# --- KPIs ---
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_kpi("Probabilidad de Falla", f"{fail_prob:.1f}%", alert=(fail_prob >= 35))
with c2:
    render_kpi("Diferencial Térmico (ΔT)", f"{temp_diff:.1f} K")
with c3:
    render_kpi("Potencia Mecánica", f"{power_w:,.0f} W")
with c4:
    render_kpi("ROC-AUC del Modelo", f"{roc_auc:.4f}")

if fail_prob >= 70:
    st.markdown(
        f'<div class="status-bar crit"><strong>ESTADO CRÍTICO ({fail_prob:.1f}%)</strong> — Se recomienda paro programado e inspección inmediata de la unidad.</div>',
        unsafe_allow_html=True,
    )
elif fail_prob >= 35:
    st.markdown(
        f'<div class="status-bar warn"><strong>PRECAUCIÓN ({fail_prob:.1f}%)</strong> — Monitorear desgaste de herramienta y carga térmica.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="status-bar"><strong>OPERACIÓN NORMAL ({fail_prob:.1f}%)</strong> — Parámetros de telemetría dentro de rango nominal.</div>',
        unsafe_allow_html=True,
    )

snapshot_df = input_df.copy()
snapshot_df["failure_probability_pct"] = round(fail_prob, 2)
st.sidebar.download_button(
    "Exportar simulación (CSV)",
    data=snapshot_df.to_csv(index=False).encode("utf-8"),
    file_name="predictive_snapshot.csv",
    mime="text/csv",
)

# --- Gráficas ---
g1, g2 = st.columns(2)

with g1:
    imp_df = pd.DataFrame(
        {"Variable": feature_cols, "Importancia": model.feature_importances_}
    ).sort_values("Importancia", ascending=True)
    fig_imp = px.bar(
        imp_df,
        x="Importancia",
        y="Variable",
        orientation="h",
        template=theme["template"],
        title="Importancia de Variables",
        color_discrete_sequence=["#007BC0"],
    )
    fig_imp.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_imp, use_container_width=True)

with g2:
    failure_counts = df_raw[["twf", "hdf", "pwf", "osf"]].sum().reset_index()
    failure_counts.columns = ["Modo de Falla", "Eventos"]
    failure_counts["Modo de Falla"] = failure_counts["Modo de Falla"].str.upper()
    fig_modes = px.bar(
        failure_counts.sort_values("Eventos", ascending=False),
        x="Modo de Falla",
        y="Eventos",
        template=theme["template"],
        title="Distribución de Modos de Falla",
        color_discrete_sequence=["#64748B"],
    )
    fig_modes.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_modes, use_container_width=True)

fig_cm = go.Figure(
    data=go.Heatmap(
        z=cm,
        x=["Pred: Normal", "Pred: Falla"],
        y=["Real: Normal", "Real: Falla"],
        text=cm,
        texttemplate="%{text}",
        colorscale=[[0, "#1E293B" if dark_mode else "#F1F5F9"], [1, "#007BC0"]],
        showscale=False,
    )
)
fig_cm.update_layout(
    template=theme["template"],
    title="Matriz de Confusión (Test Set)",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    height=300,
    margin=dict(l=10, r=10, t=40, b=10),
)
st.plotly_chart(fig_cm, use_container_width=True)
