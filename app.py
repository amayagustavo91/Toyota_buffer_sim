import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import random

st.set_page_config(
    page_title="Toyota · Buffer Prediction System",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    .metric-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        border: 1px solid #e9ecef;
    }
    .status-ok    { color: #1a7a4a; background: #e6f4ed; border-radius: 6px; padding: 3px 10px; font-size: 13px; font-weight: 500; }
    .status-warn  { color: #7a5c00; background: #fff8e1; border-radius: 6px; padding: 3px 10px; font-size: 13px; font-weight: 500; }
    .status-alert { color: #a01c1c; background: #fde8e8; border-radius: 6px; padding: 3px 10px; font-size: 13px; font-weight: 500; }
    .section-title { font-size: 15px; font-weight: 600; color: #212529; margin-bottom: 0.75rem; }
    .insight-box {
        border-left: 3px solid #d9534f;
        background: #fff5f5;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        font-size: 13px;
        color: #5a1010;
        margin-bottom: 0.5rem;
    }
    .insight-warn {
        border-left: 3px solid #f0a500;
        background: #fffbf0;
        color: #5a3e00;
    }
</style>
""", unsafe_allow_html=True)

# ─── MODELOS ──────────────────────────────────────────────────────────────────
MODELS = {
    "Hilux DC 4x4": 0.28,
    "Hilux DC 4x2": 0.22,
    "Hilux SC 4x4": 0.15,
    "Hilux SC 4x2": 0.13,
    "SW4 7A":       0.12,
    "SW4 5A":       0.10,
}
MODEL_NAMES = list(MODELS.keys())
MODEL_WEIGHTS = list(MODELS.values())

VEHICLES_PER_SHIFT = 286
SHIFTS_PER_DAY     = 3
TAKT_SECONDS       = (8 * 3600) / VEHICLES_PER_SHIFT  # ~100 seg/vehículo

# ─── GENERADOR DE DATOS ───────────────────────────────────────────────────────
@st.cache_data
def generate_simulation(seed: int, repair_rate: float, chassis_delay_sigma: int,
                         paint_eff: float, frame_eff: float, axle_eff: float,
                         n_shifts: int):
    rng = random.Random(seed)
    np.random.seed(seed)

    total_vehicles = VEHICLES_PER_SHIFT * n_shifts
    sim_start = datetime(2024, 6, 3, 6, 0, 0)

    # ── 1. Welding: produce en FIFO ──────────────────────────────────────────
    welding_out = []
    t = sim_start
    for i in range(total_vehicles):
        model = rng.choices(MODEL_NAMES, weights=MODEL_WEIGHTS)[0]
        welding_out.append({"vehicle_id": f"V{i+1:04d}", "model": model,
                             "welding_exit": t, "sequence": i + 1})
        t += timedelta(seconds=TAKT_SECONDS)

    df_weld = pd.DataFrame(welding_out)

    # ── 2. Pintura: entra en orden de Welding, sale desordenada ──────────────
    paint_records = []
    for _, row in df_weld.iterrows():
        # Tiempo de proceso pintura: entre 3 y 5 horas
        base_paint = timedelta(hours=rng.uniform(3.0, 5.0))
        in_repair = rng.random() < repair_rate
        repair_extra = timedelta(hours=rng.uniform(2.0, 8.0)) if in_repair else timedelta(0)
        # Paradas de pintura según eficiencia
        stoppage = timedelta(minutes=rng.expovariate(1 / (60 * (1 - paint_eff) + 0.001))) \
                   if rng.random() > paint_eff else timedelta(0)
        paint_entry = row["welding_exit"] + timedelta(minutes=rng.uniform(10, 40))
        paint_exit  = paint_entry + base_paint + repair_extra + stoppage
        paint_records.append({
            "vehicle_id":  row["vehicle_id"],
            "model":       row["model"],
            "sequence":    row["sequence"],
            "paint_entry": paint_entry,
            "paint_exit":  paint_exit,
            "in_repair":   in_repair,
        })

    df_paint = pd.DataFrame(paint_records).sort_values("paint_exit").reset_index(drop=True)
    df_paint["paint_exit_rank"] = df_paint.index + 1   # orden real de salida a ensamble

    # ── 3. Frame (Chasis): fabrica en FIFO = orden Welding ───────────────────
    frame_records = []
    for _, row in df_weld.iterrows():
        build_time  = timedelta(hours=rng.uniform(1.5, 3.0))
        stoppage    = timedelta(minutes=rng.expovariate(1 / (60 * (1 - frame_eff) + 0.001))) \
                      if rng.random() > frame_eff else timedelta(0)
        frame_exit  = row["welding_exit"] + build_time + stoppage
        frame_records.append({
            "vehicle_id":  row["vehicle_id"],
            "model":       row["model"],
            "sequence":    row["sequence"],
            "frame_exit":  frame_exit,
        })

    df_frame = pd.DataFrame(frame_records)

    # ── 4. Eje Trasero: fabrica en paralelo ───────────────────────────────────
    axle_records = []
    t_axle = sim_start + timedelta(hours=1)
    for _, row in df_weld.iterrows():
        build_time = timedelta(hours=rng.uniform(0.5, 1.5))
        stoppage   = timedelta(minutes=rng.expovariate(1 / (60 * (1 - axle_eff) + 0.001))) \
                     if rng.random() > axle_eff else timedelta(0)
        axle_exit  = t_axle + build_time + stoppage
        axle_records.append({
            "vehicle_id": row["vehicle_id"],
            "model":      row["model"],
            "sequence":   row["sequence"],
            "axle_exit":  axle_exit,
        })
        t_axle += timedelta(seconds=TAKT_SECONDS)

    df_axle = pd.DataFrame(axle_records)

    # ── 5. Cálculo de buffers por hora ────────────────────────────────────────
    hours = pd.date_range(sim_start, sim_start + timedelta(hours=n_shifts * 8), freq="1h")
    buffer_records = []
    for h in hours:
        # Buffer Pintura = entraron pero no salieron aún
        paint_buf = ((df_paint["paint_entry"] <= h) & (df_paint["paint_exit"] > h)).sum()

        # Buffer Frame = construidos pero cabina correspondiente no salió de pintura aún
        # (chasis espera a que llegue la cabina del mismo modelo en el orden que pide pintura)
        cabinas_en_ensamble = df_paint[df_paint["paint_exit"] <= h].shape[0]
        chasis_listos       = df_frame[df_frame["frame_exit"] <= h].shape[0]
        frame_buf           = max(0, chasis_listos - cabinas_en_ensamble)

        # Buffer Eje
        ejes_listos  = df_axle[df_axle["axle_exit"] <= h].shape[0]
        axle_buf     = max(0, ejes_listos - cabinas_en_ensamble)

        buffer_records.append({
            "hour":       h,
            "paint_buf":  int(paint_buf),
            "frame_buf":  int(frame_buf),
            "axle_buf":   int(axle_buf),
            "demand_rate": cabinas_en_ensamble,
        })

    df_buf = pd.DataFrame(buffer_records)
    return df_paint, df_frame, df_axle, df_buf, df_weld


def status_label(val, low_thresh, high_thresh):
    if val <= low_thresh:
        return "RIESGO CORTE", "alert"
    elif val >= high_thresh:
        return "RIESGO FULL", "warn"
    else:
        return "OK", "ok"


def predict_buffer(series: pd.Series, steps=4):
    """Proyección simple: tendencia lineal de las últimas 3 horas."""
    if len(series) < 2:
        return [series.iloc[-1]] * steps
    recent = series.tail(3).values
    slope  = np.polyfit(range(len(recent)), recent, 1)[0]
    last   = recent[-1]
    return [max(0, round(last + slope * (i + 1))) for i in range(steps)]


# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Parámetros de simulación")
    st.caption("Ajustá los sliders para simular distintos escenarios de planta.")

    repair_rate   = st.slider("Tasa de reparación Pintura (%)", 10, 60, 30) / 100
    paint_eff     = st.slider("Eficiencia Pintura (%)", 60, 99, 85) / 100
    frame_eff     = st.slider("Eficiencia Frame (%)",  60, 99, 90) / 100
    axle_eff      = st.slider("Eficiencia Eje Trasero (%)", 60, 99, 92) / 100
    n_shifts      = st.slider("Turnos a simular", 1, 9, 3)
    seed          = st.number_input("Semilla (reproducibilidad)", 0, 9999, 42)

    st.divider()
    st.markdown("**Umbrales de alerta**")
    paint_low  = st.number_input("Pintura — buffer mínimo",  0, 100, 15)
    paint_high = st.number_input("Pintura — buffer máximo",  50, 300, 120)
    frame_low  = st.number_input("Frame — buffer mínimo",    0, 50,  10)
    frame_high = st.number_input("Frame — buffer máximo",    20, 200, 80)
    axle_low   = st.number_input("Eje — buffer mínimo",      0, 50,  8)
    axle_high  = st.number_input("Eje — buffer máximo",      20, 200, 60)

    chassis_delay_sigma = 15  # interno

# ─── DATOS ────────────────────────────────────────────────────────────────────
df_paint, df_frame, df_axle, df_buf, df_weld = generate_simulation(
    seed=int(seed),
    repair_rate=repair_rate,
    chassis_delay_sigma=chassis_delay_sigma,
    paint_eff=paint_eff,
    frame_eff=frame_eff,
    axle_eff=axle_eff,
    n_shifts=n_shifts,
)

# Estado actual = última hora
last = df_buf.iloc[-1]
prev = df_buf.iloc[-2] if len(df_buf) > 1 else last

paint_now = int(last["paint_buf"])
frame_now = int(last["frame_buf"])
axle_now  = int(last["axle_buf"])

paint_pred = predict_buffer(df_buf["paint_buf"])
frame_pred = predict_buffer(df_buf["frame_buf"])
axle_pred  = predict_buffer(df_buf["axle_buf"])

paint_status, paint_cls = status_label(paint_now, paint_low, paint_high)
frame_status, frame_cls = status_label(frame_now, frame_low, frame_high)
axle_status,  axle_cls  = status_label(axle_now,  axle_low,  axle_high)

# ─── HEADER ───────────────────────────────────────────────────────────────────
col_t, col_refresh = st.columns([5, 1])
with col_t:
    st.markdown("## 🏭 Toyota · Buffer Prediction System")
    st.caption(f"Simulación · {n_shifts} turno(s) · {VEHICLES_PER_SHIFT} veh/turno · "
               f"Reparación Pintura: {repair_rate*100:.0f}%")
with col_refresh:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("↺ Nuevo escenario"):
        st.cache_data.clear()
        st.rerun()

st.divider()

# ─── KPI CARDS ────────────────────────────────────────────────────────────────
st.markdown('<p class="section-title">Estado actual de buffers</p>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)

def delta_str(now, prev_val):
    d = now - prev_val
    return f"+{d}" if d >= 0 else str(d)

with c1:
    d = delta_str(paint_now, int(prev["paint_buf"]))
    st.metric("Pintura · Buffer", f"{paint_now} veh", d)
    st.markdown(f'<span class="status-{paint_cls}">{paint_status}</span>', unsafe_allow_html=True)

with c2:
    d = delta_str(frame_now, int(prev["frame_buf"]))
    st.metric("Frame (Chasis) · Buffer", f"{frame_now} veh", d)
    st.markdown(f'<span class="status-{frame_cls}">{frame_status}</span>', unsafe_allow_html=True)

with c3:
    d = delta_str(axle_now, int(prev["axle_buf"]))
    st.metric("Eje Trasero · Buffer", f"{axle_now} veh", d)
    st.markdown(f'<span class="status-{axle_cls}">{axle_status}</span>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─── PREDICCIÓN ───────────────────────────────────────────────────────────────
st.markdown('<p class="section-title">Proyección de buffers — próximas 4 horas</p>', unsafe_allow_html=True)

hours_labels = ["+1h", "+2h", "+3h", "+4h"]

fig_pred = go.Figure()

def add_pred_trace(name, current, predictions, low, high, color):
    y_vals = [current] + predictions
    x_vals = ["Ahora"] + hours_labels
    fig_pred.add_trace(go.Scatter(
        x=x_vals, y=y_vals, mode="lines+markers+text",
        name=name, line=dict(color=color, width=2.5),
        marker=dict(size=8),
        text=[str(v) for v in y_vals],
        textposition="top center",
        textfont=dict(size=11)
    ))
    fig_pred.add_hrect(y0=0, y1=low,   fillcolor="rgba(220,53,69,0.08)",  line_width=0)
    fig_pred.add_hrect(y0=high, y1=high*2, fillcolor="rgba(255,193,7,0.08)", line_width=0)
    fig_pred.add_hline(y=low,  line=dict(color=color, dash="dot", width=1))
    fig_pred.add_hline(y=high, line=dict(color=color, dash="dot", width=1))

add_pred_trace("Pintura",     paint_now, paint_pred, paint_low, paint_high, "#2563eb")
add_pred_trace("Frame",       frame_now, frame_pred, frame_low, frame_high, "#16a34a")
add_pred_trace("Eje Trasero", axle_now,  axle_pred,  axle_low,  axle_high,  "#9333ea")

fig_pred.update_layout(
    height=320, margin=dict(l=20, r=20, t=20, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    plot_bgcolor="white", paper_bgcolor="white",
    yaxis=dict(title="Vehículos en buffer", gridcolor="#f0f0f0"),
    xaxis=dict(gridcolor="#f0f0f0"),
    font=dict(family="sans-serif", size=12)
)
st.plotly_chart(fig_pred, use_container_width=True)

# ─── ALERTAS ──────────────────────────────────────────────────────────────────
alerts = []
for name, pred, low, high, status in [
    ("Pintura",     paint_pred, paint_low, paint_high, paint_cls),
    ("Frame",       frame_pred, frame_low, frame_high, frame_cls),
    ("Eje Trasero", axle_pred,  axle_low,  axle_high,  axle_cls),
]:
    for i, val in enumerate(pred):
        if val <= low:
            alerts.append((f"CORTE · {name}", f"Buffer proyectado en +{i+1}h: {val} veh (mín: {low}). Riesgo de parada en Ensamble.", "alert"))
        elif val >= high:
            alerts.append((f"FULL · {name}", f"Buffer proyectado en +{i+1}h: {val} veh (máx: {high}). Riesgo de saturación.", "warn"))

if alerts:
    st.markdown('<p class="section-title">Alertas activas</p>', unsafe_allow_html=True)
    for title, msg, cls in alerts[:6]:
        css = "insight-box" if cls == "alert" else "insight-box insight-warn"
        st.markdown(f'<div class="{css}"><strong>{title}</strong> — {msg}</div>', unsafe_allow_html=True)
else:
    st.success("Sin alertas activas. Todos los buffers dentro de rangos normales.")

st.divider()

# ─── HISTÓRICO ────────────────────────────────────────────────────────────────
st.markdown('<p class="section-title">Evolución histórica de buffers</p>', unsafe_allow_html=True)

fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(x=df_buf["hour"], y=df_buf["paint_buf"],
    name="Pintura", line=dict(color="#2563eb", width=2)))
fig_hist.add_trace(go.Scatter(x=df_buf["hour"], y=df_buf["frame_buf"],
    name="Frame", line=dict(color="#16a34a", width=2)))
fig_hist.add_trace(go.Scatter(x=df_buf["hour"], y=df_buf["axle_buf"],
    name="Eje Trasero", line=dict(color="#9333ea", width=2)))
fig_hist.add_hline(y=paint_low, line=dict(color="#2563eb", dash="dot", width=1))
fig_hist.add_hline(y=frame_low, line=dict(color="#16a34a", dash="dot", width=1))
fig_hist.add_hline(y=axle_low,  line=dict(color="#9333ea", dash="dot", width=1))
fig_hist.update_layout(
    height=300, margin=dict(l=20, r=20, t=10, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    plot_bgcolor="white", paper_bgcolor="white",
    yaxis=dict(title="Vehículos en buffer", gridcolor="#f0f0f0"),
    xaxis=dict(gridcolor="#f0f0f0"),
    font=dict(family="sans-serif", size=12)
)
st.plotly_chart(fig_hist, use_container_width=True)

st.divider()

# ─── ANÁLISIS FIFO ────────────────────────────────────────────────────────────
st.markdown('<p class="section-title">Análisis de ruptura FIFO · Pintura → Ensamble</p>', unsafe_allow_html=True)

df_fifo = df_paint[["vehicle_id", "model", "sequence", "paint_exit_rank", "in_repair"]].copy()
df_fifo["fifo_delta"] = df_fifo["paint_exit_rank"] - df_fifo["sequence"]
df_fifo["fifo_status"] = df_fifo["fifo_delta"].apply(
    lambda x: "OK" if abs(x) <= 5 else ("Adelantado" if x < 0 else "Demorado"))

col_f1, col_f2 = st.columns(2)
with col_f1:
    fifo_counts = df_fifo["fifo_status"].value_counts().reset_index()
    fifo_counts.columns = ["Estado FIFO", "Vehículos"]
    fig_fifo = px.bar(fifo_counts, x="Estado FIFO", y="Vehículos",
        color="Estado FIFO",
        color_discrete_map={"OK": "#16a34a", "Demorado": "#dc2626", "Adelantado": "#f59e0b"},
        title="Distribución de ruptura FIFO")
    fig_fifo.update_layout(height=280, showlegend=False, margin=dict(l=10,r=10,t=40,b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="sans-serif", size=12))
    st.plotly_chart(fig_fifo, use_container_width=True)

with col_f2:
    repair_pct = df_fifo["in_repair"].mean() * 100
    demorados  = (df_fifo["fifo_status"] == "Demorado").sum()
    avg_delta  = df_fifo["fifo_delta"].abs().mean()
    st.markdown("**Resumen FIFO**")
    st.metric("Vehículos en reparación", f"{repair_pct:.1f}%")
    st.metric("Vehículos que pierden FIFO", f"{demorados}")
    st.metric("Desplazamiento promedio en secuencia", f"{avg_delta:.1f} pos")
    st.caption("Un vehículo demorado en Pintura obliga al Chasis a esperar fuera de su secuencia de fabricación, generando micro-desbalanceos en el buffer de Frame.")

st.divider()

# ─── MIX DE MODELOS ───────────────────────────────────────────────────────────
st.markdown('<p class="section-title">Mix de producción simulado</p>', unsafe_allow_html=True)
mix = df_weld["model"].value_counts().reset_index()
mix.columns = ["Modelo", "Unidades"]
fig_mix = px.bar(mix, x="Modelo", y="Unidades", color="Modelo",
    color_discrete_sequence=px.colors.qualitative.Set2)
fig_mix.update_layout(height=260, showlegend=False, margin=dict(l=10,r=10,t=10,b=10),
    plot_bgcolor="white", paper_bgcolor="white",
    font=dict(family="sans-serif", size=12))
st.plotly_chart(fig_mix, use_container_width=True)

st.caption("Prototipo v0.1 · Toyota Argentina Production Control · Simulación con datos sintéticos")
