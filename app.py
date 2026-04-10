import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Toyota · Buffer Prediction System",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    .status-ok    { color: #1a7a4a; background: #e6f4ed; border-radius: 6px; padding: 3px 10px; font-size: 13px; font-weight: 600; }
    .status-warn  { color: #7a5c00; background: #fff8e1; border-radius: 6px; padding: 3px 10px; font-size: 13px; font-weight: 600; }
    .status-alert { color: #a01c1c; background: #fde8e8; border-radius: 6px; padding: 3px 10px; font-size: 13px; font-weight: 600; }
    .insight-box  { border-left: 3px solid #d9534f; background: #fff5f5; padding: 0.75rem 1rem; border-radius: 0 8px 8px 0; font-size: 13px; color: #5a1010; margin-bottom: 0.5rem; }
    .insight-warn { border-left: 3px solid #f0a500 !important; background: #fffbf0 !important; color: #5a3e00 !important; }
    .insight-ok   { border-left: 3px solid #1a7a4a !important; background: #e6f4ed !important; color: #1a7a4a !important; }
    .kpi-label    { font-size: 11px; font-weight: 600; color: #888; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 2px; }
    .section-title { font-size: 15px; font-weight: 600; color: #212529; margin-bottom: 0.75rem; margin-top: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# ── CONSTANTES REALES ─────────────────────────────────────────────────────────
TAKT_SEG         = 89
VEH_POR_TURNO    = 286
STD_PAINT        = 331
CRITICO_PAINT    = 270
STD_ASSY         = 162
CRITICO_ASSY     = 120
STD_AXLE_STORE   = 75

PAINT_CYCLE_NORMAL_H = 9.7    # mediana ciclo sin reparacion
PAINT_CYCLE_REPAIR_H = 49.0   # mediana ciclo con reparacion
REPAIR_RATE          = 0.118  # 11.8% real de marzo

SHIFT_TIMES = {
    "Mañana": (6, 14),
    "Tarde":  (14, 22),
    "Noche":  (22, 6),
}

# ── CARGA DE DATOS ────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df_p = pd.read_csv("Paint_in_Marzo.csv", low_memory=False)
    df_a = pd.read_csv("RR_Axle_In_Marzo.csv", low_memory=False)
    df_e = pd.read_csv("Assy_in_Marzo.csv", low_memory=False)

    for df in [df_p, df_a, df_e]:
        for tp in ['TrackPoint1','TrackPoint2','TrackPoint2A','TrackPoint2B','TrackPoint3']:
            if tp in df.columns:
                df[tp] = pd.to_datetime(df[tp], errors='coerce')

    # Buffer Pintura hora a hora
    start = df_p['TrackPoint2A'].min().floor('h')
    end   = df_p['TrackPoint3'].max().ceil('h')
    hours = pd.date_range(start, end, freq='1h')

    buf_records = []
    for h in hours:
        paint_buf = int(((df_p['TrackPoint2A'] <= h) & (df_p['TrackPoint3'] > h)).sum())
        assy_buf  = int(((df_e['TrackPoint2B'] <= h) & (df_e['TrackPoint3'] > h)).sum())
        buf_records.append({'hour': h, 'paint_buf': paint_buf, 'assy_buf': assy_buf})
    df_buf = pd.DataFrame(buf_records)

    # FIFO Pintura
    df_fifo_in  = df_p[['URN','TrackPoint2A','TrackPoint3']].dropna().sort_values('TrackPoint2A').reset_index(drop=True)
    df_fifo_in['rank_in'] = df_fifo_in.index + 1
    df_fifo_out = df_p[['URN','TrackPoint3']].dropna().sort_values('TrackPoint3').reset_index(drop=True)
    df_fifo_out['rank_out'] = df_fifo_out.index + 1
    df_fifo = df_fifo_in.merge(df_fifo_out, on='URN')
    df_fifo['fifo_delta'] = df_fifo['rank_out'] - df_fifo['rank_in']
    df_fifo['cycle_h']    = (df_fifo['TrackPoint3'] - df_fifo['TrackPoint2A']).dt.total_seconds() / 3600
    df_fifo['repair']     = df_fifo['cycle_h'] > (PAINT_CYCLE_NORMAL_H * 2)

    # FIFO RR Axle
    df_axle_prod = df_a[['URN','TrackPoint2B']].dropna().sort_values('TrackPoint2B').reset_index(drop=True)
    df_axle_prod['prod_rank'] = df_axle_prod.index + 1
    df_assy_use  = df_e[['URN','TrackPoint3']].dropna().sort_values('TrackPoint3').reset_index(drop=True)
    df_assy_use['assy_rank'] = df_assy_use.index + 1
    df_axle = df_axle_prod.merge(df_assy_use, on='URN', how='inner')
    df_axle['fifo_delta'] = df_axle['assy_rank'] - df_axle['prod_rank']
    df_axle['wait_h']     = (df_axle['TrackPoint3'] - df_axle['TrackPoint2B']).dt.total_seconds() / 3600

    return df_buf, df_fifo, df_axle, df_p, df_e

df_buf, df_fifo, df_axle, df_p, df_e = load_data()

# ── HELPERS ───────────────────────────────────────────────────────────────────
def get_shift(dt):
    h = dt.hour
    if 6 <= h < 14:  return "Mañana"
    elif 14 <= h < 22: return "Tarde"
    else:             return "Noche"

def status(val, critico, std):
    if val <= critico:   return "CRÍTICO", "alert"
    elif val <= std:     return "BAJO STD", "warn"
    else:                return "OK", "ok"

def predict_next_hours(series, steps=4):
    vals = series.dropna().tail(6).values
    if len(vals) < 2:
        return [int(vals[-1])] * steps
    slope = np.polyfit(range(len(vals)), vals, 1)[0]
    return [max(0, int(round(vals[-1] + slope * (i+1)))) for i in range(steps)]

def hours_to_critical(pred_vals, threshold):
    for i, v in enumerate(pred_vals):
        if v <= threshold:
            return i + 1
    return None

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Configuración")

    all_dates = df_buf['hour'].dt.date.unique()
    selected_date = st.date_input(
        "Fecha a analizar",
        value=pd.Timestamp("2026-03-10").date(),
        min_value=all_dates.min(),
        max_value=all_dates.max()
    )
    selected_shift = st.selectbox("Turno", ["Mañana", "Tarde", "Noche"])

    st.divider()
    st.markdown("**Umbrales (editables)**")
    critico_paint = st.number_input("Pintura — crítico",  value=CRITICO_PAINT, step=5)
    std_paint     = st.number_input("Pintura — std",      value=STD_PAINT,     step=5)
    critico_assy  = st.number_input("Assy — crítico",     value=CRITICO_ASSY,  step=5)
    std_assy      = st.number_input("Assy — std",         value=STD_ASSY,      step=5)

    st.divider()
    st.caption(f"Datos: marzo 2026 · {len(df_p):,} vehículos")
    st.caption(f"Takt: {TAKT_SEG}s · {VEH_POR_TURNO} veh/turno")

# ── FILTRAR VENTANA TEMPORAL ──────────────────────────────────────────────────
shift_h = SHIFT_TIMES[selected_shift]
if shift_h[1] > shift_h[0]:
    h_start = pd.Timestamp(selected_date) + timedelta(hours=shift_h[0])
    h_end   = pd.Timestamp(selected_date) + timedelta(hours=shift_h[1])
else:  # turno noche cruza medianoche
    h_start = pd.Timestamp(selected_date) + timedelta(hours=shift_h[0])
    h_end   = pd.Timestamp(selected_date) + timedelta(days=1, hours=shift_h[1])

df_shift = df_buf[(df_buf['hour'] >= h_start) & (df_buf['hour'] <= h_end)].copy()

# Estado actual = inicio del turno seleccionado
if len(df_shift) == 0:
    st.warning("Sin datos para el turno seleccionado.")
    st.stop()

current = df_shift.iloc[0]
paint_now = int(current['paint_buf'])
assy_now  = int(current['assy_buf'])

paint_pred = predict_next_hours(df_shift['paint_buf'])
assy_pred  = predict_next_hours(df_shift['assy_buf'])

paint_st, paint_cls = status(paint_now, critico_paint, std_paint)
assy_st,  assy_cls  = status(assy_now,  critico_assy,  std_assy)

paint_h_crit = hours_to_critical(paint_pred, critico_paint)
assy_h_crit  = hours_to_critical(assy_pred,  critico_assy)

# ── HEADER ────────────────────────────────────────────────────────────────────
c1, c2 = st.columns([5, 1])
with c1:
    st.markdown("## 🏭 Toyota · Buffer Prediction System")
    st.caption(f"Datos reales · {selected_date.strftime('%d/%m/%Y')} · Turno {selected_shift} · {h_start.strftime('%H:%M')} – {h_end.strftime('%H:%M')}")
with c2:
    st.markdown("<br>", unsafe_allow_html=True)

st.divider()

# ── KPI ESTADO ACTUAL ─────────────────────────────────────────────────────────
st.markdown('<p class="section-title">Estado al inicio del turno</p>', unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)

prev_hour = df_buf[df_buf['hour'] < h_start].tail(1)
paint_prev = int(prev_hour['paint_buf'].values[0]) if len(prev_hour) else paint_now
assy_prev  = int(prev_hour['assy_buf'].values[0])  if len(prev_hour) else assy_now

with k1:
    st.metric("Buffer Pintura", f"{paint_now} veh", f"{paint_now - paint_prev:+d} vs turno ant.")
    st.markdown(f'<span class="status-{paint_cls}">{paint_st}</span>', unsafe_allow_html=True)
with k2:
    st.metric("Buffer Assy", f"{assy_now} veh", f"{assy_now - assy_prev:+d} vs turno ant.")
    st.markdown(f'<span class="status-{assy_cls}">{assy_st}</span>', unsafe_allow_html=True)
with k3:
    st.metric("Std Pintura", f"{std_paint} veh")
    gap = paint_now - critico_paint
    st.caption(f"Margen hasta crítico: {gap} veh")
with k4:
    veh_hasta_critico = max(0, paint_now - critico_paint)
    mins = veh_hasta_critico * TAKT_SEG / 60
    st.metric("Tiempo hasta crítico", f"{int(mins)} min" if paint_now > critico_paint else "⚠ YA CRÍTICO")
    st.caption(f"A takt de {TAKT_SEG}s")

st.markdown("<br>", unsafe_allow_html=True)

# ── ALERTAS ───────────────────────────────────────────────────────────────────
alerts = []
if paint_now <= critico_paint:
    alerts.append(("alert", "CRÍTICO · Pintura", f"Buffer actual {paint_now} veh por debajo del crítico ({critico_paint}). Condición de parada activa."))
elif paint_now <= std_paint:
    alerts.append(("warn", "BAJO STD · Pintura", f"Buffer actual {paint_now} veh por debajo del estándar ({std_paint}). Monitoreo intensivo."))

if paint_h_crit:
    alerts.append(("warn", f"PROYECCIÓN · Pintura", f"Buffer proyectado alcanza nivel crítico en +{paint_h_crit}h. Anticipar acción correctiva."))

if assy_now <= critico_assy:
    alerts.append(("alert", "CRÍTICO · Assy buffer", f"Buffer Assy {assy_now} veh por debajo del crítico ({critico_assy})."))

for cls, title, msg in alerts:
    css = "insight-box" + (" insight-warn" if cls == "warn" else "")
    st.markdown(f'<div class="{css}"><strong>{title}</strong> — {msg}</div>', unsafe_allow_html=True)

if not alerts:
    st.markdown('<div class="insight-box insight-ok"><strong>OK</strong> — Todos los buffers dentro de rangos normales al inicio del turno.</div>', unsafe_allow_html=True)

st.divider()

# ── EVOLUCIÓN DEL TURNO + PREDICCIÓN ─────────────────────────────────────────
st.markdown('<p class="section-title">Evolución del turno y proyección +4h</p>', unsafe_allow_html=True)

# Datos históricos del turno
hist_hours  = list(df_shift['hour'])
hist_paint  = list(df_shift['paint_buf'])
hist_assy   = list(df_shift['assy_buf'])

# Extensión para predicción
last_hour   = hist_hours[-1]
pred_hours  = [last_hour + timedelta(hours=i+1) for i in range(4)]
pred_labels = [h.strftime("%H:%M") for h in pred_hours]

fig = go.Figure()

# Histórico
fig.add_trace(go.Scatter(
    x=[h.strftime("%H:%M") for h in hist_hours], y=hist_paint,
    name="Pintura (real)", line=dict(color="#2563eb", width=2.5),
    mode="lines+markers", marker=dict(size=5)))

fig.add_trace(go.Scatter(
    x=[h.strftime("%H:%M") for h in hist_hours], y=hist_assy,
    name="Assy buffer (real)", line=dict(color="#16a34a", width=2.5),
    mode="lines+markers", marker=dict(size=5)))

# Predicción — conectar desde último punto real
fig.add_trace(go.Scatter(
    x=[hist_hours[-1].strftime("%H:%M")] + pred_labels,
    y=[hist_paint[-1]] + paint_pred,
    name="Pintura (proyección)", line=dict(color="#2563eb", width=2, dash="dash"),
    mode="lines+markers+text",
    text=[""] + [str(v) for v in paint_pred],
    textposition="top center", textfont=dict(size=11)))

fig.add_trace(go.Scatter(
    x=[hist_hours[-1].strftime("%H:%M")] + pred_labels,
    y=[hist_assy[-1]] + assy_pred,
    name="Assy (proyección)", line=dict(color="#16a34a", width=2, dash="dash"),
    mode="lines+markers+text",
    text=[""] + [str(v) for v in assy_pred],
    textposition="bottom center", textfont=dict(size=11)))

# Líneas de referencia
fig.add_hline(y=std_paint,     line=dict(color="#2563eb", dash="dot", width=1),
              annotation_text=f"Std Pintura ({std_paint})", annotation_position="right")
fig.add_hline(y=critico_paint, line=dict(color="#dc2626", dash="dot", width=1.5),
              annotation_text=f"Crítico Pintura ({critico_paint})", annotation_position="right")
fig.add_hline(y=std_assy,      line=dict(color="#16a34a", dash="dot", width=1),
              annotation_text=f"Std Assy ({std_assy})", annotation_position="right")

# Zona crítica
fig.add_hrect(y0=0, y1=critico_paint, fillcolor="rgba(220,53,69,0.05)", line_width=0)

fig.update_layout(
    height=360, margin=dict(l=20, r=120, t=20, b=20),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    plot_bgcolor="white", paper_bgcolor="white",
    yaxis=dict(title="Vehículos en buffer", gridcolor="#f0f0f0", range=[0, max(hist_paint + hist_assy + [std_paint]) * 1.15]),
    xaxis=dict(gridcolor="#f0f0f0", title="Hora"),
    font=dict(family="sans-serif", size=12)
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── HISTÓRICO MARZO ───────────────────────────────────────────────────────────
st.markdown('<p class="section-title">Histórico marzo — buffer Pintura hora a hora</p>', unsafe_allow_html=True)

fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(
    x=df_buf['hour'], y=df_buf['paint_buf'],
    name="Pintura", line=dict(color="#2563eb", width=1.5),
    fill='tozeroy', fillcolor='rgba(37,99,235,0.05)'))
fig_hist.add_hline(y=std_paint,     line=dict(color="#2563eb", dash="dot", width=1))
fig_hist.add_hline(y=critico_paint, line=dict(color="#dc2626", dash="dot", width=1.5))
fig_hist.add_hrect(y0=0, y1=critico_paint, fillcolor="rgba(220,53,69,0.07)", line_width=0)

# Marcar días con buffer crítico
criticos = df_buf[df_buf['paint_buf'] <= critico_paint]
if len(criticos):
    fig_hist.add_trace(go.Scatter(
        x=criticos['hour'], y=criticos['paint_buf'],
        mode='markers', name='Horas críticas',
        marker=dict(color='#dc2626', size=8, symbol='x')))

fig_hist.update_layout(
    height=280, margin=dict(l=20, r=20, t=10, b=20),
    plot_bgcolor="white", paper_bgcolor="white",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    yaxis=dict(title="Vehículos", gridcolor="#f0f0f0"),
    xaxis=dict(gridcolor="#f0f0f0"),
    font=dict(family="sans-serif", size=12)
)
st.plotly_chart(fig_hist, use_container_width=True)

col_s1, col_s2, col_s3 = st.columns(3)
with col_s1:
    st.metric("Buffer promedio Pintura (marzo)", f"{int(df_buf['paint_buf'].mean())} veh")
with col_s2:
    st.metric("Horas bajo std", f"{(df_buf['paint_buf'] < std_paint).sum()} hs")
with col_s3:
    st.metric("Horas críticas (<270)", f"{(df_buf['paint_buf'] < critico_paint).sum()} hs")

st.divider()

# ── ANÁLISIS FIFO PINTURA ─────────────────────────────────────────────────────
st.markdown('<p class="section-title">Análisis FIFO Pintura → Ensamble</p>', unsafe_allow_html=True)

col_f1, col_f2 = st.columns(2)

with col_f1:
    df_fifo['delta_bin'] = pd.cut(
        df_fifo['fifo_delta'].abs(),
        bins=[-1, 0, 5, 15, 30, 9999],
        labels=["Exacto (0)", "±1–5", "±6–15", "±16–30", ">30"])
    dist = df_fifo['delta_bin'].value_counts().sort_index().reset_index()
    dist.columns = ['Desplazamiento', 'Vehículos']
    fig_fifo = px.bar(dist, x='Desplazamiento', y='Vehículos',
        color='Desplazamiento',
        color_discrete_map={"Exacto (0)":"#16a34a","±1–5":"#86efac",
                            "±6–15":"#fbbf24","±16–30":"#f97316",">30":"#dc2626"},
        title="Desplazamiento de secuencia en Pintura")
    fig_fifo.update_layout(height=280, showlegend=False,
        margin=dict(l=10,r=10,t=40,b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="sans-serif", size=12))
    st.plotly_chart(fig_fifo, use_container_width=True)

with col_f2:
    repair_pct = df_fifo['repair'].mean() * 100
    fifo_ok    = (df_fifo['fifo_delta'].abs() <= 5).mean() * 100
    delta_p50  = df_fifo['fifo_delta'].abs().median()
    delta_p90  = df_fifo['fifo_delta'].abs().quantile(0.9)
    cycle_norm = df_fifo[~df_fifo['repair']]['cycle_h'].median()
    cycle_rep  = df_fifo[df_fifo['repair']]['cycle_h'].median()

    st.markdown("**Resumen FIFO Pintura**")
    st.metric("Vehículos en reparación", f"{repair_pct:.1f}%",
              help="Ciclo > 2x mediana normal (~20h)")
    st.metric("Mantienen secuencia (±5 pos)", f"{fifo_ok:.1f}%")
    st.metric("Desplazamiento mediano", f"{delta_p50:.0f} posiciones")
    st.metric("Desplazamiento p90", f"{delta_p90:.0f} posiciones")
    st.caption(f"Ciclo normal: {cycle_norm:.1f}h · Con reparación: {cycle_rep:.0f}h")

st.divider()

# ── ANÁLISIS FIFO RR AXLE ─────────────────────────────────────────────────────
st.markdown('<p class="section-title">Análisis FIFO RR Axle — producción vs uso en Ensamble</p>', unsafe_allow_html=True)

col_a1, col_a2 = st.columns(2)

with col_a1:
    # Distribución del tiempo de espera real (producción → uso)
    wait = df_axle['wait_h'].dropna()
    wait = wait[(wait > 0) & (wait < 100)]
    fig_wait = px.histogram(wait, nbins=40,
        title="Tiempo entre producción RR Axle y uso en Assy (horas)",
        color_discrete_sequence=["#9333ea"])
    fig_wait.add_vline(x=STD_AXLE_STORE * TAKT_SEG / 3600,
                       line=dict(color="#dc2626", dash="dot"),
                       annotation_text="Store std (75 uds)")
    fig_wait.update_layout(height=280, showlegend=False,
        margin=dict(l=10,r=10,t=40,b=10),
        plot_bgcolor="white", paper_bgcolor="white",
        xaxis_title="Horas de espera", yaxis_title="Vehículos",
        font=dict(family="sans-serif", size=12))
    st.plotly_chart(fig_wait, use_container_width=True)

with col_a2:
    wait_p50 = wait.median()
    wait_p90 = wait.quantile(0.9)
    fuera_store = (df_axle['fifo_delta'].abs() > STD_AXLE_STORE).mean() * 100

    st.markdown("**Resumen RR Axle**")
    st.metric("Store std", f"{STD_AXLE_STORE} unidades")
    st.metric("Tiempo mediano en store", f"{wait_p50:.1f}h")
    st.metric("Tiempo p90 en store", f"{wait_p90:.1f}h")
    st.metric("Consumos fuera de store std", f"{fuera_store:.1f}%",
              help="Vehículos usados con desplazamiento > 75 posiciones respecto al orden de producción")
    st.caption("Un delta mayor al store std implica que el eje fue producido mucho antes o después de cuando se necesitó.")

st.divider()
st.caption("Toyota Argentina · Production Control · Buffer Prediction System v2.0 · Datos reales marzo 2026")
