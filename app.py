import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import timedelta

st.set_page_config(
    page_title="Toyota · Buffer Prediction System",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    .status-ok    { color: #1a7a4a; background: #e6f4ed; border-radius: 6px; padding: 3px 10px; font-size: 12px; font-weight: 600; display:inline-block; }
    .status-warn  { color: #7a5c00; background: #fff8e1; border-radius: 6px; padding: 3px 10px; font-size: 12px; font-weight: 600; display:inline-block; }
    .status-alert { color: #a01c1c; background: #fde8e8; border-radius: 6px; padding: 3px 10px; font-size: 12px; font-weight: 600; display:inline-block; }
    .alert-box  { border-left: 3px solid #d9534f; background: #fff5f5; padding: 0.65rem 1rem; border-radius: 0 8px 8px 0; font-size: 13px; color: #5a1010; margin-bottom: 0.4rem; }
    .warn-box   { border-left: 3px solid #f0a500; background: #fffbf0; padding: 0.65rem 1rem; border-radius: 0 8px 8px 0; font-size: 13px; color: #5a3e00; margin-bottom: 0.4rem; }
    .ok-box     { border-left: 3px solid #1a7a4a; background: #e6f4ed; padding: 0.65rem 1rem; border-radius: 0 8px 8px 0; font-size: 13px; color: #1a7a4a; margin-bottom: 0.4rem; }
    .section-title { font-size: 15px; font-weight: 600; color: #212529; margin: 1rem 0 0.6rem; }
</style>
""", unsafe_allow_html=True)

# ── CONSTANTES ────────────────────────────────────────────────────────────────
TAKT_SEG         = 89
STD_PAINT        = 331
CRITICO_PAINT    = 270
STD_ASSY         = 162
CRITICO_ASSY     = 120
CICLO_PINTURA_H  = 9.7
LEAD_TIME_H      = 3.5   # TP2B → TP3 mediana
FRR              = 0.303  # First Run Ratio inverso = tasa reparación

STOCK_STD_EJE = {10:2,11:4,12:1,14:1,15:21,16:15,18:1,19:5,
                 21:1,22:1,24:1,25:1,26:13,28:1,29:1,36:1,52:0,56:3,76:2}

SHIFT_TIMES = {"Mañana":(6,14), "Tarde":(14,22), "Noche":(22,6)}

# ── CARGA ─────────────────────────────────────────────────────────────────────
@st.cache_data
def load():
    buf   = pd.read_csv("buffer_history.csv", parse_dates=["hour"])
    store = pd.read_csv("store_axle.csv",     parse_dates=["hour"])
    sfx   = pd.read_csv("suffix_eje.csv")
    pveh  = pd.read_csv("paint_vehicles.csv", parse_dates=["TrackPoint2A","TrackPoint2B","TrackPoint3"])
    fifo  = pd.read_csv("fifo_paint.csv",     parse_dates=["TrackPoint2A","TrackPoint2B","TrackPoint3"])
    return buf, store, sfx, pveh, fifo

df_buf, df_store, df_sfx, df_pveh, df_fifo = load()
SFX_EJE = dict(zip(df_sfx['Suffix'], df_sfx['Eje']))
EJE_COLS = [c for c in df_store.columns if c.startswith('eje_')]
EJES     = sorted([int(c.replace('eje_','')) for c in EJE_COLS])
TOP_EJES = [15,16,26,19,11,56,76,10]  # por volumen

# ── HELPERS ───────────────────────────────────────────────────────────────────
def get_shift_window(date, shift):
    s, e = SHIFT_TIMES[shift]
    h_start = pd.Timestamp(date) + timedelta(hours=s)
    h_end   = (pd.Timestamp(date) + timedelta(days=1, hours=e)
               if e < s else pd.Timestamp(date) + timedelta(hours=e))
    return h_start, h_end

def status_paint(v, critico=CRITICO_PAINT, std=STD_PAINT):
    if v <= critico: return "CRÍTICO", "alert"
    if v <= std:     return "BAJO STD", "warn"
    return "OK", "ok"

def predict_linear(series, steps=4):
    vals = series.dropna().values
    if len(vals) < 2: return [int(vals[-1])]*steps
    slope = np.polyfit(range(len(vals)), vals, 1)[0]
    return [max(0, int(round(vals[-1] + slope*(i+1)))) for i in range(steps)]

def mins_to_critical(current, critico):
    gap = current - critico
    if gap <= 0: return 0
    return int(gap * TAKT_SEG / 60)

def store_status(store_val, std):
    if store_val <= 0:        return "FALTANTE", "alert"
    if store_val < std * 0.3: return "CRÍTICO",  "alert"
    if store_val < std * 0.6: return "BAJO",      "warn"
    return "OK", "ok"

def demand_next_hours(hora, pveh, sfx_eje, steps=4):
    """Ejes que van a pedir los vehículos en pintura en las próximas N horas."""
    en_pintura = pveh[(pveh['TrackPoint2A'] <= hora) & (pveh['TrackPoint3'] > hora)].copy()
    en_pintura['tiempo_en_h']  = (hora - en_pintura['TrackPoint2A']).dt.total_seconds()/3600
    en_pintura['restante_h']   = (CICLO_PINTURA_H - en_pintura['tiempo_en_h']).clip(lower=0.5)
    en_pintura['llegada_est']  = hora + pd.to_timedelta(en_pintura['restante_h'] + LEAD_TIME_H, unit='h')
    en_pintura['eje']          = en_pintura['Suffix'].map(sfx_eje)
    result = {}
    for h in range(1, steps+1):
        limite = hora + timedelta(hours=h)
        dem = en_pintura[en_pintura['llegada_est'] <= limite]['eje'].value_counts().to_dict()
        result[f'+{h}h'] = dem
    return result, en_pintura

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Configuración")
    all_dates   = df_buf['hour'].dt.date.unique()
    sel_date    = st.date_input("Fecha", value=pd.Timestamp("2026-03-10").date(),
                                min_value=all_dates.min(), max_value=all_dates.max())
    sel_shift   = st.selectbox("Turno", ["Mañana","Tarde","Noche"])
    h_start, h_end = get_shift_window(sel_date, sel_shift)

    st.divider()
    st.markdown("**Umbrales Pintura**")
    critico_paint = st.number_input("Crítico", value=CRITICO_PAINT, step=5)
    std_paint     = st.number_input("Estándar", value=STD_PAINT, step=5)

    st.divider()
    st.markdown("**Ejes a monitorear**")
    ejes_sel = st.multiselect("Modelos de eje", EJES,
                              default=[e for e in TOP_EJES if e in EJES])

    st.divider()
    st.caption(f"Datos: marzo 2026 · Takt {TAKT_SEG}s")
    st.caption(f"FRR: {(1-FRR)*100:.1f}%  |  Reparación: {FRR*100:.1f}%")

# ── DATOS DEL TURNO ───────────────────────────────────────────────────────────
df_shift  = df_buf[(df_buf['hour'] >= h_start) & (df_buf['hour'] <= h_end)].copy()
df_store_shift = df_store[(df_store['hour'] >= h_start) & (df_store['hour'] <= h_end)].copy()

if df_shift.empty:
    st.warning("Sin datos para el turno seleccionado.")
    st.stop()

current      = df_shift.iloc[0]
paint_now    = int(current['paint_buf'])
assy_now     = int(current['assy_buf'])
prev_row     = df_buf[df_buf['hour'] < h_start].tail(1)
paint_prev   = int(prev_row['paint_buf'].values[0]) if len(prev_row) else paint_now
assy_prev    = int(prev_row['assy_buf'].values[0])  if len(prev_row) else assy_now
paint_pred   = predict_linear(df_shift['paint_buf'])
paint_st, paint_cls = status_paint(paint_now, critico_paint, std_paint)

# Store ejes al inicio del turno
store_now = {}
store_row = df_store[df_store['hour'] <= h_start].tail(1)
if not store_row.empty:
    for eje in EJES:
        col = f'eje_{eje}'
        if col in store_row.columns:
            store_now[eje] = int(store_row[col].values[0])

demand_map, en_pintura = demand_next_hours(h_start, df_pveh, SFX_EJE)

# ── HEADER ────────────────────────────────────────────────────────────────────
st.markdown("## 🏭 Toyota · Buffer Prediction System")
st.caption(f"Datos reales · {sel_date.strftime('%d/%m/%Y')} · Turno {sel_shift} · "
           f"{h_start.strftime('%H:%M')} – {h_end.strftime('%H:%M')}")
st.divider()

# ── ALERTAS CONSOLIDADAS ──────────────────────────────────────────────────────
alerts = []

if paint_now <= critico_paint:
    alerts.append(("alert","Pintura CRÍTICO",
                   f"Buffer {paint_now} veh — por debajo del crítico ({critico_paint}). Condición de parada activa."))
elif paint_now <= std_paint:
    alerts.append(("warn","Pintura BAJO STD",
                   f"Buffer {paint_now} veh — por debajo del estándar ({std_paint})."))

for i, v in enumerate(paint_pred):
    if v <= critico_paint:
        alerts.append(("warn","Pintura — proyección",
                       f"Buffer proyectado alcanza crítico en +{i+1}h ({v} veh). Anticipar acción."))
        break

for eje in ejes_sel:
    sv = store_now.get(eje, 0)
    std = STOCK_STD_EJE.get(eje, 1)
    dem4 = demand_map.get('+4h', {}).get(eje, 0)
    st_label, st_cls = store_status(sv, std)
    if st_cls == "alert":
        alerts.append(("alert", f"RR Axle Eje {eje} — {st_label}",
                       f"Store actual: {sv} uds (std: {std}). Demanda proyectada +4h: {dem4} uds."))
    elif st_cls == "warn" and dem4 > sv:
        alerts.append(("warn", f"RR Axle Eje {eje} — store BAJO",
                       f"Store {sv} uds con demanda +4h de {dem4} uds. Riesgo de faltante."))

if alerts:
    st.markdown('<p class="section-title">⚠ Alertas activas</p>', unsafe_allow_html=True)
    for cls, title, msg in alerts:
        css = "alert-box" if cls == "alert" else "warn-box"
        st.markdown(f'<div class="{css}"><strong>{title}</strong> — {msg}</div>',
                    unsafe_allow_html=True)
else:
    st.markdown('<div class="ok-box"><strong>OK</strong> — Sin alertas activas al inicio del turno.</div>',
                unsafe_allow_html=True)

st.divider()

# ── TAB LAYOUT ────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📦 Buffer Pintura","🔩 RR Axle Store","🔄 FIFO Pintura","📅 Histórico Marzo"])

# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<p class="section-title">Estado al inicio del turno</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Buffer Pintura", f"{paint_now} veh", f"{paint_now-paint_prev:+d} vs turno ant.")
        st.markdown(f'<span class="status-{paint_cls}">{paint_st}</span>', unsafe_allow_html=True)
    with c2:
        st.metric("Margen hasta crítico", f"{paint_now - critico_paint} veh")
        st.caption(f"Crítico = {critico_paint} veh")
    with c3:
        mins = mins_to_critical(paint_now, critico_paint)
        st.metric("Tiempo hasta crítico", f"{mins} min" if paint_now > critico_paint else "⚠ YA CRÍTICO")
        st.caption(f"A takt de {TAKT_SEG}s")
    with c4:
        st.metric("En reparación (est.)", f"{int(len(en_pintura)*FRR)} veh")
        st.caption(f"FRR {(1-FRR)*100:.1f}% · {len(en_pintura)} en proceso")

    st.markdown('<p class="section-title">Evolución del turno y proyección +4h</p>', unsafe_allow_html=True)

    hist_h = [h.strftime("%H:%M") for h in df_shift['hour']]
    hist_v = list(df_shift['paint_buf'])
    last_h = df_shift['hour'].iloc[-1]
    pred_h = [(last_h + timedelta(hours=i+1)).strftime("%H:%M") for i in range(4)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_h, y=hist_v, name="Real",
                             line=dict(color="#2563eb", width=2.5),
                             mode="lines+markers", marker=dict(size=5)))
    fig.add_trace(go.Scatter(
        x=[hist_h[-1]] + pred_h,
        y=[hist_v[-1]] + paint_pred,
        name="Proyección", line=dict(color="#2563eb", width=2, dash="dash"),
        mode="lines+markers+text",
        text=[""] + [str(v) for v in paint_pred],
        textposition="top center", textfont=dict(size=11)))
    fig.add_hline(y=std_paint,     line=dict(color="#94a3b8", dash="dot", width=1),
                  annotation_text=f"Std ({std_paint})", annotation_position="right")
    fig.add_hline(y=critico_paint, line=dict(color="#dc2626", dash="dot", width=1.5),
                  annotation_text=f"Crítico ({critico_paint})", annotation_position="right")
    fig.add_hrect(y0=0, y1=critico_paint, fillcolor="rgba(220,53,69,0.05)", line_width=0)
    fig.update_layout(height=320, margin=dict(l=10,r=120,t=20,b=20),
                      legend=dict(orientation="h", y=1.1, x=0),
                      plot_bgcolor="white", paper_bgcolor="white",
                      yaxis=dict(title="Vehículos", gridcolor="#f0f0f0"),
                      xaxis=dict(gridcolor="#f0f0f0"),
                      font=dict(family="sans-serif", size=12))
    st.plotly_chart(fig, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-title">Store RR Axle por modelo de eje — inicio del turno</p>',
                unsafe_allow_html=True)

    # Tabla de estado + demanda proyectada
    rows = []
    for eje in ejes_sel:
        sv   = store_now.get(eje, 0)
        std  = STOCK_STD_EJE.get(eje, 1)
        d1   = demand_map.get('+1h',{}).get(eje,0)
        d2   = demand_map.get('+2h',{}).get(eje,0)
        d3   = demand_map.get('+3h',{}).get(eje,0)
        d4   = demand_map.get('+4h',{}).get(eje,0)
        st_l, st_c = store_status(sv, std)
        cob  = round(sv / d4, 1) if d4 > 0 else '—'
        rows.append({'Eje': eje, 'Store actual': sv, 'Std': std,
                     'Dem +1h': d1, 'Dem +2h': d2, 'Dem +3h': d3, 'Dem +4h': d4,
                     'Cobertura': cob, 'Estado': st_l, '_cls': st_c})

    df_table = pd.DataFrame(rows)
    df_display = df_table.drop(columns=['_cls']).copy()
    cls_values = df_table['_cls'].tolist()

    def color_row(row):
        cls = cls_values[row.name]
        if cls == 'alert': bg = 'background-color: #fde8e8'
        elif cls == 'warn': bg = 'background-color: #fff8e1'
        else: bg = ''
        return [bg] * len(row)

    st.dataframe(
        df_display.style.apply(color_row, axis=1),
        use_container_width=True, height=300
    )

    # Gráfico evolución store durante el turno para ejes con alerta
    ejes_alerta = [r['Eje'] for r in rows if r['_cls'] in ('alert','warn')]
    if ejes_alerta and not df_store_shift.empty:
        st.markdown('<p class="section-title">Evolución store durante el turno</p>',
                    unsafe_allow_html=True)
        fig_st = go.Figure()
        colors = px.colors.qualitative.Set2
        for i, eje in enumerate(ejes_alerta[:6]):
            col = f'eje_{eje}'
            if col in df_store_shift.columns:
                fig_st.add_trace(go.Scatter(
                    x=[h.strftime("%H:%M") for h in df_store_shift['hour']],
                    y=df_store_shift[col],
                    name=f"Eje {eje}",
                    line=dict(color=colors[i % len(colors)], width=2),
                    mode="lines+markers", marker=dict(size=4)))
                std = STOCK_STD_EJE.get(eje, 1)
                fig_st.add_hline(y=std, line=dict(color=colors[i % len(colors)],
                                 dash="dot", width=1))
        fig_st.add_hline(y=0, line=dict(color="#dc2626", width=1.5))
        fig_st.update_layout(height=300, margin=dict(l=10,r=20,t=20,b=20),
                             legend=dict(orientation="h", y=1.1, x=0),
                             plot_bgcolor="white", paper_bgcolor="white",
                             yaxis=dict(title="Unidades en store", gridcolor="#f0f0f0"),
                             xaxis=dict(gridcolor="#f0f0f0"),
                             font=dict(family="sans-serif", size=12))
        st.plotly_chart(fig_st, use_container_width=True)

    # Vehículos en pintura que van a demandar cada eje
    st.markdown('<p class="section-title">Vehículos en Pintura ahora → demanda proyectada por eje</p>',
                unsafe_allow_html=True)
    if not en_pintura.empty:
        ep = en_pintura.copy()
        ep['Eje'] = ep['Suffix'].map(SFX_EJE)
        ep['Tiempo en proceso'] = ep['tiempo_en_h'].apply(lambda x: f"{x:.1f}h")
        ep['Llegada est. Assy'] = ep['llegada_est'].dt.strftime("%d/%m %H:%M")
        ep_show = ep[['URN','Suffix','Eje','Tiempo en proceso','Llegada est. Assy']].head(50)
        st.dataframe(ep_show, use_container_width=True, height=280)
        st.caption(f"{len(en_pintura)} vehículos en Pintura al inicio del turno")

# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-title">Distribución de desplazamiento FIFO — Pintura (TP2B → TP3)</p>',
                unsafe_allow_html=True)

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        dist = df_fifo['status'].value_counts().reset_index()
        dist.columns = ['Estado','Vehículos']
        total_fifo = dist['Vehículos'].sum()
        dist['%'] = (dist['Vehículos']/total_fifo*100).round(1)
        fig_fifo = px.bar(dist, x='Estado', y='Vehículos',
                          color='Estado', text='%',
                          color_discrete_map={'Normal':'#16a34a',
                                              'Adelantado':'#f59e0b',
                                              'Demorado':'#dc2626'})
        fig_fifo.update_traces(texttemplate='%{text}%', textposition='outside')
        fig_fifo.update_layout(height=300, showlegend=False,
                               margin=dict(l=10,r=10,t=20,b=10),
                               plot_bgcolor="white", paper_bgcolor="white",
                               font=dict(family="sans-serif", size=12))
        st.plotly_chart(fig_fifo, use_container_width=True)

    with col_f2:
        adel = df_fifo[df_fifo['status']=='Adelantado']
        demo = df_fifo[df_fifo['status']=='Demorado']
        st.markdown("**Resumen**")
        c1,c2 = st.columns(2)
        c1.metric("Adelantados", f"{len(adel):,}", f"{len(adel)/len(df_fifo)*100:.1f}%")
        c2.metric("Demorados",   f"{len(demo):,}", f"{len(demo)/len(df_fifo)*100:.1f}%")
        st.metric("Desplazamiento mediano (adelantados)", f"{adel['delta'].median():.0f} pos")
        st.metric("Desplazamiento mediano (demorados)",   f"{demo['delta'].median():.0f} pos")
        st.caption(f"Tolerancia ±5 posiciones = Normal")
        st.caption(f"Demorados incluye reparación ({FRR*100:.1f}%) y bicolores.")
        st.caption(f"Adelantados: sus vecinos se atrasaron → llegan antes que su Frame/Eje.")

    # Scatter delta vs tiempo en segunda mitad
    st.markdown('<p class="section-title">Delta FIFO vs tiempo en segunda mitad de Pintura</p>',
                unsafe_allow_html=True)
    sample = df_fifo.sample(min(2000, len(df_fifo)), random_state=42)
    fig_sc = px.scatter(sample, x='half2_h', y='delta', color='status',
                        color_discrete_map={'Normal':'#16a34a','Adelantado':'#f59e0b','Demorado':'#dc2626'},
                        labels={'half2_h':'Tiempo TP2B→TP3 (horas)','delta':'Delta FIFO'},
                        opacity=0.5)
    fig_sc.update_layout(height=320, margin=dict(l=10,r=10,t=20,b=20),
                         plot_bgcolor="white", paper_bgcolor="white",
                         font=dict(family="sans-serif", size=12))
    st.plotly_chart(fig_sc, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<p class="section-title">Buffer Pintura — marzo 2026</p>', unsafe_allow_html=True)

    fig_h = go.Figure()
    fig_h.add_trace(go.Scatter(x=df_buf['hour'], y=df_buf['paint_buf'],
                               name="Buffer Pintura",
                               line=dict(color="#2563eb", width=1.5),
                               fill='tozeroy', fillcolor='rgba(37,99,235,0.05)'))
    fig_h.add_hline(y=std_paint,     line=dict(color="#94a3b8", dash="dot", width=1))
    fig_h.add_hline(y=critico_paint, line=dict(color="#dc2626", dash="dot", width=1.5))
    fig_h.add_hrect(y0=0, y1=critico_paint, fillcolor="rgba(220,53,69,0.06)", line_width=0)
    criticos_h = df_buf[df_buf['paint_buf'] <= critico_paint]
    if len(criticos_h):
        fig_h.add_trace(go.Scatter(x=criticos_h['hour'], y=criticos_h['paint_buf'],
                                   mode='markers', name='Horas críticas',
                                   marker=dict(color='#dc2626', size=9, symbol='x')))
    fig_h.update_layout(height=300, margin=dict(l=10,r=20,t=10,b=20),
                        plot_bgcolor="white", paper_bgcolor="white",
                        legend=dict(orientation="h", y=1.1, x=0),
                        yaxis=dict(title="Vehículos", gridcolor="#f0f0f0"),
                        xaxis=dict(gridcolor="#f0f0f0"),
                        font=dict(family="sans-serif", size=12))
    st.plotly_chart(fig_h, use_container_width=True)

    ca, cb, cc = st.columns(3)
    ca.metric("Buffer promedio", f"{int(df_buf['paint_buf'].mean())} veh")
    cb.metric("Horas bajo std",  f"{(df_buf['paint_buf'] < std_paint).sum()} hs")
    cc.metric("Horas críticas",  f"{(df_buf['paint_buf'] < critico_paint).sum()} hs")

    st.markdown('<p class="section-title">Store RR Axle por modelo — histórico marzo</p>',
                unsafe_allow_html=True)

    ejes_hist = st.multiselect("Modelos de eje", EJES,
                               default=[e for e in [11,19,26] if e in EJES],
                               key="hist_ejes")
    if ejes_hist:
        fig_hs = go.Figure()
        colors = px.colors.qualitative.Set2
        for i, eje in enumerate(ejes_hist):
            col = f'eje_{eje}'
            if col in df_store.columns:
                fig_hs.add_trace(go.Scatter(
                    x=df_store['hour'], y=df_store[col],
                    name=f"Eje {eje}",
                    line=dict(color=colors[i % len(colors)], width=1.8)))
                fig_hs.add_hline(y=STOCK_STD_EJE.get(eje,1),
                                 line=dict(color=colors[i%len(colors)], dash="dot", width=1))
        fig_hs.add_hline(y=0, line=dict(color="#dc2626", width=1.5),
                         annotation_text="Faltante", annotation_position="right")
        fig_hs.update_layout(height=320, margin=dict(l=10,r=80,t=10,b=20),
                             plot_bgcolor="white", paper_bgcolor="white",
                             legend=dict(orientation="h", y=1.1, x=0),
                             yaxis=dict(title="Unidades en store", gridcolor="#f0f0f0"),
                             xaxis=dict(gridcolor="#f0f0f0"),
                             font=dict(family="sans-serif", size=12))
        st.plotly_chart(fig_hs, use_container_width=True)

        # Resumen de eventos críticos por eje
        st.markdown('<p class="section-title">Eventos críticos por modelo de eje — marzo</p>',
                    unsafe_allow_html=True)
        resumen = []
        for eje in ejes_hist:
            col = f'eje_{eje}'
            if col in df_store.columns:
                s = df_store[col]
                resumen.append({
                    'Eje': eje,
                    'Std store': STOCK_STD_EJE.get(eje,1),
                    'Mínimo alcanzado': int(s.min()),
                    'Horas en faltante (≤0)': int((s<=0).sum()),
                    'Horas crítico (<30% std)': int((s < STOCK_STD_EJE.get(eje,1)*0.3).sum()),
                    'Horas bajo std': int((s < STOCK_STD_EJE.get(eje,1)).sum()),
                })
        st.dataframe(pd.DataFrame(resumen), use_container_width=True)

st.divider()
st.caption("Toyota Argentina · Production Control · Buffer Prediction System v3.0 · Datos reales marzo 2026")
