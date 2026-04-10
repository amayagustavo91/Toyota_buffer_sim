# Toyota · Buffer Prediction System — Prototipo v0.1

Sistema predictivo de buffers intermedios para Pintura, Frame y Eje Trasero.
Simula el circuito cabina (Welding → Pintura → Ensamble) y el circuito chasis
(Frame + Eje Trasero → Ensamble), incluyendo la ruptura de FIFO por reparaciones en Pintura.

---

## Cómo correrlo en 3 pasos

### Opción A — Google Colab (recomendado, sin instalar nada)

1. Abrí [colab.research.google.com](https://colab.research.google.com)
2. Creá un nuevo notebook y pegá estas celdas:

**Celda 1 — Instalación:**
```python
!pip install streamlit pyngrok plotly pandas numpy -q
```

**Celda 2 — Subir el archivo:**
```python
from google.colab import files
uploaded = files.upload()   # subí app.py desde tu computadora
```

**Celda 3 — Correr la app:**
```python
from pyngrok import ngrok
import subprocess, threading

def run():
    subprocess.run(["streamlit", "run", "app.py",
                    "--server.port=8501", "--server.headless=true"])

threading.Thread(target=run, daemon=True).start()

import time; time.sleep(4)
public_url = ngrok.connect(8501)
print("→ Abrí este link:", public_url)
```

---

### Opción B — Streamlit Community Cloud (link público para compartir)

1. Subí los archivos `app.py` y `requirements.txt` a un repositorio GitHub (puede ser privado)
2. Entrá a [share.streamlit.io](https://share.streamlit.io)
3. Conectá tu cuenta de GitHub y seleccioná el repo
4. Deploy → en 2 minutos tenés un link público para compartir con el Comité

---

### Opción C — Local (si tenés Python instalado)

```bash
pip install streamlit pandas numpy plotly
streamlit run app.py
```

---

## Qué simula el prototipo

| Componente | Lógica simulada |
|---|---|
| Welding | Produce 286 veh/turno en FIFO con mix de 6 modelos |
| Pintura | ~30% de vehículos van a reparación y pierden FIFO |
| Frame | Fabrica en FIFO (orden Welding) pero debe entregar según orden Pintura |
| Eje Trasero | Fabrica en paralelo, mismo problema de desacople de secuencia |
| Buffer calc | Stock = entradas sin salida correspondiente por proceso |
| Predicción | Proyección lineal de tendencia reciente a +1/+2/+3/+4h |
| Alertas | Automáticas cuando el buffer proyectado cruza umbral mínimo o máximo |

## Parámetros ajustables (sidebar)

- Tasa de reparación en Pintura (%)
- Eficiencia de cada proceso (%)
- Cantidad de turnos a simular
- Umbrales de alerta por proceso
- Semilla para reproducibilidad

---

## Próximos pasos para evolucionar el prototipo

1. **Conectar datos reales**: reemplazar el generador sintético por una lectura de CSV exportado del sistema de tracking points
2. **Modelo ML**: reemplazar la proyección lineal por Prophet o LSTM entrenado con histórico real
3. **Tiempo de impacto en Ensamble**: calcular la propagación de la burbuja considerando los buffers intermedios entre el proceso afectado y Ensamble
4. **Integración Power BI**: exportar los KPIs calculados a un dataset de Power BI para el dashboard corporativo
