# Financial News Sentiment Monitor

**Monitor de sentimiento en noticias financieras de Expansión México y su relación con el mercado bursátil.**

Proyecto de análisis económico-financiero que descarga titulares de Expansión México vía RSS, los clasifica con procesamiento de lenguaje natural (NLP) y compara el sentimiento agregado con el rendimiento diario del **IPC México (`^MXX`)** o del **S&P 500 (`^GSPC`)** obtenido con `yfinance`.

El resultado es un dashboard interactivo en Streamlit, un pipeline reproducible desde la terminal y una batería de pruebas que no dependen de internet.

> **Aviso:** este es un proyecto académico y exploratorio. No constituye asesoría de inversión. Una correlación no demuestra causalidad y la clasificación automática de noticias puede equivocarse.

---

## 1. Descripción general

| Elemento | Detalle |
|---|---|
| Fuente de noticias | Expansión México (RSS oficial de Mercados, Economía y Negocios) |
| Fuente de mercado | Yahoo Finance mediante `yfinance` |
| Índices | IPC México (`^MXX`) y S&P 500 (`^GSPC`) |
| Modelo NLP | `bardsai/finance-sentiment-es-base` (BERT financiero en español) |
| Alternativa | `ProsusAI/finbert` solo para titulares en inglés |
| Interfaz | Streamlit + Plotly |
| Almacenamiento | CSV locales en `data/` (histórico, caché y resultados) |
| Pruebas | `pytest`, con datos sintéticos y sin red |

El proyecto nace de una pregunta sencilla de economía financiera: **¿el tono de las noticias financieras se asocia con el movimiento diario del mercado?** La respuesta se presenta con prudencia: se calculan correlaciones y una regresión, pero se explican las limitaciones de inferir causalidad con datos observacionales.

---

## 2. Objetivo general

Construir una herramienta reproducible que permita **medir el sentimiento de las noticias financieras de Expansión México** y **contrastarlo descriptivamente con el comportamiento de un índice bursátil**, integrando NLP, análisis de datos y visualización interactiva.

## 3. Objetivos específicos

1. Recopilar automáticamente titulares y descripciones desde los RSS de Expansión México.
2. Limpiar, deduplicar y fechar las noticias, identificando las que no tienen fecha.
3. Clasificar cada noticia como positiva, negativa o neutral con un modelo de lenguaje.
4. Conservar las probabilidades y la confianza de cada clasificación.
5. Descargar precios históricos y calcular rendimientos porcentuales diarios.
6. Alinear noticias y sesiones bursátiles considerando cierres, fines de semana y festivos.
7. Construir un indicador diario de sentimiento entre −1 y +1.
8. Calcular correlaciones de Pearson y Spearman, rezagos y una regresión lineal simple.
9. Presentar los resultados en un dashboard profesional con secciones de resumen, noticias, mercado, comparación, estadística y metodología.
10. Documentar limitaciones y evitar conclusiones causales injustificadas.

---

## 4. Justificación económica

El proyecto se apoya en varias ideas de la economía y las finanzas conductuales:

- **Expectativas de los agentes.** Los inversionistas forman expectativas con la información disponible. Las noticias pueden actualizar esas expectativas y, en consecuencia, las decisiones de compra y venta.
- **Sentimiento del mercado.** El tono colectivo de la cobertura periodística puede funcionar como un indicador del estado de ánimo de los participantes, aunque no necesariamente anticipe precios.
- **Economía conductual.** Sesgos como el exceso de confianza, la aversión a las pérdidas, el anclaje o la reacción exagerada pueden hacer que el mercado responda de forma no lineal a las noticias.
- **Ruido informativo.** No toda noticia contiene información relevante; parte de la cobertura es ruido, repetición o contenido patrocinado. Por eso se excluyen categorías publicitarias y se reporta el número de noticias por día.
- **Reacción ante nueva información.** La hipótesis de eficiencia informacional sugiere que el precio incorpora rápidamente la información pública. Si el mercado es eficiente, el sentimiento debería tener poca capacidad explicativa adicional; si hay fricciones, podría observarse una asociación rezagada.
- **Causalidad inversa.** El mercado también genera noticias: una caída fuerte produce titulares negativos. Esto hace que la interpretación causal sea especialmente delicada.

El análisis es **descriptivo y exploratorio**. Su valor pedagógico está en mostrar cómo se construye la evidencia, qué supuestos se hacen y qué no se puede concluir.

---

## 5. Conceptos económicos y estadísticos utilizados

| Concepto | Uso en el proyecto |
|---|---|
| Sentimiento agregado | `(positivas − negativas) / total` por sesión |
| Rendimiento porcentual | `((C_t / C_{t−1}) − 1) × 100` |
| Correlación de Pearson | Asociación lineal entre sentimiento y rendimiento |
| Correlación de Spearman | Asociación monótona basada en rangos |
| Regresión MCO | `rendimiento_t = α + β · sentimiento_t + ε_t` |
| Errores Newey-West | Errores estándar robustos a heterocedasticidad y autocorrelación |
| Rezagos | Sentimiento de `t−k` frente al rendimiento de `t` |
| Volatilidad anualizada | Desviación estándar de rendimientos × √252 |
| Drawdown | Caída desde el máximo previo del índice |
| Causalidad inversa | El mercado influye en las noticias, no solo al revés |
| Variables omitidas | Tasas, inflación, petróleo, tipo de cambio, riesgo global, etc. |

---

## 6. Tecnologías utilizadas

| Categoría | Herramienta |
|---|---|
| Lenguaje | Python 3.11+ |
| Noticias | `feedparser`, `requests` |
| Datos | `pandas`, `numpy` |
| NLP | `transformers`, `torch`; respaldo léxico propio |
| Mercado | `yfinance` |
| Estadística | `scipy`, `statsmodels` |
| Visualización | `plotly` |
| Interfaz | `streamlit` |
| Pruebas | `pytest` |

No se requieren claves API de pago. El proyecto no utiliza `BeautifulSoup` porque el RSS ya proporciona título, descripción, fecha, enlace y categoría; el HTML residual se limpia con expresiones regulares en `src/utils.py`. Tampoco se utiliza `nltk` porque el modelo Transformer y el léxico de respaldo cubren la tokenización necesaria.

---

## 7. Arquitectura del proyecto

```
┌──────────────────────────┐
│  Expansión México (RSS)  │
│  mercados / economía /   │
│  negocios                │
└────────────┬─────────────┘
             │ feedparser + requests
             ▼
┌──────────────────────────┐      ┌──────────────────────────┐
│ src/news_collector.py    │      │  Yahoo Finance (yfinance)│
│ limpieza, fechas, dedup  │      │  ^MXX / ^GSPC            │
└────────────┬─────────────┘      └────────────┬─────────────┘
             │                                 │
             ▼                                 ▼
┌──────────────────────────┐      ┌──────────────────────────┐
│ src/sentiment_analyzer.py│      │ src/market_data.py       │
│ Transformer o léxico     │      │ precios y rendimientos   │
└────────────┬─────────────┘      └────────────┬─────────────┘
             └──────────────┬──────────────────┘
                            ▼
             ┌──────────────────────────────┐
             │ src/data_processor.py        │
             │ alineación temporal +        │
             │ indicador diario             │
             └──────────────┬───────────────┘
                            ▼
             ┌──────────────────────────────┐
             │ src/economic_analysis.py     │
             │ Pearson, Spearman, MCO,      │
             │ rezagos e interpretación     │
             └──────────────┬───────────────┘
                            ▼
             ┌──────────────────────────────┐
             │ app.py (Streamlit + Plotly)  │
             │ dashboard interactivo        │
             └──────────────────────────────┘

Orquestador: src/pipeline.py  ·  Configuración: config/settings.py
Utilidades: src/utils.py      ·  Gráficas: src/visualizations.py
```

La lógica está separada de la interfaz. `app.py` no descarga ni clasifica por sí mismo: llama al pipeline y a las funciones de análisis. Esto permite probar cada pieza y reutilizarla en un notebook o en la terminal.

---

## 8. Estructura de carpetas

```
financial-news-sentiment-monitor/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── pytest.ini
├── .gitignore
├── .env.example
├── .streamlit/
│   └── config.toml
├── config/
│   ├── __init__.py
│   └── settings.py
├── data/
│   ├── raw/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   └── cache/
│       └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── news_collector.py
│   ├── sentiment_analyzer.py
│   ├── market_data.py
│   ├── data_processor.py
│   ├── economic_analysis.py
│   ├── visualizations.py
│   ├── pipeline.py
│   └── utils.py
├── tests/
│   ├── conftest.py
│   ├── test_news_collector.py
│   ├── test_sentiment_analyzer.py
│   ├── test_market_data.py
│   ├── test_data_processor.py
│   ├── test_economic_analysis.py
│   └── test_pipeline.py
└── notebooks/
    └── exploratory_analysis.ipynb
```

Los archivos de `data/` no se versionan: se regeneran al ejecutar el proyecto y se excluyen con `.gitignore`. Las carpetas se conservan con `.gitkeep`.

---

## 9. Instalación paso a paso (Windows PowerShell)

### 9.1 Requisitos previos

- Python 3.11 o superior. Verifica con:

```powershell
python --version
```

- Conexión a internet para descargar noticias, cotizaciones y, la primera vez, el modelo de Hugging Face.
- Git (opcional, para subir el proyecto a GitHub).

### 9.2 Clonar o entrar al proyecto

```powershell
cd C:\ruta\a\financial-news-sentiment-monitor
```

### 9.3 Crear y activar el entorno virtual

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Si PowerShell bloquea la activación por la política de ejecución:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### 9.4 Instalar dependencias

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> La instalación de `torch` puede tardar varios minutos y ocupar espacio en disco. Si solo quieres probar la interfaz sin descargar el modelo, puedes usar el backend léxico: `$env:SENTIMENT_BACKEND = "lexicon"`.

### 9.5 Ejecutar el dashboard

```powershell
streamlit run app.py
```

Se abrirá una página en el navegador (por defecto `http://localhost:8501`).

---

## 10. Instalación en macOS y Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Si `python3` no existe, instala Python 3.11+ desde python.org o con el gestor de tu distribución.

---

## 11. Configuración

### 11.1 Feeds RSS

Los endpoints utilizados están definidos en `config/settings.py`:

```python
RSS_FEEDS = {
    "Expansión México · Mercados": "https://expansion.mx/rss/mercados",
    "Expansión México · Economía": "https://expansion.mx/rss/economia",
    "Expansión México · Negocios": "https://expansion.mx/rss/negocios",
}
```

Fueron verificados el **2 de diciembre de 2026**: los tres respondieron `200` con XML válido. Las rutas `/economia/rss`, `/mercados/rss` y `/negocios/rss` respondieron `404` y **no se usan**. No se inventaron endpoints.

Para cambiar el feed sin editar código:

```powershell
$env:EXPANSION_RSS_URL = "https://expansion.mx/rss/mercados"
streamlit run app.py
```

También puedes editar `RSS_FEEDS` en `config/settings.py`.

### 11.2 Índice bursátil

El índice se elige en la barra lateral. Los tickers están en `config/settings.py`:

```python
"S&P 500":   {"ticker": "^GSPC", ...}
"IPC México":{"ticker": "^MXX",  ...}
```

### 11.3 Modelo de sentimiento

El modelo recomendado es `bardsai/finance-sentiment-es-base`. Para cambiarlo:

```powershell
$env:SENTIMENT_MODEL = "ProsusAI/finbert"   # solo titulares en inglés
$env:SENTIMENT_BACKEND = "auto"              # auto | transformer | lexicon
```

### 11.4 Variables de entorno

Copia `.env.example` como referencia. **Streamlit no carga `.env` automáticamente**; exporta las variables en la terminal antes de ejecutar la app.

### 11.5 Caché y datos

- `data/raw/news_raw.csv`: histórico de noticias.
- `data/cache/sentiment_cache.csv`: titulares ya clasificados.
- `data/cache/market/prices_*.csv`: precios por ticker.
- `data/processed/market_prices.csv`: precios completos (OHLCV) del último análisis.
- `data/processed/`: resultados listos para el dashboard.

El botón **Actualizar datos** fuerza una descarga nueva. La caché evita volver a descargar lo mismo en cada rerun.

---

## 12. Ejecución

### 12.1 Dashboard

```powershell
streamlit run app.py
```

### 12.2 Pipeline desde la terminal

```powershell
# IPC México, 120 días, motor automático
python -m src.pipeline --index "IPC México" --days 120 --backend auto

# S&P 500 con backend léxico (sin descargar modelo)
python -m src.pipeline --index "S&P 500" --days 90 --backend lexicon

# Forzar actualización e ignorar cachés
python -m src.pipeline --index "IPC México" --days 120 --force
```

El pipeline imprime un resumen y guarda los CSV/JSON en `data/processed/`.

### 12.3 Notebook

```powershell
jupyter notebook notebooks/exploratory_analysis.ipynb
```

Si no tienes Jupyter:

```powershell
pip install notebook
```

---

## 13. Funcionalidades del dashboard

### A. Resumen general

- Índice seleccionado y último cierre.
- Rendimiento de la última sesión.
- Sentimiento agregado del periodo y de la última sesión.
- Número de noticias y cobertura de sesiones.
- Dona de distribución del sentimiento.
- Velocímetro del sentimiento.
- Volumen diario de noticias por tono.

### B. Noticias financieras

- Tabla con fecha local, titular, categoría, sentimiento, confianza, probabilidades y enlace.
- Filtros por tono y búsqueda en el titular.
- Descarga de la vista filtrada en CSV.
- Enlaces a la nota original.

### C. Evolución del sentimiento

- Serie diaria del índice de sentimiento.
- Media móvil de 3 sesiones.
- Volumen de noticias positivas, negativas y neutrales.
- Sentimiento por categoría.
- Distribución por hora de publicación.
- Tabla diaria con porcentajes y confianza media.

### D. Comportamiento del mercado

- Evolución del nivel del índice.
- Rendimientos diarios en barras.
- Rendimiento total, volatilidad anualizada, mejor y peor sesión, máximo drawdown.
- Últimas sesiones con OHLCV.

### E. Sentimiento vs. mercado

- Doble eje: sentimiento y rendimiento diario.
- Dispersión con recta de regresión.
- Correlaciones por rezago.
- Advertencia explícita sobre causalidad.

### F. Análisis estadístico

- Pearson y Spearman con valor p.
- Regresión MCO con pendiente, intercepto, R², error estándar, intervalo de confianza y valor p.
- Número de observaciones.
- Interpretación económica automatizada y prudente.
- Mensaje alternativo si no hay datos suficientes.

### G. Metodología

- Fuentes y verificación de endpoints.
- Justificación del modelo NLP.
- Fórmulas del sentimiento y del rendimiento.
- Alineación temporal.
- Estadística utilizada.
- Limitaciones y advertencias.
- Comandos de reproducibilidad.

---

## 14. Metodología de análisis

### 14.1 Noticias

1. Se descargan tres feeds RSS de Expansión México con `requests` y se parsean con `feedparser`.
2. Se extraen título, descripción, fecha, enlace, fuente, categoría y autor.
3. Se limpian etiquetas HTML y se recortan descripciones largas.
4. Se eliminan duplicados por `guid`, URL y título normalizado.
5. Se identifican noticias sin fecha con `date_missing=True`; no se les asigna una fecha artificial para el análisis.
6. Se excluyen categorías publicitarias como `Bespoke ad`.

### 14.2 Sentimiento

Cada titular (más una parte corta de la descripción) se clasifica en `positive`, `negative` o `neutral`. Se conservan:

- `sentiment_label`
- `p_positive`, `p_negative`, `p_neutral`
- `sentiment_confidence` (probabilidad de la clase elegida)
- `sentiment_score = p_positive − p_negative`

Indicador diario:

\[
\text{Sentimiento}_t =
\frac{\text{positivas}_t - \text{negativas}_t}{\text{total}_t}
\]

Está acotado entre −1 y +1. También se calculan porcentajes por categoría, tono medio y confianza media. El umbral de confianza es configurable en la barra lateral; las noticias por debajo se excluyen antes de agregar.

### 14.3 Mercado

Se usa exclusivamente `yfinance`:

\[
R_t = \left(\frac{C_t}{C_{t-1}} - 1\right) \times 100
\]

Se eliminan días sin cotización, no se interpolan precios y se descarta la vela del día en curso si el mercado no ha cerrado. Si el ticker no está disponible, se lanza un error controlado y se usa la caché local si existe.

### 14.4 Alineación temporal

- Fechas del RSS en UTC → hora de Ciudad de México.
- Noticia antes de las 15:00 (cierre de referencia) → sesión de ese día.
- Noticia después del cierre o en fin de semana → siguiente sesión bursátil.
- Festivos → siguiente sesión con cotización real.
- Noticias anteriores a la primera sesión o posteriores a la última → fuera del análisis (`NaT`).

### 14.5 Estadística

- **Pearson**: relación lineal.
- **Spearman**: relación monótona por rangos.
- **Regresión MCO**: `rendimiento_t = α + β · sentimiento_t + ε_t`, con errores Newey-West (HAC).
- **Rezagos**: sentimiento de `t−k` contra rendimiento de `t`.

Si hay menos de 10 sesiones con noticias, el dashboard muestra un aviso y **no** calcula correlaciones. Un coeficiente con 2 o 3 observaciones sería engañoso.

---

## 15. Ejemplo de ejecución verificada

El 2 de diciembre de 2026 se ejecutó:

```powershell
python -m src.pipeline --index "IPC México" --days 120 --backend transformer
```

Resultado de esa corrida con **`bardsai/finance-sentiment-es-base`** (BERT financiero en español, CPU):

| Métrica | Valor |
|---|---|
| Noticias analizadas | 149 |
| Sesiones con noticias | 29 |
| Sesiones de mercado | 83 |
| Sentimiento medio (tono de las noticias) | +0.073 |
| Pearson | +0.017 (p = 0.928) |
| Spearman | +0.019 |
| Pendiente β | +0.026 |
| R² | 0.0003 |

**Interpretación:** en esa muestra no se observa una asociación estadísticamente significativa entre el sentimiento de los titulares y el rendimiento diario del IPC. El R² es prácticamente cero. Esto **no** demuestra que las noticias sean irrelevantes: la muestra es corta, el indicador es ruidoso, hay variables omitidas y la clasificación es automática. El ejemplo sirve para mostrar el flujo, no para extraer una conclusión económica definitiva.

> Los resultados cambian con el backend (Transformer o léxico), con el modelo y al acumular más historial. No se presentan datos simulados como si fueran reales. La corrida con el clasificador léxico de respaldo produjo valores distintos; ambos se documentan como ejercicios exploratorios.

---

## 16. Pruebas

```powershell
python -m pytest tests -q
```

Las pruebas cubren:

- Parseo de RSS, limpieza de HTML, fechas, duplicados y noticias sin fecha.
- Normalización de etiquetas y clasificación con el backend léxico.
- Caché de sentimiento.
- Cálculo de rendimientos, drawdown, resumen y caché de mercado.
- Alineación temporal, indicador diario, porcentajes y unión.
- Pearson, Spearman, regresión, rezagos y muestras insuficientes.

No requieren conexión a internet: usan un RSS sintético y precios simulados. La corrida de verificación terminó con **70 pruebas aprobadas**.

---

## 17. Limitaciones

1. **Ventana corta del RSS.** Expansión México publica solo las notas más recientes en cada feed. La primera ejecución puede cubrir pocas semanas; el histórico crece con cada actualización. Para un estudio largo se necesitaría un archivo histórico propio o una fuente con archivo, respetando sus condiciones.
2. **Pocas noticias por día.** El indicador diario es discreto y puede pasar de −1 a +1 con una sola nota. La media móvil suaviza, pero no crea información.
3. **Errores de clasificación.** Ironía, negaciones, titulares ambiguos, lenguaje figurado y contexto pueden confundir al modelo. El umbral de confianza ayuda, pero no elimina el problema.
4. **Causalidad.** La correlación no implica causalidad. Hay variables omitidas, simultaneidad y causalidad inversa.
5. **Horarios.** Las noticias posteriores al cierre se desplazan a la siguiente sesión; no se observa el momento exacto de incorporación al precio.
6. **`yfinance` no es oficial.** Puede fallar, retrasarse o cambiar de formato. El proyecto usa caché y errores controlados, pero no garantiza disponibilidad.
7. **Cobertura.** No todas las sesiones tienen noticias; la muestra efectiva es menor que el periodo descargado.
8. **Sesgo de selección.** Solo se analizan noticias de Expansión México, no de todo el ecosistema informativo.
9. **Clasificación de titulares, no del cuerpo.** El RSS no siempre incluye el texto completo; el análisis se limita a título y descripción.
10. **Modelo dependiente del entorno.** Si `torch`/`transformers` no están disponibles, se usa el léxico; los resultados no son directamente comparables entre backends. El modelo `bardsai/finance-sentiment-es-base` pesa aproximadamente 440 MB y la primera descarga puede tardar; si falla, el backend `auto` cae al léxico.

---

## 18. Posibles mejoras futuras

- Acumular un histórico propio durante varios meses y versionarlo con Parquet.
- Añadir un calendario de mercados (por ejemplo, `pandas_market_calendars`) para festivos de BMV y NYSE.
- Probar modelos multilingües y comparar su acuerdo con anotación humana.
- Incorporar análisis de temas (topic modeling) y extracción de entidades.
- Usar noticias de varias fuentes y medir el consenso informativo.
- Modelos de series de tiempo (ARIMAX, VAR) y pruebas de causalidad de Granger con la debida cautela.
- Análisis de eventos y ventanas alrededor de anuncios del banco central.
- Panel de backtesting de una estrategia ingenua basada en sentimiento, con costos de transacción.
- Internacionalización de la interfaz y tests de UI con Playwright.
- Despliegue en Streamlit Community Cloud con datos de solo lectura.

---

## 19. Subir el proyecto a GitHub

```powershell
git init
git add .
git commit -m "Proyecto inicial: monitor de sentimiento en noticias financieras"
git branch -M main
git remote add origin https://github.com/TU_USUARIO/financial-news-sentiment-monitor.git
git push -u origin main
```

Antes de subir, comprueba que no se incluyan datos generados ni credenciales:

```powershell
git status
```

Los archivos de `data/` y `.env` están ignorados. `.env.example` sí se versiona.

---

## 20. Solución de problemas

| Problema | Solución |
|---|---|
| `streamlit` no se reconoce | Activa el entorno virtual e instala `requirements.txt` |
| Error al activar `Activate.ps1` | `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` |
| El modelo tarda mucho o falla | Usa backend `lexicon` o revisa la conexión a Hugging Face |
| `yfinance` no devuelve datos | Revisa el ticker, la conexión y vuelve a intentar; se usará la caché si existe |
| No hay suficientes observaciones | Acumula más días de noticias o amplía el periodo; no se muestran correlaciones con muestras pequeñas |
| `torch` ocupa demasiado | Instala solo para CPU o usa el backend léxico |

---

## 21. Licencia

MIT. Consulta `LICENSE`.

Los datos de Expansión México y Yahoo Finance pertenecen a sus titulares y están sujetos a sus condiciones de uso. Este repositorio solo utiliza titulares y descripciones disponibles en el RSS, no reproduce artículos completos ni evade controles de acceso.

---

## 22. Autoría y contexto

Proyecto desarrollado como ejercicio de **Data Science y análisis económico-financiero** con enfoque pedagógico: cada módulo está comentado y separado para que pueda explicarse y mantenerse. Si lo usas en un portafolio, cita la fuente de los datos y aclara que los resultados son exploratorios.
