"""Dashboard interactivo del Monitor de sentimiento en noticias financieras.

Este archivo contiene **solo la interfaz** (Streamlit). La descarga de noticias,
la clasificación, la unión de datos y la estadística viven en ``src/`` y
``config/``. Esa separación permite probar la lógica sin abrir el navegador y
mantener el dashboard fácil de leer.

Ejecución:
    streamlit run app.py
"""

from __future__ import annotations

import html
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from config import settings
from src import data_processor, economic_analysis, pipeline, visualizations
from src.sentiment_analyzer import SentimentAnalyzer
from src.utils import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuración visual
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Financial News Sentiment Monitor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
    .stApp {
        background:
            radial-gradient(1200px 600px at 15% -10%, rgba(56, 189, 248, 0.10), transparent 55%),
            radial-gradient(900px 500px at 100% 0%, rgba(34, 197, 94, 0.07), transparent 50%),
            #070d18;
    }
    header[data-testid="stHeader"] { background: transparent; }
    div[data-testid="stMetric"] {
        background: linear-gradient(160deg, #101c2f 0%, #0c1626 100%);
        border: 1px solid #22324a;
        border-radius: 16px;
        padding: 1rem 1.1rem;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.18);
    }
    div[data-testid="stMetricLabel"] p {
        color: #94a3b8 !important;
        font-size: 0.78rem !important;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    div[data-testid="stMetricValue"] {
        color: #e5edf8 !important;
        font-weight: 700;
    }
    div[data-testid="stMetricDelta"] { font-size: 0.82rem; }
    .hero {
        background: linear-gradient(120deg, rgba(17, 28, 46, 0.98), rgba(8, 18, 33, 0.98));
        border: 1px solid #22324a;
        border-radius: 22px;
        padding: 1.5rem 1.7rem 1.35rem 1.7rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 22px 60px rgba(0, 0, 0, 0.28);
    }
    .hero-eyebrow {
        color: #38bdf8;
        font-size: 0.72rem;
        letter-spacing: 0.18em;
        font-weight: 700;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .hero h1 {
        color: #f1f5fb;
        font-size: 2.0rem;
        line-height: 1.12;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.02em;
    }
    .hero p { color: #a7b7ca; margin: 0; font-size: 0.95rem; }
    .hero-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.9rem;
    }
    .pill {
        background: rgba(56, 189, 248, 0.10);
        border: 1px solid rgba(56, 189, 248, 0.25);
        color: #bae6fd;
        border-radius: 999px;
        padding: 0.22rem 0.62rem;
        font-size: 0.74rem;
        font-weight: 600;
    }
    .pill-green { background: rgba(34, 197, 94, 0.10); border-color: rgba(34,197,94,.25); color: #bbf7d0; }
    .pill-red { background: rgba(239, 68, 68, 0.10); border-color: rgba(239,68,68,.25); color: #fecaca; }
    .pill-gray { background: rgba(148, 163, 184, 0.10); border-color: rgba(148,163,184,.25); color: #e2e8f0; }
    .section-note {
        color: #94a3b8;
        font-size: 0.86rem;
        line-height: 1.55;
        border-left: 3px solid #38bdf8;
        padding-left: 0.8rem;
        margin: 0.35rem 0 0.9rem 0;
    }
    .warning-box {
        background: rgba(251, 191, 36, 0.07);
        border: 1px solid rgba(251, 191, 36, 0.30);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        color: #fde68a;
        font-size: 0.9rem;
        line-height: 1.55;
    }
    .info-box {
        background: rgba(56, 189, 248, 0.06);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        color: #cfe8fb;
        font-size: 0.9rem;
        line-height: 1.55;
    }
    div[data-testid="stTabs"] button p { font-size: 0.9rem; }
    .stDataFrame { border-radius: 12px; overflow: hidden; }
    footer { visibility: hidden; }
    @media (max-width: 900px) {
        .hero h1 { font-size: 1.45rem; }
    }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

PLOT_CONFIG = {"displayModeBar": False, "responsive": True}
SENTIMENT_FILTER_OPTIONS = ["positive", "negative", "neutral"]
BACKEND_LABELS = {
    "auto": "Automático (Transformer si está disponible)",
    "transformer": "Transformer (Hugging Face)",
    "lexicon": "Léxico (sin internet, respaldo)",
}
PERIOD_OPTIONS = [30, 60, 90, 120, 180, 365]


# ---------------------------------------------------------------------------
# Utilidades de presentación
# ---------------------------------------------------------------------------
def _fmt_number(value: Any, digits: int = 2, suffix: str = "") -> str:
    """Formatea un número de forma segura (``—`` si falta)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:,.{digits}f}{suffix}"


def _fmt_signed(value: Any, digits: int = 2, suffix: str = "") -> str:
    """Formatea un número con signo explícito."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(number):
        return "—"
    return f"{number:+,.{digits}f}{suffix}"


def _fmt_pct(value: Any, digits: int = 1) -> str:
    """Formatea un porcentaje ya expresado en escala 0-100."""
    return _fmt_number(value, digits, " %")


def _fmt_date(value: Any) -> str:
    """Fecha corta en formato dd/mm/aaaa."""
    try:
        return pd.Timestamp(value).strftime("%d/%m/%Y")
    except (TypeError, ValueError):
        return "—"


def _sentiment_badge(label: str, text: str | None = None) -> str:
    """Devuelve un ``span`` HTML con el color del sentimiento."""
    css_class = {
        "positive": "pill pill-green",
        "negative": "pill pill-red",
    }.get(label, "pill pill-gray")
    label_es = text or settings.SENTIMENT_LABELS_ES.get(label, label)
    return f'<span class="{css_class}">{html.escape(label_es)}</span>'


def _weighted_sentiment(news: pd.DataFrame) -> float:
    """Índice agregado del periodo: (positivas - negativas) / total."""
    if news is None or news.empty or "sentiment_label" not in news.columns:
        return float("nan")
    total = len(news)
    positives = int((news["sentiment_label"] == "positive").sum())
    negatives = int((news["sentiment_label"] == "negative").sum())
    return (positives - negatives) / total if total else float("nan")


def _date_bounds(news: pd.DataFrame) -> tuple[date, date] | None:
    """Rango de fechas de publicación disponible en las noticias."""
    if news is None or news.empty:
        return None
    dates = pd.to_datetime(news.get("published_local"), errors="coerce").dropna()
    if dates.empty:
        return None
    return dates.min().date(), dates.max().date()


def _plotly(figure: Any, key: str) -> None:
    """Muestra una figura de Plotly con una clave única.

    Streamlit genera el identificador de cada elemento a partir de sus
    parámetros. Como algunas gráficas se repiten en varias pestañas (por
    ejemplo, el volumen de noticias), es obligatorio darles una clave distinta.
    """
    st.plotly_chart(
        figure,
        config=PLOT_CONFIG,
        key=key,
    )


# ---------------------------------------------------------------------------
# Carga de datos (con caché de Streamlit)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=60)
def _load_saved_results():
    """Lee los últimos resultados guardados en ``data/processed``."""
    return pipeline.load_latest_results()


@st.cache_resource(show_spinner=False)
def _get_analyzer(model_name: str, backend: str) -> SentimentAnalyzer:
    """Mantiene el modelo de NLP en memoria entre reruns del dashboard."""
    return SentimentAnalyzer(model_name=model_name, backend=backend)


def _run_live(params: dict[str, Any]) -> pipeline.PipelineResult:
    """Descarga y procesa datos mostrando una barra de progreso."""
    status = st.status("Actualizando datos…", expanded=True)
    progress = st.progress(0, text="Iniciando descarga…")

    def _callback(stage: str, fraction: float, message: str) -> None:
        progress.progress(min(max(int(fraction * 100), 0), 100), text=message)
        status.update(label=message)

    try:
        result = pipeline.run_pipeline(
            index_name=params["index_name"],
            lookback_days=int(params["lookback_days"]),
            model_name=params["model_name"],
            backend=params["backend"],
            max_news=int(params["max_news"]),
            force_refresh=bool(params.get("force_refresh", False)),
            use_cache=True,
            progress_callback=_callback,
            analyzer=_get_analyzer(params["model_name"], params["backend"]),
        )
    except Exception as exc:
        status.update(label="No se pudieron actualizar los datos", state="error", expanded=True)
        st.error(
            "La actualización falló. Se conservará la última copia local si existe.\n\n"
            f"Detalle técnico: `{exc}`"
        )
        logger.exception("Fallo al ejecutar el pipeline desde el dashboard")
        raise

    progress.progress(100, text="Datos listos")
    status.update(label="Datos actualizados", state="complete", expanded=False)
    return result


def _initial_params() -> dict[str, Any]:
    """Parámetros por defecto de la primera carga."""
    return {
        "index_name": settings.DEFAULT_INDEX,
        "lookback_days": settings.DEFAULT_LOOKBACK_DAYS,
        "model_name": settings.DEFAULT_SENTIMENT_MODEL,
        "backend": settings.DEFAULT_SENTIMENT_BACKEND,
        "max_news": 200,
        "force_refresh": False,
    }


def _adopt_saved_params(params: dict[str, Any], result: pipeline.PipelineResult) -> None:
    """Ajusta los controles al índice/modelo de la copia guardada."""
    meta = result.meta or {}
    if meta.get("index_name") in settings.MARKET_INDICES:
        params["index_name"] = meta["index_name"]
    if isinstance(meta.get("lookback_days"), (int, float)):
        params["lookback_days"] = int(meta["lookback_days"])
    if meta.get("backend") in BACKEND_LABELS:
        params["backend"] = meta["backend"]
    if meta.get("model_name") in settings.SENTIMENT_MODELS.values():
        params["model_name"] = meta["model_name"]


def _ensure_initial_result() -> None:
    """Carga la copia local al abrir; si no existe, descarga una vez."""
    if st.session_state.get("initialized"):
        return
    saved = _load_saved_results()
    if saved is not None and not saved.news.empty:
        st.session_state.result = saved
        st.session_state.origin = "guardado"
        _adopt_saved_params(st.session_state.params, saved)
    else:
        try:
            st.session_state.result = _run_live(st.session_state.params)
            st.session_state.origin = "rss"
        except Exception:
            st.session_state.result = None
            st.session_state.origin = "error"
    st.session_state.initialized = True
    st.session_state.data_version = st.session_state.get("data_version", 0) + 1


# ---------------------------------------------------------------------------
# Filtros y recálculo
# ---------------------------------------------------------------------------
def _recompute_view(
    result: pipeline.PipelineResult,
    start: date | None,
    end: date | None,
    min_confidence: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Aplica filtros y recalcula sentimiento diario, unión y estadística."""
    news = result.news.copy()
    if news.empty:
        return news, pd.DataFrame(), pd.DataFrame(), {"error": "No hay noticias para analizar."}

    if "sentiment_confidence" in news.columns and min_confidence > 0:
        news = news[
            pd.to_numeric(news["sentiment_confidence"], errors="coerce").fillna(0.0)
            >= min_confidence
        ].copy()

    if start is not None or end is not None:
        news = data_processor.filter_by_date_range(
            news, start=start, end=end, date_column="published_local"
        )

    if news.empty:
        return news, pd.DataFrame(), pd.DataFrame(), {
            "error": "Los filtros dejaron la muestra sin noticias. Amplía el rango o baja la confianza mínima."
        }

    daily = data_processor.compute_daily_sentiment(news)

    if result.prices is None or result.prices.empty:
        merged = pd.DataFrame()
        analysis = {"error": "No hay datos de mercado para unir con el sentimiento."}
        return news, daily, merged, analysis

    try:
        merged = data_processor.merge_sentiment_market(daily, result.prices)
        analysis = economic_analysis.run_economic_analysis(merged)
    except Exception as exc:
        logger.exception("No se pudo recalcular el análisis con los filtros")
        merged = pd.DataFrame()
        analysis = {"error": f"No se pudo recalcular el análisis: {exc}"}

    return news, daily, merged, analysis


def _apply_date_filter(news: pd.DataFrame, date_range: Any) -> tuple[date | None, date | None]:
    """Normaliza la salida de ``st.date_input``."""
    if date_range is None:
        return None, None
    if isinstance(date_range, (tuple, list)):
        if len(date_range) == 2:
            return date_range[0], date_range[1]
        if len(date_range) == 1:
            return date_range[0], date_range[0]
        return None, None
    return date_range, date_range


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
def _render_sidebar(result: pipeline.PipelineResult) -> tuple[dict[str, Any], float, Any]:
    """Dibuja los controles y devuelve parámetros, confianza y rango de fechas."""
    params = st.session_state.params

    with st.sidebar:
        st.markdown(
            """
            <div style="padding:0.2rem 0 0.9rem 0;">
              <div style="font-size:0.68rem;letter-spacing:.18em;color:#38bdf8;font-weight:700;">
                FINANCIAL MONITOR
              </div>
              <div style="font-size:1.25rem;font-weight:750;color:#f1f5fb;line-height:1.2;margin-top:.2rem;">
                Sentimiento &amp; mercado
              </div>
              <div style="font-size:.78rem;color:#94a3b8;margin-top:.35rem;">
                Expansión México · yfinance · NLP
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Parámetros de descarga")
        with st.form("download_form", border=False):
            index_name = st.selectbox(
                "Índice bursátil",
                options=list(settings.MARKET_INDICES.keys()),
                index=list(settings.MARKET_INDICES.keys()).index(params["index_name"])
                if params["index_name"] in settings.MARKET_INDICES
                else 0,
                help="S&P 500 (^GSPC) o IPC México (^MXX).",
            )
            lookback = st.select_slider(
                "Periodo de análisis",
                options=PERIOD_OPTIONS,
                value=params["lookback_days"] if params["lookback_days"] in PERIOD_OPTIONS else 120,
                format_func=lambda days: f"{days} días",
                help="Días naturales de cotizaciones a descargar. El RSS solo conserva las noticias más recientes.",
            )
            model_label = st.selectbox(
                "Modelo de sentimiento",
                options=list(settings.SENTIMENT_MODELS.keys()),
                index=next(
                    (
                        position
                        for position, label in enumerate(settings.SENTIMENT_MODELS)
                        if settings.SENTIMENT_MODELS[label] == params["model_name"]
                    ),
                    0,
                ),
                help=(
                    "El modelo recomendado está entrenado con textos financieros en español. "
                    "FinBERT solo es adecuado para titulares en inglés."
                ),
            )
            backend = st.selectbox(
                "Motor de clasificación",
                options=list(BACKEND_LABELS.keys()),
                index=list(BACKEND_LABELS.keys()).index(params["backend"])
                if params["backend"] in BACKEND_LABELS
                else 0,
                format_func=lambda key: BACKEND_LABELS[key],
                help=(
                    "Automático intenta cargar el Transformer y, si falla, usa el clasificador "
                    "léxico. Léxico no requiere internet ni descargar el modelo."
                ),
            )
            max_news = st.slider(
                "Máximo de noticias a clasificar",
                min_value=50,
                max_value=400,
                value=int(params["max_news"]),
                step=50,
            )
            submitted = st.form_submit_button(
                "Actualizar datos",
                type="primary",
                width="stretch",
            )

        if submitted:
            st.session_state.params = {
                "index_name": index_name,
                "lookback_days": int(lookback),
                "model_name": settings.SENTIMENT_MODELS[model_label],
                "backend": backend,
                "max_news": int(max_news),
                "force_refresh": True,
            }
            try:
                st.session_state.result = _run_live(st.session_state.params)
                st.session_state.origin = "rss"
                st.session_state.data_version = st.session_state.get("data_version", 0) + 1
                st.session_state.pop("date_range_widget", None)
            except Exception:
                # El error ya se mostró; se conserva la copia anterior.
                pass

    # Los filtros se leen después del formulario para que un cambio de datos
    # reinicie el rango de fechas sin provocar estados inválidos.
    result = st.session_state.result or result
    bounds = _date_bounds(result.news if result is not None else pd.DataFrame())
    with st.sidebar:
        st.divider()
        st.markdown("#### Filtros de análisis")
        min_confidence = st.slider(
            "Confianza mínima del modelo",
            0.0,
            1.0,
            0.0,
            0.05,
            help=(
                "Excluye noticias cuya probabilidad de la clase elegida sea menor. "
                "Subir el umbral reduce el ruido, pero también el número de observaciones."
            ),
        )

        if bounds is not None:
            current_version = st.session_state.get("data_version", 0)
            if st.session_state.get("date_version") != current_version:
                st.session_state["date_range_widget"] = bounds
                st.session_state["date_version"] = current_version
            date_range = st.date_input(
                "Rango de fechas de noticias",
                key="date_range_widget",
                min_value=bounds[0],
                max_value=bounds[1],
                help="Filtra las noticias por fecha local de publicación (CDMX).",
            )
        else:
            date_range = None

        st.divider()
        st.caption("Fuente de noticias: Expansión México (RSS oficial).")
        st.caption("Datos de mercado: Yahoo Finance a través de yfinance.")
        if result is not None and result.meta:
            st.caption(
                f"Backend en uso: **{result.meta.get('backend', '—')}** · "
                f"Modelo: `{result.meta.get('model_name', '—')}`"
            )
        if st.button("Borrar caché de la interfaz", width="stretch"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.session_state.initialized = False
            st.rerun()

    return st.session_state.params, min_confidence, date_range


# ---------------------------------------------------------------------------
# Secciones del dashboard
# ---------------------------------------------------------------------------
def _render_hero(result: pipeline.PipelineResult, news: pd.DataFrame, origin: str) -> None:
    """Encabezado con el contexto del análisis."""
    meta = result.meta or {}
    index_name = meta.get("index_name", settings.DEFAULT_INDEX)
    ticker = meta.get("ticker", settings.MARKET_INDICES.get(index_name, {}).get("ticker", "—"))
    generated = meta.get("generated_at")
    generated_text = _fmt_date(generated) if generated else "—"
    source_text = {
        "guardado": "copia local guardada",
        "rss": "descarga reciente",
        "error": "sin datos",
    }.get(origin, origin)
    coverage = len(news) if news is not None else 0

    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-eyebrow">Financial News Sentiment Monitor</div>
          <h1>{html.escape(str(index_name))} · sentimiento de las noticias</h1>
          <p>
            Titulares de Expansión México clasificados con NLP y contrastados con el
            rendimiento diario del índice <b>{html.escape(str(ticker))}</b>.
          </p>
          <div class="hero-meta">
            <span class="pill">Fuente: Expansión México</span>
            <span class="pill">Mercado: yfinance</span>
            <span class="pill">Datos: {source_text}</span>
            <span class="pill">Actualizado: {generated_text}</span>
            <span class="pill">{coverage} noticias en la vista</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_summary(
    result: pipeline.PipelineResult,
    news: pd.DataFrame,
    daily: pd.DataFrame,
    analysis: dict[str, Any],
) -> None:
    """Sección A: resumen general."""
    prices = result.prices
    last_close = float(prices["close"].iloc[-1]) if prices is not None and not prices.empty else float("nan")
    last_return = (
        float(prices["return_pct"].dropna().iloc[-1])
        if prices is not None and "return_pct" in prices.columns and prices["return_pct"].notna().any()
        else float("nan")
    )
    last_sentiment = (
        float(daily["sentiment_index"].iloc[-1]) if daily is not None and not daily.empty else float("nan")
    )
    weighted = _weighted_sentiment(news)
    n_sessions = len(daily) if daily is not None else 0
    coverage = n_sessions / len(prices) * 100.0 if prices is not None and len(prices) else float("nan")

    columns = st.columns(5)
    with columns[0]:
        st.metric(
            "Índice",
            f"{last_close:,.2f}" if np.isfinite(last_close) else "—",
            _fmt_signed(last_return, 2, " %") if np.isfinite(last_return) else None,
            delta_color="normal",
            help="Último cierre disponible y rendimiento de esa sesión.",
        )
    with columns[1]:
        st.metric(
            "Sentimiento del periodo",
            _fmt_signed(weighted),
            "escala -1 a +1",
            delta_color="off",
            help="(noticias positivas − negativas) / total de noticias de la vista.",
        )
    with columns[2]:
        st.metric(
            "Última sesión con noticias",
            _fmt_signed(last_sentiment),
            "sentimiento diario",
            delta_color="off",
            help="Valor del indicador en la última fecha con noticias clasificadas.",
        )
    with columns[3]:
        st.metric(
            "Noticias analizadas",
            f"{len(news):,}",
            f"{n_sessions} sesiones",
            delta_color="off",
            help="Noticias que cumplen los filtros actuales.",
        )
    with columns[4]:
        st.metric(
            "Cobertura de noticias",
            _fmt_pct(coverage, 1),
            "de las sesiones",
            delta_color="off",
            help="Porcentaje de sesiones bursátiles del periodo que tienen al menos una noticia.",
        )

    if analysis.get("error"):
        st.markdown(
            f'<div class="warning-box"><b>Análisis estadístico no disponible.</b><br>{html.escape(str(analysis["error"]))}</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    left, right = st.columns([1.1, 1.0])
    with left:
        distribution = data_processor.sentiment_distribution(news)
        _plotly(visualizations.sentiment_donut(distribution), "summary_donut")
    with right:
        _plotly(visualizations.sentiment_gauge(weighted), "summary_gauge")
        if daily is not None and not daily.empty:
            last = daily.iloc[-1]
            st.markdown(
                f"""
                <div class="info-box">
                  <b>Última sesión analizada:</b> {_fmt_date(last['date'])}<br>
                  Noticias: <b>{int(last['n_news'])}</b> ·
                  Positivas: <b>{_fmt_pct(last['pct_positive'])}</b> ·
                  Negativas: <b>{_fmt_pct(last['pct_negative'])}</b> ·
                  Neutrales: <b>{_fmt_pct(last['pct_neutral'])}</b><br>
                  Índice de sentimiento: <b>{_fmt_signed(last['sentiment_index'])}</b>
                </div>
                """,
                unsafe_allow_html=True,
            )

    _plotly(visualizations.news_volume_chart(daily), "summary_news_volume")

    if news is not None and not news.empty:
        positive = int((news["sentiment_label"] == "positive").sum())
        negative = int((news["sentiment_label"] == "negative").sum())
        neutral = int((news["sentiment_label"] == "neutral").sum())
        st.markdown(
            f"""
            <div class="section-note">
              <b>Lectura rápida.</b> La muestra contiene {positive} noticias positivas,
              {negative} negativas y {neutral} neutrales. El indicador agregado es
              {_fmt_signed(weighted)}. Este valor describe el tono de la cobertura
              periodística, no una predicción del mercado: la sección de estadística
              muestra si la asociación con el rendimiento es fuerte, débil o compatible
              con el azar.
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_news(news: pd.DataFrame) -> None:
    """Sección B: tabla de noticias con filtros."""
    st.markdown("### Noticias financieras")
    st.markdown(
        '<div class="section-note">Filtra por tono, busca palabras en el titular y abre la nota original. '
        "La clasificación es automática y puede equivocarse en titulares irónicos, ambiguos o con negaciones.</div>",
        unsafe_allow_html=True,
    )
    if news is None or news.empty:
        st.info("No hay noticias que cumplan los filtros actuales.")
        return

    filter_columns = st.columns([1.2, 1.6, 1.0])
    with filter_columns[0]:
        selected = st.multiselect(
            "Tono",
            options=SENTIMENT_FILTER_OPTIONS,
            default=SENTIMENT_FILTER_OPTIONS,
            format_func=lambda key: settings.SENTIMENT_LABELS_ES.get(key, key),
        )
    with filter_columns[1]:
        search = st.text_input("Buscar en el titular", placeholder="Ej.: peso, inflación, BMV…")
    with filter_columns[2]:
        max_rows = st.selectbox("Filas a mostrar", options=[50, 100, 200, 500], index=1)

    view = news.copy()
    if selected:
        view = view[view["sentiment_label"].isin(selected)]
    if search:
        view = view[view["title"].str.contains(search, case=False, na=False, regex=False)]

    view = view.sort_values("published_local", ascending=False).head(int(max_rows)).copy()
    if view.empty:
        st.info("Ninguna noticia coincide con la búsqueda.")
        return

    view["published_local"] = pd.to_datetime(view["published_local"], errors="coerce")
    view["fecha"] = view["published_local"].dt.strftime("%d/%m/%Y %H:%M").fillna("Sin fecha")
    view["tono"] = view["sentiment_label"].map(settings.SENTIMENT_LABELS_ES).fillna("—")
    icon = {"positive": "🟢", "negative": "🔴", "neutral": "⚪"}
    view["tono"] = view["sentiment_label"].map(icon).fillna("") + " " + view["tono"]
    view["confianza"] = pd.to_numeric(view["sentiment_confidence"], errors="coerce").round(3)
    view["p_positiva"] = pd.to_numeric(view["p_positive"], errors="coerce").round(3)
    view["p_negativa"] = pd.to_numeric(view["p_negative"], errors="coerce").round(3)

    table = view[
        ["fecha", "title", "category", "tono", "confianza", "p_positiva", "p_negativa", "url"]
    ].rename(
        columns={
            "fecha": "Fecha",
            "title": "Titular",
            "category": "Categoría",
            "tono": "Sentimiento",
            "confianza": "Confianza",
            "p_positiva": "P(positiva)",
            "p_negativa": "P(negativa)",
            "url": "Nota",
        }
    )

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=min(620, 44 + 35 * len(table)),
        column_config={
            "Fecha": st.column_config.TextColumn(width="small"),
            "Titular": st.column_config.TextColumn(width="large"),
            "Categoría": st.column_config.TextColumn(width="small"),
            "Sentimiento": st.column_config.TextColumn(width="small"),
            "Confianza": st.column_config.ProgressColumn(
                min_value=0.0, max_value=1.0, format="%.3f", width="small"
            ),
            "P(positiva)": st.column_config.NumberColumn(format="%.3f", width="small"),
            "P(negativa)": st.column_config.NumberColumn(format="%.3f", width="small"),
            "Nota": st.column_config.LinkColumn(display_text="Abrir ↗", width="small"),
        },
    )

    st.caption(
        f"Mostrando {len(table):,} de {len(news):,} noticias de la vista. "
        "La fecha está en hora local de Ciudad de México."
    )
    st.download_button(
        "Descargar noticias filtradas (CSV)",
        data=table.to_csv(index=False).encode("utf-8-sig"),
        file_name="noticias_sentimiento.csv",
        mime="text/csv",
        width="content",
    )


def _render_sentiment_evolution(daily: pd.DataFrame, news: pd.DataFrame) -> None:
    """Sección C: evolución del sentimiento."""
    st.markdown("### Evolución del sentimiento")
    st.markdown(
        '<div class="section-note">El índice diario va de -1 (predominio de noticias negativas) '
        "a +1 (predominio de positivas). La media móvil suaviza el ruido muestral, pero no "
        "elimina el hecho de que algunos días tienen muy pocas noticias.</div>",
        unsafe_allow_html=True,
    )
    _plotly(visualizations.sentiment_timeline(daily), "evolution_timeline")
    _plotly(visualizations.news_volume_chart(daily), "evolution_news_volume")
    left, right = st.columns(2)
    with left:
        _plotly(visualizations.category_sentiment_chart(news), "evolution_categories")
    with right:
        _plotly(visualizations.publication_hour_chart(news), "evolution_hours")

    if daily is not None and not daily.empty:
        with st.expander("Ver tabla diaria de sentimiento"):
            table = daily.copy()
            table["date"] = pd.to_datetime(table["date"]).dt.strftime("%d/%m/%Y")
            table = table.rename(
                columns={
                    "date": "Fecha",
                    "n_news": "Noticias",
                    "n_positive": "Positivas",
                    "n_negative": "Negativas",
                    "n_neutral": "Neutrales",
                    "sentiment_index": "Índice",
                    "pct_positive": "% positivas",
                    "pct_negative": "% negativas",
                    "pct_neutral": "% neutrales",
                    "mean_sentiment_score": "Tono medio",
                    "mean_confidence": "Confianza media",
                }
            )
            columns = [
                "Fecha", "Noticias", "Positivas", "Negativas", "Neutrales", "Índice",
                "% positivas", "% negativas", "% neutrales", "Tono medio", "Confianza media",
            ]
            st.dataframe(
                table[[column for column in columns if column in table.columns]],
                hide_index=True,
                width="stretch",
                column_config={
                    "Índice": st.column_config.NumberColumn(format="%.3f"),
                    "% positivas": st.column_config.NumberColumn(format="%.1f %%"),
                    "% negativas": st.column_config.NumberColumn(format="%.1f %%"),
                    "% neutrales": st.column_config.NumberColumn(format="%.1f %%"),
                    "Tono medio": st.column_config.NumberColumn(format="%.3f"),
                    "Confianza media": st.column_config.NumberColumn(format="%.3f"),
                },
            )


def _render_market(result: pipeline.PipelineResult) -> None:
    """Sección D: comportamiento del mercado."""
    st.markdown("### Comportamiento del mercado")
    prices = result.prices
    index_name = result.meta.get("index_name", settings.DEFAULT_INDEX) if result.meta else settings.DEFAULT_INDEX
    if prices is None or prices.empty:
        st.info("No hay cotizaciones disponibles para el periodo seleccionado.")
        return

    from src.market_data import summarize_market

    summary = summarize_market(prices, label=index_name)
    columns = st.columns(5)
    metrics = [
        ("Rendimiento total", _fmt_signed(summary["total_return_pct"], 2, " %")),
        ("Volatilidad anualizada", _fmt_pct(summary["annual_volatility_pct"], 1)),
        ("Mejor sesión", _fmt_signed(summary["best_day_pct"], 2, " %")),
        ("Peor sesión", _fmt_signed(summary["worst_day_pct"], 2, " %")),
        ("Máximo drawdown", _fmt_pct(summary["max_drawdown_pct"], 1)),
    ]
    for column, (label, value) in zip(columns, metrics):
        with column:
            st.metric(label, value, delta_color="off", help="Calculado con los precios del periodo descargado.")

    _plotly(
        visualizations.market_performance_chart(prices, index_label=index_name),
        "market_performance",
    )
    _plotly(
        visualizations.market_returns_chart(prices, index_label=index_name),
        "market_returns",
    )

    st.caption(
        f"{summary['trading_days']} sesiones entre {_fmt_date(summary['start_date'])} y "
        f"{_fmt_date(summary['end_date'])}. Los rendimientos se calculan con precios de cierre "
        "ajustados; los días sin cotización no se interpolan."
    )
    with st.expander("Ver últimas sesiones"):
        table = prices.tail(10).copy()
        table = table.reset_index().rename(columns={"date": "Fecha", "index": "Fecha"})
        table["Fecha"] = pd.to_datetime(table["Fecha"]).dt.strftime("%d/%m/%Y")
        st.dataframe(table, hide_index=True, width="stretch")


def _render_comparison(merged: pd.DataFrame, analysis: dict[str, Any]) -> None:
    """Sección E: sentimiento vs. mercado."""
    st.markdown("### Sentimiento vs. mercado")
    st.markdown(
        '<div class="section-note">La comparación es descriptiva. Una coincidencia entre '
        "sentimiento y rendimiento no demuestra que las noticias causen el movimiento: "
        "el mercado también genera noticias y existen variables omitidas.</div>",
        unsafe_allow_html=True,
    )
    if merged is None or merged.empty:
        st.info("No hay sesiones con noticias y mercado para comparar.")
        return

    index_name = analysis.get("index_name") if isinstance(analysis, dict) else None
    index_label = index_name or "Índice"
    _plotly(
        visualizations.sentiment_vs_market_chart(merged, index_label=index_label),
        "comparison_dual_axis",
    )

    inner = analysis.get("analysis") or {}
    regression = inner.get("regression")
    _plotly(
        visualizations.scatter_sentiment_returns(merged, regression=regression, index_label=index_label),
        "comparison_scatter",
    )

    lags = inner.get("lags")
    if lags:
        lag_frame = pd.DataFrame(lags)
        _plotly(visualizations.lag_correlation_chart(lag_frame), "comparison_lags")
        st.caption(
            "Rezago 0 = misma sesión; rezago k > 0 = sentimiento de hace k sesiones "
            "frente al rendimiento de hoy. Los resultados con pocas observaciones son frágiles."
        )


def _render_statistics(analysis: dict[str, Any], merged: pd.DataFrame) -> None:
    """Sección F: análisis estadístico e interpretación."""
    st.markdown("### Análisis estadístico")
    if not analysis or analysis.get("error"):
        message = (analysis or {}).get("error", "No hay resultados estadísticos.")
        st.markdown(
            f'<div class="warning-box"><b>No se generan resultados estadísticos.</b><br>'
            f"{html.escape(str(message))}<br><br>"
            "Se prefiere no mostrar correlaciones cuando la muestra es demasiado pequeña: "
            "un coeficiente calculado con pocos días sería engañoso.</div>",
            unsafe_allow_html=True,
        )
        return

    inner = analysis.get("analysis") or {}
    pearson = inner.get("pearson") or {}
    spearman = inner.get("spearman") or {}
    regression = inner.get("regression") or {}
    n_obs = analysis.get("n_observations")
    n_obs = int(n_obs) if isinstance(n_obs, (int, float)) and np.isfinite(n_obs) else len(merged)

    columns = st.columns(4)
    with columns[0]:
        st.metric(
            "Pearson",
            _fmt_signed(pearson.get("coefficient"), 3),
            f"p = {_fmt_number(pearson.get('p_value'), 4)}" if pearson else None,
            delta_color="off",
            help="Correlación lineal entre sentimiento diario y rendimiento diario.",
        )
    with columns[1]:
        st.metric(
            "Spearman",
            _fmt_signed(spearman.get("coefficient"), 3),
            f"p = {_fmt_number(spearman.get('p_value'), 4)}" if spearman else None,
            delta_color="off",
            help="Correlación de rangos; más robusta ante valores atípicos.",
        )
    with columns[2]:
        st.metric(
            "R² de la regresión",
            _fmt_number(regression.get("r_squared"), 3),
            "poder explicativo",
            delta_color="off",
            help="Proporción de la variación del rendimiento asociada linealmente al sentimiento.",
        )
    with columns[3]:
        st.metric(
            "Observaciones",
            f"{n_obs}",
            "sesiones con noticias",
            delta_color="off",
            help="Cada observación es una sesión bursátil con al menos una noticia.",
        )

    if regression:
        regression_table = pd.DataFrame(
            [
                ["Pendiente (β)", _fmt_signed(regression.get("slope"), 3), _fmt_number(regression.get("std_error_slope"), 3), _fmt_number(regression.get("p_value_slope"), 4), f"[{_fmt_number(regression.get('conf_int_low'), 3)}, {_fmt_number(regression.get('conf_int_high'), 3)}]"],
                ["Intercepto (α)", _fmt_signed(regression.get("intercept"), 3), "—", "—", "—"],
                ["R²", _fmt_number(regression.get("r_squared"), 3), "—", "—", "—"],
            ],
            columns=["Parámetro", "Estimación", "Error estándar", "Valor p", "IC 95 %"],
        )
        st.dataframe(regression_table, hide_index=True, width="stretch")
        st.caption(
            "Regresión MCO: rendimiento_t = α + β · sentimiento_t + ε_t. "
            "El error estándar es Newey-West (HAC) para heterocedasticidad y autocorrelación."
        )

    interpretation = analysis.get("interpretation")
    if interpretation:
        st.markdown(
            f'<div class="info-box"><b>Interpretación económica prudente.</b><br>{html.escape(str(interpretation))}</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="warning-box"><b>Advertencia de causalidad.</b> '
        "Una correlación estadísticamente significativa no implica causalidad. "
        "Aquí pueden operar variables omitidas (tasas, petróleo, tipo de cambio, riesgo global), "
        "simultaneidad, causalidad inversa (el mercado genera noticias), diferencias horarias "
        "y un número reducido de titulares por día. El diseño es exploratorio, no causal.</div>",
        unsafe_allow_html=True,
    )

    lags = inner.get("lags") or []
    if lags:
        lag_frame = pd.DataFrame(lags)
        lag_frame["Correlación"] = lag_frame["correlation"].map(lambda value: _fmt_signed(value, 3))
        lag_frame["p-valor"] = lag_frame["p_value"].map(lambda value: _fmt_number(value, 4))
        lag_frame["n"] = lag_frame["n_observations"]
        lag_frame["Significativa"] = lag_frame["significant"].map({True: "Sí", False: "No"})
        lag_frame = lag_frame.rename(columns={"lag": "Rezago (sesiones)"})
        st.dataframe(
            lag_frame[["Rezago (sesiones)", "Correlación", "p-valor", "n", "Significativa"]],
            hide_index=True,
            width="stretch",
        )
        st.caption("Rezago k: sentimiento de t−k frente al rendimiento de t.")


def _render_methodology(result: pipeline.PipelineResult) -> None:
    """Sección G: metodología y limitaciones."""
    st.markdown("### Metodología")
    meta = result.meta or {}
    st.markdown(
        f"""
        <div class="info-box">
          <b>Resumen del pipeline.</b> Se descargan los RSS de Expansión México,
          se limpian y deduplican los titulares, se clasifican con un modelo de
          lenguaje y se agregan por sesión bursátil. Después se unen con los
          rendimientos diarios obtenidos con <code>yfinance</code> y se estiman
          correlaciones y una regresión simple.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("1. Fuente de las noticias", expanded=True):
        st.markdown(
            """
            - Fuente obligatoria: **Expansión México**.
            - Endpoints RSS verificados (responden `200` con XML):
              `https://expansion.mx/rss/mercados`, `https://expansion.mx/rss/economia`
              y `https://expansion.mx/rss/negocios`.
            - Las rutas alternativas `/economia/rss` o `/mercados/rss` respondieron
              `404`; no se usan. El feed general `https://expansion.mx/rss` también
              funciona, pero mezcla tecnología, carrera y piezas patrocinadas.
            - Se analizan **titulares y descripciones disponibles en el RSS**, no el
              cuerpo completo de las notas. Se respetan las condiciones de acceso:
              el proyecto no evade paywalls ni controles.
            - Las entradas con categorías publicitarias (`Bespoke ad`) se excluyen.
            - Para cambiar el feed sin editar código: define `EXPANSION_RSS_URL`.
            """
        )
        st.code(
            "https://expansion.mx/rss/mercados\n"
            "https://expansion.mx/rss/economia\n"
            "https://expansion.mx/rss/negocios",
            language="text",
        )

    with st.expander("2. Modelo de sentimiento", expanded=True):
        st.markdown(
            """
            **FinBERT (`ProsusAI/finbert`) no es la opción por defecto.** Fue entrenado
            con textos financieros en **inglés**; aplicarlo a titulares en español
            introduce un problema de compatibilidad lingüística (vocabulario y
            tokenización). Por eso el modelo recomendado es
            **`bardsai/finance-sentiment-es-base`**, un BERT financiero en español
            basado en BETO. FinBERT queda disponible para analizar titulares en inglés.

            Cada titular se clasifica en `positive`, `negative` o `neutral`. Se
            conservan `p_positive`, `p_negative`, `p_neutral` y la confianza (la
            probabilidad de la clase ganadora). El texto que se pasa al modelo es
            el titular más una parte corta de la descripción.

            Si `transformers`/`torch` no están instalados o el modelo no se puede
            descargar, el backend `auto` utiliza un **clasificador léxico** de
            respaldo, transparente y sin internet. Ese respaldo no equivale a un
            Transformer y se identifica en los metadatos.
            """
        )
        st.caption(
            f"Modelo solicitado: `{meta.get('model_name', '—')}` · "
            f"backend efectivo: `{meta.get('backend', '—')}`"
        )
        if meta.get("fallback_reason"):
            st.warning(f"Respaldo activado: {meta['fallback_reason']}")

    with st.expander("3. Indicador diario de sentimiento"):
        st.markdown(
            r"""
            Para cada sesión \(t\):

            \[
            \text{Sentimiento}_t =
            \frac{\text{noticias positivas}_t - \text{noticias negativas}_t}
                 {\text{total de noticias clasificadas}_t}
            \]

            El indicador está acotado entre \(-1\) y \(+1\). También se reportan el
            número de noticias, los porcentajes por categoría, el tono medio y la
            confianza media. Las noticias con confianza inferior al umbral elegido
            en la barra lateral se excluyen antes de agregar.
            """
        )

    with st.expander("4. Rendimiento del índice"):
        st.markdown(
            r"""
            Se usa exclusivamente `yfinance` con precios de cierre ajustados:

            \[
            R_t = \left(\frac{C_t}{C_{t-1}} - 1\right) \times 100
            \]

            Se descartan los días sin cotización, no se interpolan precios y se
            elimina la vela del día en curso si el mercado todavía no ha cerrado.
            Si `yfinance` no devuelve datos, el programa muestra un error controlado;
            no inventa cotizaciones.
            """
        )

    with st.expander("5. Alineación temporal"):
        st.markdown(
            """
            - Las fechas del RSS vienen en UTC y se convierten a hora de Ciudad de México.
            - Una noticia publicada antes del cierre (15:00 CDMX) se asocia a la sesión de ese día.
            - Una noticia publicada después del cierre o en fin de semana se asocia a la
              siguiente sesión bursátil disponible.
            - Los festivos se resuelven contra las fechas que realmente tienen cotización.
            - Las noticias anteriores a la primera sesión o posteriores a la última quedan
              fuera del análisis (no se les asigna una fecha artificial).
            """
        )

    with st.expander("6. Estadística"):
        st.markdown(
            """
            - **Pearson**: asociación lineal entre sentimiento y rendimiento.
            - **Spearman**: asociación monótona basada en rangos, más robusta ante outliers.
            - **Regresión MCO**: `rendimiento_t = α + β · sentimiento_t + ε_t`, con errores
              estándar Newey-West (HAC) para heterocedasticidad y autocorrelación.
            - **Rezagos**: correlación del sentimiento de `t−k` con el rendimiento de `t`.
            - Si hay menos de 10 sesiones con noticias, no se calculan correlaciones; se
              muestra un aviso en lugar de un resultado engañoso.
            """
        )

    with st.expander("7. Limitaciones y advertencias", expanded=True):
        st.markdown(
            """
            - **Ventana corta del RSS**: Expansión México publica solo las notas más
              recientes en cada feed. La primera ejecución puede cubrir pocas semanas;
              el histórico local crece con cada actualización.
            - **Pocas noticias por día**: el índice diario es discreto y puede saltar de
              -1 a +1 con una sola nota. La media móvil ayuda a leerlo, pero no crea datos.
            - **Errores de clasificación**: ironía, negaciones, titulares ambiguos,
              lenguaje figurado y contexto económico pueden confundir al modelo.
            - **Causalidad**: la correlación no prueba causalidad. Hay variables omitidas,
              simultaneidad y causalidad inversa.
            - **Horarios**: las noticias posteriores al cierre se desplazan a la siguiente
              sesión; el momento exacto de incorporación al precio no se observa.
            - **yfinance** no es una fuente oficial y puede fallar, retrasarse o cambiar
              de formato. El proyecto guarda caché local y muestra errores controlados.
            - **Cobertura**: no todas las sesiones tienen noticias; la muestra efectiva es
              menor que el periodo descargado.
            """
        )

    with st.expander("8. Reproducibilidad"):
        st.code(
            "python -m venv venv\n"
            ".\\venv\\Scripts\\Activate.ps1\n"
            "pip install -r requirements.txt\n"
            "streamlit run app.py\n\n"
            "# Pipeline completo sin interfaz\n"
            "python -m src.pipeline --index \"IPC México\" --days 120 --backend auto\n\n"
            "# Pruebas\n"
            "python -m pytest tests -q",
            language="powershell",
        )
        st.markdown(
            "Los resultados se guardan en `data/raw/`, `data/processed/` y `data/cache/`. "
            "Esos archivos no se versionan en Git; se regeneran al ejecutar el proyecto."
        )


# ---------------------------------------------------------------------------
# Flujo principal
# ---------------------------------------------------------------------------
def main() -> None:
    """Punto de entrada del dashboard."""
    if "params" not in st.session_state:
        st.session_state.params = _initial_params()
    _ensure_initial_result()

    result = st.session_state.get("result")
    if result is None or result.news is None or result.news.empty:
        st.error(
            "No hay datos disponibles. Comprueba tu conexión a internet y pulsa "
            "**Actualizar datos** en la barra lateral, o ejecuta `python -m src.pipeline` "
            "desde la terminal."
        )
        st.stop()

    params, min_confidence, date_range = _render_sidebar(result)
    result = st.session_state.get("result") or result
    start_date, end_date = _apply_date_filter(result.news, date_range)
    news, daily, merged, analysis = _recompute_view(
        result, start_date, end_date, min_confidence
    )

    _render_hero(result, news, st.session_state.get("origin", "rss"))
    if st.session_state.get("origin") == "guardado":
        st.info(
            "Se está mostrando la última copia guardada en `data/processed`. "
            "Pulsa **Actualizar datos** para descargar noticias y cotizaciones nuevas."
        )

    if news.empty:
        st.warning(
            "Los filtros actuales no dejan noticias. Amplía el rango de fechas o "
            "reduce la confianza mínima en la barra lateral."
        )
        st.stop()

    tabs = st.tabs(
        [
            "📊 Resumen",
            "📰 Noticias",
            "📈 Sentimiento",
            "🏦 Mercado",
            "🔀 Sentimiento vs. mercado",
            "🧮 Estadística",
            "📚 Metodología",
        ]
    )
    with tabs[0]:
        _render_summary(result, news, daily, analysis)
    with tabs[1]:
        _render_news(news)
    with tabs[2]:
        _render_sentiment_evolution(daily, news)
    with tabs[3]:
        _render_market(result)
    with tabs[4]:
        _render_comparison(merged, {**analysis, "index_name": result.meta.get("index_name")})
    with tabs[5]:
        _render_statistics(analysis, merged)
    with tabs[6]:
        _render_methodology(result)

    st.divider()
    st.caption(
        "Financial News Sentiment Monitor · Proyecto académico de análisis económico-financiero. "
        "No constituye asesoría de inversión. Las clasificaciones automáticas pueden contener errores."
    )


if __name__ == "__main__":
    main()
