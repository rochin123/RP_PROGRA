"""Configuración central del proyecto.

Este módulo concentra las constantes que usan los demás módulos: rutas de
archivos, direcciones de los feeds RSS, tickers de los índices, modelos de
sentimiento y parámetros del análisis estadístico.

La idea es que el resto del código **no** tenga valores "mágicos" escritos a
mano: si mañana se quiere cambiar el índice bursátil o el modelo de lenguaje,
basta con editar este archivo o definir una variable de entorno.

Nota para quien está aprendiendo: este módulo solo usa la librería estándar de
Python (no importa pandas ni torch), lo que lo hace ligero y fácil de probar.
"""

from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# 1. RUTAS DEL PROYECTO
# ---------------------------------------------------------------------------
# BASE_DIR es la carpeta raíz del repositorio. Como este archivo vive en
# <raíz>/config/settings.py, subimos dos niveles con .parent.parent.
BASE_DIR: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = BASE_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
CACHE_DIR: Path = DATA_DIR / "cache"

# Archivos de datos que genera el proyecto.
RAW_NEWS_FILE: Path = RAW_DIR / "news_raw.csv"
PROCESSED_NEWS_FILE: Path = PROCESSED_DIR / "news_scored.csv"
DAILY_SENTIMENT_FILE: Path = PROCESSED_DIR / "daily_sentiment.csv"
MERGED_DATASET_FILE: Path = PROCESSED_DIR / "merged_sentiment_market.csv"
PROCESSED_PRICES_FILE: Path = PROCESSED_DIR / "market_prices.csv"
ANALYSIS_RESULTS_FILE: Path = PROCESSED_DIR / "analysis_results.json"
SENTIMENT_CACHE_FILE: Path = CACHE_DIR / "sentiment_cache.csv"

# Carpeta donde se guardan los precios históricos de cada índice.
MARKET_CACHE_DIR: Path = CACHE_DIR / "market"
YFINANCE_CACHE_DIR: Path = CACHE_DIR / "yfinance"


def price_cache_file(ticker: str) -> Path:
    """Devuelve la ruta del CSV de precios para un ticker.

    Ejemplo: ``^GSPC`` -> ``data/cache/market/prices_GSPC.csv``.
    Se limpian los caracteres que no son seguros para un nombre de archivo.
    """
    safe = "".join(ch if ch.isalnum() else "" for ch in ticker) or "index"
    return MARKET_CACHE_DIR / f"prices_{safe}.csv"


def ensure_directories() -> None:
    """Crea las carpetas de datos si no existen (idempotente)."""
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        CACHE_DIR,
        MARKET_CACHE_DIR,
        YFINANCE_CACHE_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. FUENTES DE NOTICIAS (verificadas el 2026-12-02)
# ---------------------------------------------------------------------------
# Endpoints RSS oficiales de Expansión México. Verificación realizada con una
# petición HTTP GET real: los tres respondieron 200 con XML válido.
#   * https://expansion.mx/rss/mercados  -> ~50 notas, ~54 días de historial
#   * https://expansion.mx/rss/economia  -> ~49 notas
#   * https://expansion.mx/rss/negocios  -> ~29 notas
#
# Las rutas /economia/rss, /mercados/rss y /negocios/rss respondieron 404, por
# lo que NO se incluyen: no se inventan URLs. El feed general
# (https://expansion.mx/rss) también funciona, pero mezcla tecnología, carrera
# y publicidad, así que se usan las secciones financieras.
#
# Para usar otro feed sin tocar el código, define la variable de entorno
# EXPANSION_RSS_URL con una sola URL. El dashboard siempre mostrará la fuente
# real en la sección de metodología.
RSS_FEEDS: dict[str, str] = {
    "Expansión México · Mercados": "https://expansion.mx/rss/mercados",
    "Expansión México · Economía": "https://expansion.mx/rss/economia",
    "Expansión México · Negocios": "https://expansion.mx/rss/negocios",
}

_CUSTOM_FEED_URL = os.getenv("EXPANSION_RSS_URL", "").strip()
if _CUSTOM_FEED_URL:
    RSS_FEEDS = {"Expansión México (feed personalizado)": _CUSTOM_FEED_URL}

# Categorías que no son noticias (por ejemplo, piezas patrocinadas del feed).
EXCLUDED_CATEGORIES: set[str] = {"Bespoke ad", "Publicidad", "Sponsored"}

# Encabezado de identificación usado al descargar el RSS. Es una buena práctica
# decirle al servidor quiénes somos y así evitar que nos bloqueen por parecer un
# bot anónimo.
HTTP_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "FinancialNewsSentimentMonitor/1.0 (proyecto academico)"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}

REQUEST_TIMEOUT_SECONDS: float = 30.0
MAX_ITEMS_PER_FEED: int = 120
MAX_HISTORY_ROWS: int = 20_000


# ---------------------------------------------------------------------------
# 3. ÍNDICES BURSÁTILES (yfinance)
# ---------------------------------------------------------------------------
MARKET_INDICES: dict[str, dict[str, str]] = {
    "S&P 500": {
        "ticker": "^GSPC",
        "region": "Estados Unidos",
        "currency": "USD",
        "description": "Índice de las 500 empresas más grandes de EE. UU.",
    },
    "IPC México": {
        "ticker": "^MXX",
        "region": "México",
        "currency": "MXN",
        "description": "Índice de Precios y Cotizaciones de la Bolsa Mexicana de Valores.",
    },
}

DEFAULT_INDEX: str = os.getenv("DEFAULT_INDEX", "IPC México")
if DEFAULT_INDEX not in MARKET_INDICES:
    DEFAULT_INDEX = "IPC México"

DEFAULT_LOOKBACK_DAYS: int = 120


# ---------------------------------------------------------------------------
# 4. ANÁLISIS DE SENTIMIENTO
# ---------------------------------------------------------------------------
# Expansión México publica en español. FinBERT (ProsusAI/finbert) fue entrenado
# con textos financieros EN INGLÉS, por lo que su uso directo sobre titulares en
# español no es metodológicamente correcto: el tokenizador WordPiece en inglés
# fragmenta mal el español y el modelo nunca vio ese vocabulario.
#
# Por eso el modelo por defecto es un BERT financiero en español
# (bardsai/finance-sentiment-es-base), entrenado a partir de BETO y ajustado
# para sentimiento financiero. Se verificó que existe en Hugging Face y que sus
# etiquetas son positive/neutral/negative.
PRIMARY_SENTIMENT_MODEL: str = os.getenv(
    "SENTIMENT_MODEL", "bardsai/finance-sentiment-es-base"
)

# Alternativas que el usuario puede seleccionar en el dashboard.
SENTIMENT_MODELS: dict[str, str] = {
    "BERT financiero en español (recomendado)": PRIMARY_SENTIMENT_MODEL,
    "FinBERT en inglés (solo titulares en inglés)": "ProsusAI/finbert",
    "BETO: sentimiento general en español": "finiteautomata/beto-sentiment-analysis",
    "RoBERTuito: sentimiento en español": "pysentimiento/robertuito-sentiment-analysis",
}

DEFAULT_SENTIMENT_MODEL: str = PRIMARY_SENTIMENT_MODEL

# Etiquetas canónicas que usa TODO el proyecto.
SENTIMENT_LABELS: tuple[str, str, str] = ("positive", "negative", "neutral")

# Etiquetas en español para mostrar en el dashboard y en los informes.
SENTIMENT_LABELS_ES: dict[str, str] = {
    "positive": "Positiva",
    "negative": "Negativa",
    "neutral": "Neutral",
}

# Parámetros de inferencia. 96 tokens es suficiente para un titular + resumen
# corto y mantiene el cálculo rápido en CPU.
SENTIMENT_MAX_LENGTH: int = 96
SENTIMENT_BATCH_SIZE: int = 16
SENTIMENT_DEVICE: str = "auto"  # "auto", "cpu" o "cuda"

# Cuántos caracteres de la descripción se añaden al titular al clasificar.
# Se limita para que el texto no se sature de contenido irrelevante.
SENTIMENT_DESCRIPTION_CHARS: int = 220

# Caché: si el modelo ya clasificó un titular idéntico, se reutiliza el resultado
# en lugar de volver a ejecutar la red neuronal.
SENTIMENT_CACHE_ENABLED: bool = True

# Opciones de backend:
#   "auto"        -> intenta transformers; si no está instalado o falla, usa léxico
#   "transformer" -> obliga a usar Hugging Face (lanza error si no está disponible)
#   "lexicon"     -> usa el clasificador léxico (sin internet, útil para pruebas)
DEFAULT_SENTIMENT_BACKEND: str = os.getenv("SENTIMENT_BACKEND", "auto")
if DEFAULT_SENTIMENT_BACKEND not in {"auto", "transformer", "lexicon"}:
    DEFAULT_SENTIMENT_BACKEND = "auto"


# ---------------------------------------------------------------------------
# 5. FECHAS, HORARIOS Y ALINEACIÓN CON EL MERCADO
# ---------------------------------------------------------------------------
TIMEZONE_UTC = ZoneInfo("UTC")
TIMEZONE_MEXICO = ZoneInfo("America/Mexico_City")

# Hora local (CDMX) a partir de la cual una noticia se considera publicada
# "después del cierre". La BMV cierra a las 15:00 hora del centro de México y
# Wall Street a las 16:00 ET (15:00 CDMX en horario de invierno). Usamos 15:00
# como corte conservador y documentado.
MARKET_CLOSE_HOUR_LOCAL: int = 15

# Margen de seguridad (minutos) después del cierre antes de aceptar la vela del
# día como definitiva. Evita usar precios intradía si el proveedor tarda en
# actualizar el cierre.
MARKET_CLOSE_BUFFER_MINUTES: int = 20

# Si una noticia se publica después del cierre, su efecto se mide con el
# rendimiento del siguiente día hábil.
SHIFT_NEWS_AFTER_CLOSE: bool = True

# Días de la semana en que opera el mercado (0 = lunes, 4 = viernes).
TRADING_WEEKDAYS: tuple[int, ...] = (0, 1, 2, 3, 4)

# Si el mercado aún no ha cerrado, yfinance puede devolver una vela parcial del
# día en curso. Se descarta para no comparar noticias con un precio incompleto.
DROP_INCOMPLETE_SESSION: bool = True


# ---------------------------------------------------------------------------
# 6. ANÁLISIS ECONÓMICO
# ---------------------------------------------------------------------------
# Mínimo de observaciones para calcular correlaciones/regresiones con sentido.
MIN_OBSERVATIONS: int = 10

# Número máximo de rezagos a explorar (t-1, t-2, ...).
MAX_LAG_DAYS: int = 5

# Mínimo de observaciones para que un rezago se reporte como válido.
MIN_OBSERVATIONS_LAG: int = 8

# Nivel de significancia para marcar resultados como estadísticamente
# significativos. Es una convención, no una verdad absoluta.
ALPHA: float = 0.05


# ---------------------------------------------------------------------------
# 7. CACHÉ Y RENDIMIENTO
# ---------------------------------------------------------------------------
# Tiempo (en horas) durante el cual se considera "fresca" una descarga.
# Pasado ese tiempo, el dashboard vuelve a consultar la fuente.
def _env_float(name: str, default: float) -> float:
    """Lee una variable de entorno numérica sin romperse si es inválida."""
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return float(default)


NEWS_CACHE_TTL_HOURS: float = _env_float("NEWS_CACHE_TTL_HOURS", 2.0)
MARKET_CACHE_TTL_HOURS: float = _env_float("MARKET_CACHE_TTL_HOURS", 6.0)

# Número máximo de noticias a clasificar en una sola actualización.
MAX_NEWS_TO_SCORE: int = 400


# ---------------------------------------------------------------------------
# 8. PALETA DE COLORES PARA LAS GRÁFICAS (tema oscuro)
# ---------------------------------------------------------------------------
COLORS: dict[str, str] = {
    "positive": "#22c55e",   # verde
    "negative": "#ef4444",   # rojo
    "neutral": "#94a3b8",    # gris azulado
    "sentiment": "#38bdf8",  # azul claro
    "market": "#fbbf24",     # ámbar
    "grid": "#243244",
    "text": "#e5edf8",
    "muted": "#94a3b8",
    "card": "#111c2e",
}

PLOTLY_TEMPLATE: str = "plotly_dark"


def model_display_name(model_id: str) -> str:
    """Devuelve un nombre legible para un identificador de Hugging Face."""
    for label, identifier in SENTIMENT_MODELS.items():
        if identifier == model_id:
            return label
    return model_id


def index_label_from_ticker(ticker: str) -> str:
    """Traduce un ticker (``^GSPC``) a su nombre legible (``S&P 500``)."""
    for label, info in MARKET_INDICES.items():
        if info["ticker"] == ticker:
            return label
    return ticker
