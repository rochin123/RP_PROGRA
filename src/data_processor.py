"""Procesamiento y unión de noticias con datos bursátiles.

Este módulo resuelve una de las partes más delicadas del proyecto: **asignar cada
noticia a una sesión de mercado**.

Decisiones metodológicas (explicadas también en el README):

1. Las fechas del RSS vienen en UTC. Se convierten a hora del centro de México
   (``America/Mexico_City``), que es la zona de la BMV.
2. Una noticia publicada **antes del cierre** (15:00 hora local) se asocia al
   rendimiento de ese mismo día.
3. Una noticia publicada **después del cierre**, o en fin de semana, se asocia
   al siguiente día hábil. La idea es que el mercado solo puede reaccionar
   cuando vuelve a abrir.
4. Los días festivos no se modelan con un calendario completo: como la unión
   final se hace contra las fechas que realmente tienen cotización, cualquier
   noticia asignada a un festivo se desplaza a la siguiente sesión disponible
   con ``align_to_trading_days``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings
from src.utils import get_logger

logger = get_logger(__name__)

DAILY_SENTIMENT_COLUMNS: list[str] = [
    "date",
    "n_news",
    "n_positive",
    "n_negative",
    "n_neutral",
    "sentiment_index",
    "pct_positive",
    "pct_negative",
    "pct_neutral",
    "mean_sentiment_score",
    "mean_prob_positive",
    "mean_prob_negative",
    "mean_confidence",
]


class DataProcessingError(RuntimeError):
    """Error controlado al procesar o unir los datos."""


# ---------------------------------------------------------------------------
# Fechas
# ---------------------------------------------------------------------------
def to_local_time(timestamps: pd.Series) -> pd.Series:
    """Convierte una serie de fechas UTC a hora local de México."""
    utc = pd.to_datetime(timestamps, utc=True, errors="coerce")
    return utc.dt.tz_convert(settings.TIMEZONE_MEXICO)


def assign_provisional_trading_date(
    published_local: pd.Series,
    cutoff_hour: int = settings.MARKET_CLOSE_HOUR_LOCAL,
    trading_weekdays: tuple[int, ...] = settings.TRADING_WEEKDAYS,
) -> pd.Series:
    """Asigna una fecha de sesión provisional a cada noticia.

    Reglas:
        * antes del cierre y en día hábil -> ese mismo día;
        * después del cierre -> siguiente día hábil;
        * sábado o domingo -> siguiente día hábil.

    El resultado es la fecha *teórica*; luego ``align_to_trading_days`` la ajusta
    a una sesión que realmente exista en los datos de mercado.
    """
    local = pd.to_datetime(published_local, errors="coerce")
    if local.dt.tz is None:
        local = local.dt.tz_localize(settings.TIMEZONE_MEXICO)

    day = local.dt.normalize().dt.tz_localize(None)
    after_close = local.dt.hour >= cutoff_hour
    candidate = day + pd.to_timedelta(after_close.astype(int), unit="D")

    # Si cae en un día no hábil, se avanza hasta el siguiente día hábil.
    weekday = candidate.dt.day_of_week
    valid = weekday.isin(trading_weekdays)
    shift = pd.Series(0, index=candidate.index, dtype="int64")
    remaining = candidate.copy()

    # A lo sumo 7 iteraciones (una semana); evita bucles infinitos.
    for _ in range(7):
        pending = ~valid
        if not pending.any():
            break
        remaining = remaining.where(~pending, remaining + pd.Timedelta(days=1))
        shift = shift.where(~pending, shift + 1)
        weekday = remaining.dt.day_of_week
        valid = weekday.isin(trading_weekdays)

    return remaining


def align_to_trading_days(
    dates: pd.Series,
    trading_days: pd.DatetimeIndex | pd.Series,
) -> pd.Series:
    """Desplaza fechas teóricas a la siguiente sesión real del mercado.

    Args:
        dates: fechas provisionales (sin zona horaria).
        trading_days: fechas con cotización real (índice del DataFrame de precios).

    Returns:
        Serie de fechas alineadas. Las noticias posteriores a la última sesión
        disponible quedan como ``NaT`` (aún no hay rendimiento que comparar).
    """
    if dates is None or len(dates) == 0:
        return pd.Series(dtype="datetime64[ns]")

    trading = pd.DatetimeIndex(pd.to_datetime(trading_days)).normalize().unique().sort_values()
    if len(trading) == 0:
        raise DataProcessingError("No hay días de cotización para alinear las noticias.")

    requested = pd.DatetimeIndex(pd.to_datetime(dates, errors="coerce")).normalize()
    positions = trading.searchsorted(requested, side="left")
    positions = np.clip(positions, 0, len(trading) - 1)
    aligned = pd.Series(trading[positions], index=dates.index)

    # Una noticia anterior a la primera sesión o posterior a la última no tiene
    # un rendimiento comparable dentro de la muestra. Se marca como NaT en vez
    # de asignarle artificialmente la primera/última sesión.
    before_first = requested < trading[0]
    after_last = requested > trading[-1]
    outside = before_first | after_last | requested.isna()
    aligned = aligned.where(~outside, pd.NaT)
    return aligned


def prepare_news_dataset(
    news: pd.DataFrame,
    prices: pd.DataFrame | None = None,
    cutoff_hour: int = settings.MARKET_CLOSE_HOUR_LOCAL,
) -> pd.DataFrame:
    """Añade ``published_local`` y ``trading_date`` al DataFrame de noticias.

    Si se proporciona ``prices``, la fecha se alinea con las sesiones reales del
    índice; si no, se queda con la fecha provisional.
    """
    if news is None or news.empty:
        base_columns = list(news.columns) if news is not None else []
        return pd.DataFrame(
            columns=list(dict.fromkeys(base_columns + ["published_local", "trading_date"]))
        )

    df = news.copy()
    if "published_utc" not in df.columns:
        raise DataProcessingError("El DataFrame de noticias necesita la columna 'published_utc'.")

    df["published_utc"] = pd.to_datetime(df["published_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["published_utc"])
    if "date_missing" not in df.columns:
        df["date_missing"] = False
    df["date_missing"] = df["date_missing"].fillna(False).astype(bool)

    df["published_local"] = to_local_time(df["published_utc"])
    provisional = assign_provisional_trading_date(df["published_local"], cutoff_hour=cutoff_hour)

    # Las noticias sin fecha publicada no se pueden asignar a una sesión: su
    # fecha de respaldo es el momento de recolección, no la publicación real.
    provisional = provisional.where(~df["date_missing"], pd.NaT)

    if prices is not None and not prices.empty:
        df["trading_date"] = align_to_trading_days(provisional, prices.index)
    else:
        df["trading_date"] = provisional.values

    return df


# ---------------------------------------------------------------------------
# Indicador diario de sentimiento
# ---------------------------------------------------------------------------
def compute_daily_sentiment(news_scored: pd.DataFrame) -> pd.DataFrame:
    """Calcula el indicador diario de sentimiento.

    Fórmula pedida en el proyecto::

        Sentimiento(t) = (noticias positivas - noticias negativas) / total

    El resultado está acotado entre -1 y +1:
        * +1 -> todas las noticias del día fueron positivas;
        * -1 -> todas fueron negativas;
        *  0 -> misma cantidad de positivas y negativas (o todas neutrales).

    Returns:
        DataFrame con una fila por fecha de sesión y columnas de conteos,
        indicador y probabilidades medias.
    """
    if news_scored is None or news_scored.empty:
        return pd.DataFrame(columns=DAILY_SENTIMENT_COLUMNS)
    if "sentiment_label" not in news_scored.columns:
        raise DataProcessingError("Las noticias no tienen la columna 'sentiment_label'.")

    df = news_scored.dropna(subset=["trading_date"]).copy()
    if df.empty:
        return pd.DataFrame(columns=DAILY_SENTIMENT_COLUMNS)

    # Si el usuario construyó el DataFrame a mano (por ejemplo en un notebook),
    # puede faltar alguna columna derivada. Se calcula sin inventar datos.
    if "sentiment_score" not in df.columns:
        if {"p_positive", "p_negative"}.issubset(df.columns):
            df["sentiment_score"] = df["p_positive"] - df["p_negative"]
        else:
            df["sentiment_score"] = 0.0
    if "sentiment_confidence" not in df.columns:
        df["sentiment_confidence"] = 1.0
    if "p_positive" not in df.columns:
        df["p_positive"] = 0.0
    if "p_negative" not in df.columns:
        df["p_negative"] = 0.0

    df["is_positive"] = (df["sentiment_label"] == "positive").astype(int)
    df["is_negative"] = (df["sentiment_label"] == "negative").astype(int)
    df["is_neutral"] = (df["sentiment_label"] == "neutral").astype(int)

    grouped = df.groupby("trading_date", as_index=False).agg(
        n_news=("title", "count"),
        n_positive=("is_positive", "sum"),
        n_negative=("is_negative", "sum"),
        n_neutral=("is_neutral", "sum"),
        mean_sentiment_score=("sentiment_score", "mean"),
        mean_prob_positive=("p_positive", "mean"),
        mean_prob_negative=("p_negative", "mean"),
        mean_confidence=("sentiment_confidence", "mean"),
    )

    grouped = grouped.rename(columns={"trading_date": "date"})
    grouped["sentiment_index"] = (
        (grouped["n_positive"] - grouped["n_negative"]) / grouped["n_news"].replace(0, np.nan)
    ).clip(-1.0, 1.0)

    # Porcentajes en escala 0-100 para que sean directamente legibles.
    grouped["pct_positive"] = grouped["n_positive"] / grouped["n_news"] * 100.0
    grouped["pct_negative"] = grouped["n_negative"] / grouped["n_news"] * 100.0
    grouped["pct_neutral"] = grouped["n_neutral"] / grouped["n_news"] * 100.0

    return grouped[DAILY_SENTIMENT_COLUMNS].sort_values("date").reset_index(drop=True)


def sentiment_distribution(news_scored: pd.DataFrame) -> pd.DataFrame:
    """Cuenta noticias por etiqueta de sentimiento (para gráficas de pastel)."""
    if news_scored is None or news_scored.empty or "sentiment_label" not in news_scored.columns:
        return pd.DataFrame(columns=["sentiment_label", "sentiment_label_es", "n_news", "share"])
    counts = (
        news_scored["sentiment_label"]
        .value_counts()
        .rename_axis("sentiment_label")
        .reset_index(name="n_news")
    )
    counts["sentiment_label_es"] = counts["sentiment_label"].map(settings.SENTIMENT_LABELS_ES)
    counts["share"] = counts["n_news"] / counts["n_news"].sum()
    return counts


# ---------------------------------------------------------------------------
# Unión sentimiento-mercado
# ---------------------------------------------------------------------------
def merge_sentiment_market(
    daily_sentiment: pd.DataFrame,
    prices: pd.DataFrame,
    fill_missing: bool = False,
    max_fill_days: int = 1,
) -> pd.DataFrame:
    """Une el sentimiento diario con los rendimientos del índice.

    Args:
        daily_sentiment: salida de ``compute_daily_sentiment``.
        prices: DataFrame de precios con rendimientos (``compute_daily_returns``).
        fill_missing: si es ``True``, se reconstruyen todos los días de
            cotización y se arrastra el último sentimiento hasta
            ``max_fill_days`` sesiones. Por defecto ``False``: se comparan solo
            los días con noticias, que es lo metodológicamente más limpio.
        max_fill_days: límite de arrastre cuando ``fill_missing=True``.

    Returns:
        DataFrame con ``date``, columnas de sentimiento, ``close`` y
        ``return_pct``.
    """
    if prices is None or prices.empty:
        raise DataProcessingError("No hay datos de mercado para unir.")
    if "return_pct" not in prices.columns:
        from src.market_data import compute_daily_returns

        prices = compute_daily_returns(prices)

    market = prices.copy().sort_index()
    market.index = pd.to_datetime(market.index)
    if getattr(market.index, "tz", None) is not None:
        market.index = market.index.tz_localize(None)
    market.index = market.index.normalize()
    market = market[~market.index.duplicated(keep="last")]

    if daily_sentiment is None or daily_sentiment.empty:
        return pd.DataFrame(
            columns=["date", "sentiment_index", "n_news", "close", "return_pct"]
        )

    sentiment = daily_sentiment.copy()
    sentiment["date"] = pd.to_datetime(sentiment["date"]).dt.normalize()
    sentiment = sentiment.set_index("date").sort_index()

    if fill_missing:
        combined = market[["close", "return_pct"]].join(sentiment, how="left")
        sentiment_columns = [c for c in sentiment.columns]
        combined[sentiment_columns] = combined[sentiment_columns].ffill(limit=max_fill_days)
        combined = combined.dropna(subset=["sentiment_index"])
    else:
        # Solo sesiones con noticias: intersección exacta.
        combined = market[["close", "return_pct"]].join(sentiment, how="inner")

    combined = combined.reset_index()
    first_column = combined.columns[0]
    combined = combined.rename(columns={first_column: "date"})
    combined["date"] = pd.to_datetime(combined["date"])
    return combined.sort_values("date").reset_index(drop=True)


def build_analysis_dataset(
    news_scored: pd.DataFrame,
    prices: pd.DataFrame,
    fill_missing: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Construye las tres tablas del análisis en un solo paso.

    Returns:
        ``(noticias_con_fecha, sentimiento_diario, dataset_unido)``.
    """
    news_dated = prepare_news_dataset(news_scored, prices)
    daily = compute_daily_sentiment(news_dated)
    merged = merge_sentiment_market(daily, prices, fill_missing=fill_missing)
    return news_dated, daily, merged


# ---------------------------------------------------------------------------
# Utilidades de filtrado y cobertura
# ---------------------------------------------------------------------------
def filter_by_date_range(
    df: pd.DataFrame,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    date_column: str = "date",
) -> pd.DataFrame:
    """Filtra un DataFrame por rango de fechas (inclusive en ambos extremos)."""
    if df is None or df.empty or date_column not in df.columns:
        return df
    result = df.copy()
    dates = pd.to_datetime(result[date_column], errors="coerce")
    # Se elimina la zona horaria si existe para comparar contra fechas locales
    # sin provocar el error "Cannot compare tz-naive and tz-aware". También se
    # normaliza a medianoche para que el rango incluya el día completo.
    if isinstance(dates, pd.Series):
        if dates.dt.tz is not None:
            dates = dates.dt.tz_localize(None)
        dates = dates.dt.normalize()
    start_ts = pd.Timestamp(start).normalize() if start is not None else None
    end_ts = pd.Timestamp(end).normalize() if end is not None else None
    if start_ts is not None:
        result = result[dates >= start_ts]
        dates = dates.loc[result.index]
    if end_ts is not None:
        result = result[dates <= end_ts]
    return result.reset_index(drop=True)


def coverage_report(
    news_scored: pd.DataFrame,
    daily_sentiment: pd.DataFrame,
    prices: pd.DataFrame,
) -> dict[str, object]:
    """Resume la cobertura temporal y el tamaño de cada tabla.

    Sirve para que el dashboard pueda advertir cuando hay pocas observaciones.
    """
    news_dates = pd.Series(dtype="datetime64[ns, UTC]")
    if news_scored is not None and "published_utc" in news_scored.columns:
        news_dates = pd.to_datetime(news_scored["published_utc"], utc=True, errors="coerce")
    valid_news_dates = news_dates.dropna()

    report: dict[str, object] = {
        "n_news": int(len(news_scored)) if news_scored is not None else 0,
        "n_days_with_news": int(len(daily_sentiment)) if daily_sentiment is not None else 0,
        "n_trading_days": int(len(prices)) if prices is not None else 0,
        "news_start": valid_news_dates.min() if not valid_news_dates.empty else None,
        "news_end": valid_news_dates.max() if not valid_news_dates.empty else None,
        "market_start": pd.to_datetime(prices.index.min()) if prices is not None and len(prices) else None,
        "market_end": pd.to_datetime(prices.index.max()) if prices is not None and len(prices) else None,
    }

    if report["n_trading_days"] and report["n_days_with_news"]:
        report["news_coverage_pct"] = (
            report["n_days_with_news"] / report["n_trading_days"] * 100.0
        )
    else:
        report["news_coverage_pct"] = 0.0
    return report
