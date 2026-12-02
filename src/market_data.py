"""Datos de mercado con yfinance.

Este módulo encapsula la descarga de precios de índices bursátiles y el cálculo
de rendimientos. Incluye una caché en CSV para no descargar lo mismo cada vez
que se abre el dashboard.

Índices soportados por defecto (definidos en ``config/settings.py``):
    * S&P 500  -> ``^GSPC``
    * IPC México -> ``^MXX``

Nota metodológica: yfinance es una librería no oficial que lee datos públicos de
Yahoo Finance. Puede fallar, retrasarse o cambiar su formato. Por eso todas las
descargas tienen manejo de errores y caché local.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config import settings
from src.utils import file_age_hours, get_logger, load_csv, save_csv

logger = get_logger(__name__)


class MarketDataError(RuntimeError):
    """Error controlado al descargar o interpretar datos de mercado."""


# ---------------------------------------------------------------------------
# Descarga
# ---------------------------------------------------------------------------
def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza las columnas que yfinance devuelve.

    yfinance puede devolver columnas simples (``Close``) o un MultiIndex
    (``('Close', '^GSPC')``) según la versión y el número de tickers. Aquí se
    reduce todo a nombres en minúsculas.
    """
    result = df.copy()
    if isinstance(result.columns, pd.MultiIndex):
        # Nos quedamos con el primer nivel (Open, High, Low, Close, Volume).
        result.columns = [str(column[0]) for column in result.columns]
    result.columns = [str(column).strip().lower().replace(" ", "_") for column in result.columns]
    return result


def _configure_yfinance_cache() -> None:
    """Redirige la caché interna de yfinance a ``data/cache/yfinance``.

    yfinance intenta escribir en la carpeta del usuario; en entornos restringidos
    eso genera avisos innecesarios. Si la función no existe en la versión
    instalada, se ignora sin romper la descarga.
    """
    try:
        import yfinance as yf

        settings.YFINANCE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        setter = getattr(yf, "set_tz_cache_location", None)
        if callable(setter):
            setter(str(settings.YFINANCE_CACHE_DIR))
    except Exception:  # pragma: no cover - depende de la versión de yfinance
        logger.debug("No se pudo configurar la caché interna de yfinance.")


def _drop_incomplete_last_session(prices: pd.DataFrame) -> pd.DataFrame:
    """Descarta la vela del día en curso si el mercado todavía no ha cerrado.

    yfinance puede devolver un precio intradía como si fuera el cierre. Comparar
    ese dato parcial con noticias del mismo día produciría un rendimiento
    engañoso, así que se elimina hasta que el mercado cierre.
    """
    if prices is None or prices.empty:
        return prices
    now = datetime.now(tz=settings.TIMEZONE_MEXICO)
    last_day = pd.Timestamp(prices.index.max()).date()
    if last_day != now.date():
        return prices
    close_hour = now.replace(
        hour=settings.MARKET_CLOSE_HOUR_LOCAL,
        minute=settings.MARKET_CLOSE_BUFFER_MINUTES,
        second=0,
        microsecond=0,
    )
    if now < close_hour:
        logger.info("Se descarta la sesión incompleta de %s (mercado aún abierto).", last_day)
        return prices.iloc[:-1]
    return prices


def download_prices(
    ticker: str,
    start: str | date | datetime,
    end: str | date | datetime | None = None,
    interval: str = "1d",
    drop_incomplete_session: bool = settings.DROP_INCOMPLETE_SESSION,
) -> pd.DataFrame:
    """Descarga precios históricos diarios de un ticker con yfinance.

    Args:
        ticker: símbolo de Yahoo Finance (``^GSPC``, ``^MXX``).
        start: fecha inicial (incluida).
        end: fecha final (excluida por yfinance; se suma un día para incluirla).
        interval: intervalo de las velas; ``1d`` para datos diarios.
        drop_incomplete_session: descarta la vela del día si el mercado sigue
            abierto (ver ``_drop_incomplete_last_session``).

    Returns:
        DataFrame indexado por fecha con columnas ``open``, ``high``, ``low``,
        ``close`` y ``volume``.

    Raises:
        MarketDataError: si la descarga falla o no devuelve datos.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise MarketDataError(
            "yfinance no está instalado. Ejecuta `pip install -r requirements.txt`."
        ) from exc

    _configure_yfinance_cache()

    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end is not None else pd.Timestamp.today().normalize()
    # yfinance trata `end` como exclusivo: sumamos un día para incluirlo.
    end_exclusive = end_ts + pd.Timedelta(days=1)

    logger.info("Descargando %s de %s a %s", ticker, start_ts.date(), end_ts.date())
    try:
        raw = yf.download(
            tickers=ticker,
            start=start_ts.strftime("%Y-%m-%d"),
            end=end_exclusive.strftime("%Y-%m-%d"),
            interval=interval,
            auto_adjust=True,   # precios ajustados por dividendos y splits
            progress=False,
            threads=False,
        )
    except Exception as exc:  # yfinance lanza errores muy variados
        raise MarketDataError(f"Error al descargar {ticker}: {exc}") from exc

    if raw is None or raw.empty:
        raise MarketDataError(
            f"yfinance no devolvió datos para {ticker} entre {start_ts.date()} y {end_ts.date()}."
        )

    df = _flatten_columns(raw)
    if "close" not in df.columns:
        raise MarketDataError(f"La respuesta de {ticker} no contiene la columna 'close'.")

    index = pd.to_datetime(df.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_localize(None)
    df.index = index.normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["close"])

    if drop_incomplete_session:
        df = _drop_incomplete_last_session(df)

    if df.empty:
        raise MarketDataError(f"Todos los precios de {ticker} quedaron vacíos tras la limpieza.")

    # Nos aseguramos de que existan las columnas esperadas.
    for column in ("open", "high", "low", "volume"):
        if column not in df.columns:
            df[column] = np.nan
    return df[["open", "high", "low", "close", "volume"]]


# ---------------------------------------------------------------------------
# Rendimientos
# ---------------------------------------------------------------------------
def compute_daily_returns(
    prices: pd.DataFrame,
    price_column: str = "close",
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Calcula rendimientos porcentuales diarios y métricas básicas.

    Añade:
        * ``return_pct``: cambio porcentual diario, en porcentaje
          (``0.5`` significa +0.5 %).
        * ``log_return``: rendimiento logarítmico (útil para estadística).
        * ``cumulative_return``: rendimiento acumulado desde el inicio (en %).
        * ``drawdown``: caída desde el máximo previo (en %).
    """
    if prices is None or prices.empty:
        raise MarketDataError("No hay precios para calcular rendimientos.")
    if price_column not in prices.columns:
        raise MarketDataError(f"Falta la columna de precio '{price_column}'.")
    if len(prices) < 2:
        raise MarketDataError("Se necesitan al menos dos observaciones para calcular rendimientos.")

    df = prices.copy().sort_index()
    close = pd.to_numeric(df[price_column], errors="coerce")

    df["return_pct"] = close.pct_change() * 100.0
    df["log_return"] = np.log(close / close.shift(1))
    df["cumulative_return"] = (close / close.iloc[0] - 1.0) * 100.0
    running_max = close.cummax()
    df["drawdown"] = (close / running_max - 1.0) * 100.0

    # Volatilidad anualizada sobre los rendimientos porcentuales.
    valid = df["return_pct"].dropna()
    df.attrs["annual_volatility_pct"] = (
        float(valid.std(ddof=1) * np.sqrt(periods_per_year)) if len(valid) > 1 else float("nan")
    )
    return df


def summarize_market(prices: pd.DataFrame, label: str = "Índice") -> dict[str, object]:
    """Resume el comportamiento del índice en el periodo analizado.

    Devuelve un diccionario con el nivel inicial y final, el rendimiento total,
    la volatilidad anualizada, la mejor y peor sesión, y el máximo drawdown.
    """
    if prices is None or prices.empty:
        raise MarketDataError("No hay precios para resumir.")

    df = prices if "return_pct" in prices.columns else compute_daily_returns(prices)
    close = df["close"].dropna()
    returns = df["return_pct"].dropna()

    summary: dict[str, object] = {
        "label": label,
        "start_date": close.index.min(),
        "end_date": close.index.max(),
        "start_price": float(close.iloc[0]),
        "end_price": float(close.iloc[-1]),
        "total_return_pct": float((close.iloc[-1] / close.iloc[0] - 1.0) * 100.0),
        "annual_volatility_pct": df.attrs.get(
            "annual_volatility_pct",
            float(returns.std(ddof=1) * np.sqrt(252)) if len(returns) > 1 else float("nan"),
        ),
        "best_day_pct": float(returns.max()) if not returns.empty else float("nan"),
        "worst_day_pct": float(returns.min()) if not returns.empty else float("nan"),
        "max_drawdown_pct": float(df["drawdown"].min()) if "drawdown" in df.columns else float("nan"),
        "trading_days": int(len(close)),
    }
    return summary


# ---------------------------------------------------------------------------
# Caché de mercado
# ---------------------------------------------------------------------------
def _cache_path(ticker: str, cache_dir: Path | None = None) -> Path:
    """Ruta del CSV de caché para un ticker."""
    if cache_dir is not None:
        safe = "".join(ch if ch.isalnum() else "" for ch in ticker) or "index"
        return Path(cache_dir) / f"prices_{safe}.csv"
    return settings.price_cache_file(ticker)


def load_cached_prices(ticker: str, cache_dir: Path | None = None) -> pd.DataFrame | None:
    """Carga los precios guardados en disco (``None`` si no existen)."""
    df = load_csv(_cache_path(ticker, cache_dir))
    if df is None:
        return None
    try:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
    except (KeyError, ValueError, TypeError):
        logger.warning("El archivo de caché de %s tiene un formato inesperado.", ticker)
        return None
    return df


def save_prices(prices: pd.DataFrame, ticker: str, cache_dir: Path | None = None) -> Path:
    """Guarda los precios en CSV (con la fecha como columna)."""
    to_save = prices.reset_index()
    # El índice se llama 'date' o 'index' según cómo se construyó el DataFrame.
    to_save = to_save.rename(columns={to_save.columns[0]: "date"})
    to_save["date"] = pd.to_datetime(to_save["date"]).dt.strftime("%Y-%m-%d")
    path = _cache_path(ticker, cache_dir)
    save_csv(to_save, path)
    return path


def cache_is_fresh(ticker: str, ttl_hours: float = settings.MARKET_CACHE_TTL_HOURS, cache_dir: Path | None = None) -> bool:
    """Indica si la caché de un ticker sigue siendo reciente."""
    return file_age_hours(_cache_path(ticker, cache_dir)) <= ttl_hours


def get_market_data(
    ticker: str,
    start: str | date | datetime | None = None,
    end: str | date | datetime | None = None,
    lookback_days: int = settings.DEFAULT_LOOKBACK_DAYS,
    use_cache: bool = True,
    force_refresh: bool = False,
    cache_dir: Path | None = None,
    ttl_hours: float = settings.MARKET_CACHE_TTL_HOURS,
    drop_incomplete_session: bool = settings.DROP_INCOMPLETE_SESSION,
) -> pd.DataFrame:
    """Obtiene precios con rendimientos, usando caché cuando es posible.

    Estrategia:
        1. Si hay caché, es reciente y cubre el rango pedido, se usa la caché.
        2. Si no, se descarga de yfinance y se actualiza la caché.
        3. Si la descarga falla pero existe caché antigua, se usa la caché y se
           avisa con una advertencia (mejor datos viejos que ningún dato).

    Args:
        ticker: símbolo de Yahoo Finance.
        start: fecha inicial; si es ``None`` se usa ``lookback_days``.
        end: fecha final; si es ``None`` se usa hoy.
        lookback_days: días naturales hacia atrás cuando no se da ``start``.
        use_cache: permite leer/escribir la caché.
        force_refresh: ignora la caché y vuelve a descargar.
        cache_dir: carpeta alternativa (útil en pruebas).
        ttl_hours: horas durante las que la caché se considera vigente.
        drop_incomplete_session: descarta la vela del día si el mercado sigue
            abierto.
    """
    end_ts = pd.Timestamp(end).normalize() if end is not None else pd.Timestamp.today().normalize()
    start_ts = (
        pd.Timestamp(start).normalize()
        if start is not None
        else end_ts - pd.Timedelta(days=lookback_days)
    )
    if start_ts >= end_ts:
        raise MarketDataError("La fecha inicial debe ser anterior a la final.")

    cached = load_cached_prices(ticker, cache_dir) if use_cache else None
    if cached is not None and drop_incomplete_session:
        cached = _drop_incomplete_last_session(cached)
    cache_usable = (
        cached is not None
        and not cached.empty
        and not force_refresh
        and cache_is_fresh(ticker, ttl_hours, cache_dir)
        and cached.index.min() <= start_ts + pd.Timedelta(days=7)
    )

    if cache_usable:
        # Se calculan los rendimientos sobre TODO el histórico y luego se recorta,
        # así la primera sesión del rango también tiene su rendimiento.
        full = compute_daily_returns(cached)
        subset = full.loc[(full.index >= start_ts) & (full.index <= end_ts)]
        if len(subset) >= 2:
            logger.info("Usando caché de %s (%d sesiones).", ticker, len(subset))
            return subset

    try:
        # Se piden unos días extra antes del inicio para poder calcular el
        # rendimiento del primer día solicitado.
        download_start = start_ts - pd.Timedelta(days=7)
        prices = download_prices(
            ticker,
            download_start,
            end_ts,
            drop_incomplete_session=drop_incomplete_session,
        )
    except MarketDataError:
        # Respaldo: usar caché aunque esté vencida.
        if cached is not None and not cached.empty:
            logger.warning("Descarga fallida para %s; se usa la caché existente.", ticker)
            full = compute_daily_returns(cached)
            subset = full.loc[(full.index >= start_ts) & (full.index <= end_ts)]
            if len(subset) >= 2:
                return subset
        raise

    if use_cache:
        # Se conserva el histórico completo, no solo el rango pedido.
        if cached is not None and not cached.empty:
            prices = pd.concat([cached, prices])
            prices = prices[~prices.index.duplicated(keep="last")].sort_index()
        save_prices(prices, ticker, cache_dir)

    full = compute_daily_returns(prices)
    subset = full.loc[(full.index >= start_ts) & (full.index <= end_ts)]
    if len(subset) < 2:
        raise MarketDataError(
            f"No hay suficientes sesiones de {ticker} en el rango solicitado."
        )
    return subset
