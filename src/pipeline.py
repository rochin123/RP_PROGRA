"""Orquestador del proyecto: de noticias crudas a resultados estadísticos.

``app.py`` no debería saber cómo se descargan las noticias ni cómo se estima la
regresión. Este módulo conecta todas las piezas en un solo flujo reutilizable y
también sirve como interfaz de línea de comandos::

    python -m src.pipeline --index "IPC México" --days 120

Ventajas de tener un pipeline aparte:
    * el dashboard queda corto y legible;
    * las pruebas pueden ejecutar el flujo completo con datos de juguete;
    * el análisis se puede reproducir desde la terminal o desde un notebook.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import pandas as pd

from config import settings
from src import data_processor, economic_analysis, market_data, news_collector
from src.sentiment_analyzer import SentimentAnalyzer, SentimentCache, analyze_news
from src.utils import get_logger, load_csv, save_csv

logger = get_logger(__name__)

# Firma del callback de progreso: (etapa, fracción 0-1, mensaje legible).
ProgressCallback = Callable[[str, float, str], None]


class PipelineError(RuntimeError):
    """Error controlado del flujo completo."""


@dataclass
class PipelineResult:
    """Resultado completo del análisis, listo para el dashboard."""

    news: pd.DataFrame = field(default_factory=pd.DataFrame)
    daily_sentiment: pd.DataFrame = field(default_factory=pd.DataFrame)
    prices: pd.DataFrame = field(default_factory=pd.DataFrame)
    merged: pd.DataFrame = field(default_factory=pd.DataFrame)
    analysis: dict[str, object] = field(default_factory=dict)
    coverage: dict[str, object] = field(default_factory=dict)
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def has_data(self) -> bool:
        """Indica si hay noticias y mercado para mostrar."""
        return not self.news.empty and not self.prices.empty


def _notify(callback: ProgressCallback | None, stage: str, fraction: float, message: str) -> None:
    """Llama al callback de progreso si existe."""
    if callback is not None:
        try:
            callback(stage, fraction, message)
        except Exception:  # nunca romper el pipeline por la barra de progreso
            logger.debug("El callback de progreso falló; se ignora.")


def _json_safe(value: object) -> object:
    """Convierte tipos de numpy/pandas a tipos serializables en JSON."""
    import math

    import numpy as np

    if value is pd.NaT or value is pd.NA:
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return None if not math.isfinite(number) else number
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    return value


def run_pipeline(
    index_name: str = settings.DEFAULT_INDEX,
    lookback_days: int = settings.DEFAULT_LOOKBACK_DAYS,
    model_name: str = settings.DEFAULT_SENTIMENT_MODEL,
    backend: str = settings.DEFAULT_SENTIMENT_BACKEND,
    max_news: int = settings.MAX_NEWS_TO_SCORE,
    force_refresh: bool = False,
    use_cache: bool = True,
    fill_missing: bool = False,
    progress_callback: ProgressCallback | None = None,
    analyzer: SentimentAnalyzer | None = None,
) -> PipelineResult:
    """Ejecuta el flujo completo y devuelve todas las tablas intermedias.

    Etapas:
        1. Descargar noticias del RSS (o recuperar el histórico si falla).
        2. Clasificar su sentimiento (con caché).
        3. Descargar precios del índice y calcular rendimientos.
        4. Alinear fechas y calcular el indicador diario.
        5. Ejecutar correlaciones, regresión y rezagos.

    Args:
        index_name: clave de ``settings.MARKET_INDICES`` (``"IPC México"``).
        lookback_days: días naturales hacia atrás.
        model_name: identificador del modelo de Hugging Face.
        backend: ``auto``, ``transformer`` o ``lexicon``.
        max_news: máximo de noticias a clasificar.
        force_refresh: ignora las cachés de noticias y mercado.
        use_cache: permite reutilizar archivos ya descargados.
        fill_missing: arrastra el sentimiento a sesiones sin noticias.
        progress_callback: función para reportar avance al dashboard.
        analyzer: analizador ya construido (el dashboard lo cachea con
            ``st.cache_resource`` para no recargar el modelo en cada refresco).

    Raises:
        PipelineError: si el índice no existe o si no hay datos de mercado.
    """
    settings.ensure_directories()

    if index_name not in settings.MARKET_INDICES:
        raise PipelineError(
            f"Índice desconocido: {index_name}. Opciones: {', '.join(settings.MARKET_INDICES)}"
        )
    ticker = settings.MARKET_INDICES[index_name]["ticker"]

    _notify(progress_callback, "noticias", 0.05, "Descargando noticias de Expansión México…")

    # --- 1. Noticias -------------------------------------------------------
    news = pd.DataFrame()
    news_source = "rss"
    try:
        news = news_collector.collect_news()
        if not news.empty:
            news = news_collector.save_news_history(news)
    except news_collector.NewsCollectionError as exc:
        logger.error("No se pudieron descargar noticias: %s", exc)
        news = pd.DataFrame()
        news_source = "error"

    if news.empty:
        # Respaldo: usar el histórico guardado en disco.
        news = news_collector.load_news_history()
        news_source = "historico"
        if news.empty:
            raise PipelineError(
                "No hay noticias disponibles: el RSS falló y no existe un histórico local. "
                "Comprueba tu conexión a internet e inténtalo de nuevo."
            )

    news = news.sort_values("published_utc", ascending=False).head(max_news).reset_index(drop=True)
    _notify(progress_callback, "noticias", 0.20, f"{len(news)} noticias listas.")

    # --- 2. Sentimiento ----------------------------------------------------
    _notify(progress_callback, "sentimiento", 0.25, "Cargando modelo de sentimiento…")
    analyzer = analyzer or SentimentAnalyzer(model_name=model_name, backend=backend)
    cache = (
        SentimentCache(model_name=analyzer.active_model)
        if use_cache and settings.SENTIMENT_CACHE_ENABLED
        else None
    )

    def _sentiment_progress(done: int, total: int) -> None:
        fraction = 0.25 + 0.45 * (done / max(total, 1))
        _notify(progress_callback, "sentimiento", fraction, f"Clasificando noticias ({done}/{total})…")

    news_scored = analyze_news(
        news,
        analyzer=analyzer,
        cache=cache,
        use_cache=use_cache,
        progress_callback=_sentiment_progress,
    )
    _notify(progress_callback, "sentimiento", 0.70, "Sentimiento calculado.")

    # --- 3. Mercado --------------------------------------------------------
    _notify(progress_callback, "mercado", 0.75, f"Descargando {index_name}…")
    try:
        prices = market_data.get_market_data(
            ticker,
            lookback_days=lookback_days,
            use_cache=use_cache,
            force_refresh=force_refresh,
        )
    except market_data.MarketDataError as exc:
        raise PipelineError(f"No se pudieron obtener los precios de {index_name}: {exc}") from exc
    _notify(progress_callback, "mercado", 0.85, f"{len(prices)} sesiones de mercado.")

    # --- 4. Unión y sentimiento diario ------------------------------------
    news_dated, daily, merged = data_processor.build_analysis_dataset(
        news_scored, prices, fill_missing=fill_missing
    )
    coverage = data_processor.coverage_report(news_scored, daily, prices)

    # --- 5. Análisis económico --------------------------------------------
    _notify(progress_callback, "analisis", 0.9, "Estimando correlaciones y regresión…")
    analysis = economic_analysis.run_economic_analysis(merged)

    # --- Guardado ----------------------------------------------------------
    meta: dict[str, object] = {
        "index_name": index_name,
        "ticker": ticker,
        "lookback_days": lookback_days,
        "model_name": analyzer.active_model,
        "backend": analyzer.backend_name,
        "fallback_reason": analyzer.fallback_reason,
        "news_source": news_source,
        "generated_at": datetime.now(tz=settings.TIMEZONE_MEXICO).isoformat(timespec="seconds"),
        "n_news": int(len(news_scored)),
        "n_sessions_with_news": int(len(daily)),
        "n_trading_days": int(len(prices)),
    }

    result = PipelineResult(
        news=news_dated,
        daily_sentiment=daily,
        prices=prices,
        merged=merged,
        analysis=analysis,
        coverage=coverage,
        meta=meta,
    )
    _save_result(result)
    _notify(progress_callback, "analisis", 1.0, "Análisis completado.")
    return result


def _save_result(result: PipelineResult) -> None:
    """Guarda en ``data/processed`` las tablas y el resumen del análisis."""
    try:
        if not result.news.empty:
            save_csv(_dates_to_text(result.news), settings.PROCESSED_NEWS_FILE)
        if not result.daily_sentiment.empty:
            save_csv(result.daily_sentiment, settings.DAILY_SENTIMENT_FILE)
        if not result.merged.empty:
            save_csv(result.merged, settings.MERGED_DATASET_FILE)
        if not result.prices.empty:
            prices_to_save = result.prices.reset_index()
            prices_to_save = prices_to_save.rename(columns={prices_to_save.columns[0]: "date"})
            prices_to_save["date"] = pd.to_datetime(prices_to_save["date"]).dt.strftime("%Y-%m-%d")
            save_csv(prices_to_save, settings.PROCESSED_PRICES_FILE)
        payload = {
            "meta": _json_safe(result.meta),
            "coverage": _json_safe(result.coverage),
            "analysis": _json_safe(result.analysis),
        }
        settings.ANALYSIS_RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        settings.ANALYSIS_RESULTS_FILE.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("Resultados guardados en %s", settings.PROCESSED_DIR)
    except OSError as exc:  # un fallo de disco no debe tumbar el dashboard
        logger.warning("No se pudieron guardar los resultados: %s", exc)


def _dates_to_text(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas de fecha a texto ISO para guardar CSV legibles.

    Las fechas UTC se guardan con su zona; las fechas locales y de sesión se
    guardan como hora de pared (sin convertir a UTC) para no perder el día de
    publicación al releer el archivo.
    """
    to_save = df.copy()
    for column in ("published_utc", "collected_utc"):
        if column in to_save.columns:
            to_save[column] = pd.to_datetime(to_save[column], errors="coerce", utc=True).dt.strftime(
                "%Y-%m-%dT%H:%M:%S%z"
            )
    for column in ("published_local", "trading_date"):
        if column in to_save.columns:
            to_save[column] = pd.to_datetime(to_save[column], errors="coerce").dt.strftime(
                "%Y-%m-%dT%H:%M:%S"
            )
    return to_save


def load_latest_results() -> PipelineResult | None:
    """Carga los resultados guardados en disco (sin internet).

    Permite que el dashboard abra al instante con los últimos datos conocidos.
    Devuelve ``None`` si todavía no se ha ejecutado el pipeline.
    """
    news = load_csv(settings.PROCESSED_NEWS_FILE)
    daily = load_csv(settings.DAILY_SENTIMENT_FILE)
    merged = load_csv(settings.MERGED_DATASET_FILE)
    if news is None or merged is None:
        return None

    # Reconstruimos precios: se prefiere el archivo completo (OHLCV); si no
    # existe, se usan las columnas disponibles en la tabla unida.
    prices = load_csv(settings.PROCESSED_PRICES_FILE)
    if prices is not None and {"date", "close"}.issubset(prices.columns):
        prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
        prices = prices.dropna(subset=["date"]).set_index("date").sort_index()
    else:
        prices = None
        if merged is not None and {"date", "close"}.issubset(merged.columns):
            prices = merged[["date", "close", "return_pct"]].copy()
            prices["date"] = pd.to_datetime(prices["date"])
            prices = prices.set_index("date").sort_index()

    for frame in (news, daily, merged):
        if frame is None:
            continue
        for column in ("date", "trading_date", "published_utc", "published_local", "collected_utc"):
            if column in frame.columns:
                frame[column] = pd.to_datetime(frame[column], errors="coerce", utc=True).dt.tz_localize(None)

    analysis: dict[str, object] = {}
    meta: dict[str, object] = {}
    coverage: dict[str, object] = {}
    if settings.ANALYSIS_RESULTS_FILE.exists():
        try:
            payload = json.loads(settings.ANALYSIS_RESULTS_FILE.read_text(encoding="utf-8"))
            analysis = payload.get("analysis", {})
            meta = payload.get("meta", {})
            coverage = payload.get("coverage", {})
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("No se pudo leer el resumen de análisis: %s", exc)

    return PipelineResult(
        news=news if news is not None else pd.DataFrame(),
        daily_sentiment=daily if daily is not None else pd.DataFrame(),
        prices=prices if prices is not None else pd.DataFrame(),
        merged=merged if merged is not None else pd.DataFrame(),
        analysis=analysis,
        coverage=coverage,
        meta=meta,
    )


def _build_parser() -> argparse.ArgumentParser:
    """Argumentos de la interfaz de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Monitor de sentimiento en noticias financieras",
    )
    parser.add_argument(
        "--index",
        default=settings.DEFAULT_INDEX,
        choices=list(settings.MARKET_INDICES.keys()),
        help="Índice bursátil a analizar.",
    )
    parser.add_argument("--days", type=int, default=settings.DEFAULT_LOOKBACK_DAYS, help="Días hacia atrás.")
    parser.add_argument("--model", default=settings.DEFAULT_SENTIMENT_MODEL, help="Modelo de Hugging Face.")
    parser.add_argument(
        "--backend",
        default=settings.DEFAULT_SENTIMENT_BACKEND,
        choices=["auto", "transformer", "lexicon"],
        help="Motor de sentimiento.",
    )
    parser.add_argument("--max-news", type=int, default=settings.MAX_NEWS_TO_SCORE)
    parser.add_argument("--force", action="store_true", help="Ignora las cachés y vuelve a descargar.")
    parser.add_argument("--no-cache", action="store_true", help="No usa caché local.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada de ``python -m src.pipeline``."""
    args = _build_parser().parse_args(argv)

    def _print_progress(stage: str, fraction: float, message: str) -> None:
        print(f"[{fraction * 100:5.1f}%] {message}")

    try:
        result = run_pipeline(
            index_name=args.index,
            lookback_days=args.days,
            model_name=args.model,
            backend=args.backend,
            max_news=args.max_news,
            force_refresh=args.force,
            use_cache=not args.no_cache,
            progress_callback=_print_progress,
        )
    except PipelineError as exc:
        print(f"\nERROR: {exc}")
        return 1

    print("\n=== RESUMEN ===")
    print(f"Noticias analizadas : {len(result.news)}")
    print(f"Sesiones con noticias: {len(result.daily_sentiment)}")
    print(f"Sesiones de mercado : {len(result.prices)}")
    print(f"Sentimiento medio   : {result.news['sentiment_score'].mean():.3f}")

    analysis = result.analysis.get("analysis") or {}
    if analysis:
        pearson = analysis.get("pearson", {})
        print(f"Correlación Pearson : {pearson.get('coefficient', float('nan')):.3f} "
              f"(p = {pearson.get('p_value', float('nan')):.4f})")
        print(f"Correlación Spearman: {analysis.get('spearman', {}).get('coefficient', float('nan')):.3f}")
    else:
        print(f"Aviso: {result.analysis.get('error', 'sin resultados estadísticos')}")

    print(f"\nArchivos guardados en: {settings.PROCESSED_DIR}")
    return 0


if __name__ == "__main__":  # pragma: no cover - entrada de consola
    raise SystemExit(main())
