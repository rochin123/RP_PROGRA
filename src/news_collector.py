"""Recopilación de noticias financieras desde feeds RSS.

Fuente principal: **Expansión México** (``https://expansion.mx/rss``), un feed
RSS 2.0 oficial en español. El endpoint fue verificado antes de incluirlo en
``config/settings.py``.

Responsabilidades de este módulo:
    1. Descargar el XML del feed con un tiempo de espera y un User-Agent propios.
    2. Parsearlo con ``feedparser`` y extraer titulares, descripciones, fechas,
       enlaces, categorías y autor.
    3. Limpiar el HTML que viene en las descripciones.
    4. Eliminar noticias duplicadas.
    5. Guardar y recuperar el histórico en CSV.

El manejo de errores de red está centralizado en ``NewsCollectionError`` para
que la aplicación pueda avisar al usuario en lugar de romperse.
"""

from __future__ import annotations

import calendar
from datetime import datetime
from typing import Mapping

import feedparser
import pandas as pd
import requests

from config import settings
from src.utils import (
    content_hash,
    get_logger,
    load_csv,
    normalize_text,
    save_csv,
    strip_html,
    truncate_text,
)

logger = get_logger(__name__)

# Columnas que garantiza el módulo, incluso cuando no hay noticias.
NEWS_COLUMNS: list[str] = [
    "news_id",
    "title",
    "description",
    "url",
    "source",
    "category",
    "all_categories",
    "author",
    "published_utc",
    "collected_utc",
    "guid",
    "date_missing",
]


class NewsCollectionError(RuntimeError):
    """Error controlado al descargar o interpretar un feed RSS."""


# ---------------------------------------------------------------------------
# Descarga y parseo
# ---------------------------------------------------------------------------
def fetch_feed_xml(
    url: str,
    timeout: float = settings.REQUEST_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
) -> bytes:
    """Descarga el XML crudo de un feed RSS.

    Se usa ``requests`` (en lugar de dejar que ``feedparser`` descargue) para
    poder controlar *timeout*, encabezados y códigos de error HTTP. Después,
    ``feedparser`` se encarga de interpretar el XML, que es su especialidad.
    """
    owns_session = session is None
    session = session or requests.Session()
    try:
        response = session.get(url, headers=settings.HTTP_HEADERS, timeout=timeout)
        response.raise_for_status()
        if not response.content:
            raise NewsCollectionError(f"El feed {url} respondió vacío.")
        return response.content
    except requests.RequestException as exc:
        raise NewsCollectionError(f"No se pudo descargar {url}: {exc}") from exc
    finally:
        if owns_session:
            session.close()


def _entry_datetime(entry: Mapping[str, object], fallback: datetime) -> tuple[datetime, bool]:
    """Convierte la fecha publicada de una entrada RSS a ``datetime`` UTC.

    Returns:
        ``(fecha, date_missing)``. Si el feed no trae fecha, se usa el momento
        de recolección como respaldo para no perder la noticia, pero se marca
        ``date_missing=True``. Esa marca permite excluirla del análisis diario
        en lugar de inventar una fecha de publicación.
    """
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                # struct_time viene en UTC; timegm lo convierte a epoch UTC.
                return (
                    datetime.fromtimestamp(calendar.timegm(parsed), tz=settings.TIMEZONE_UTC),
                    False,
                )
            except (TypeError, ValueError, OverflowError):
                continue
    return fallback, True


def _entry_description(entry: Mapping[str, object]) -> str:
    """Extrae la descripción más útil disponible en la entrada."""
    summary = entry.get("summary") or entry.get("description") or ""
    if not summary and entry.get("content"):
        # Algunos feeds ponen el texto completo en <content:encoded>.
        content = entry["content"]
        if isinstance(content, list) and content:
            summary = content[0].get("value", "")
    return truncate_text(summary, 600)


def parse_feed(
    content: bytes | str,
    source_name: str,
    feed_url: str,
    collected_at: datetime | None = None,
) -> pd.DataFrame:
    """Convierte el XML de un feed en un ``DataFrame`` limpio.

    No hace peticiones de red: recibe el contenido ya descargado. Esto permite
    probar el parser con un archivo XML de ejemplo (ver ``tests/fixtures``).
    """
    parsed = feedparser.parse(content)
    collected_at = collected_at or datetime.now(tz=settings.TIMEZONE_UTC)

    entries = parsed.get("entries", []) if isinstance(parsed, dict) else []
    if not entries:
        # ``bozo`` indica XML mal formado; si además no hay entradas, es un error.
        reason = getattr(parsed, "bozo_exception", None)
        raise NewsCollectionError(
            f"El feed {feed_url} no contiene noticias interpretables. Detalle: {reason}"
        )

    rows: list[dict[str, object]] = []
    for entry in entries:
        title = strip_html(entry.get("title", ""))
        link = (entry.get("link") or "").strip()
        if not title or not link:
            # Sin titular o sin enlace la noticia no es analizable.
            continue

        categories = [str(c.get("term", "")).strip() for c in entry.get("tags", [])]
        categories = [c for c in categories if c]
        # Algunos feeds incluyen piezas patrocinadas etiquetadas como "Bespoke
        # ad". No son noticias y sesgarían el sentimiento: se descartan.
        if categories and set(categories) & settings.EXCLUDED_CATEGORIES:
            logger.debug("Se omite una entrada de categoría no periodística: %s", categories)
            continue

        author = strip_html(entry.get("author", ""))
        guid = str(entry.get("id") or link).strip()
        published_utc, date_missing = _entry_datetime(entry, collected_at)

        rows.append(
            {
                "news_id": content_hash(title),
                "title": title,
                "description": _entry_description(entry),
                "url": link,
                "source": source_name,
                "category": categories[0] if categories else "Sin categoría",
                "all_categories": "|".join(dict.fromkeys(categories)),
                "author": author,
                "published_utc": published_utc,
                "collected_utc": collected_at,
                "guid": guid,
                "date_missing": bool(date_missing),
            }
        )

    if not rows:
        raise NewsCollectionError(f"El feed {feed_url} no produjo noticias válidas.")

    df = pd.DataFrame(rows)
    return deduplicate_news(df)


# ---------------------------------------------------------------------------
# Deduplicación
# ---------------------------------------------------------------------------
def deduplicate_news(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina noticias repetidas.

    Se aplican dos criterios, en este orden:
        1. Mismo ``guid`` o mismo enlace (la misma nota publicada dos veces).
        2. Mismo titular normalizado (mayúsculas/acentos/puntuación distintos).

    Se conserva la versión más reciente de cada noticia.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=NEWS_COLUMNS)

    result = df.copy()
    if "date_missing" not in result.columns:
        result["date_missing"] = False
    result["published_utc"] = pd.to_datetime(result["published_utc"], utc=True, errors="coerce")
    result = result.dropna(subset=["published_utc"]).sort_values("published_utc", ascending=False)

    # 1. Duplicados por identificador o enlace.
    if "guid" in result.columns:
        result = result.drop_duplicates(subset=["guid"], keep="first")
    if "url" in result.columns:
        result = result.drop_duplicates(subset=["url"], keep="first")

    # 2. Duplicados por titular normalizado.
    result["_title_key"] = result["title"].map(normalize_text)
    result = result.drop_duplicates(subset=["_title_key"], keep="first")
    result = result.drop(columns=["_title_key"])

    return result.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Recolección completa
# ---------------------------------------------------------------------------
def collect_news(
    feeds: Mapping[str, str] | None = None,
    max_items_per_feed: int = settings.MAX_ITEMS_PER_FEED,
    timeout: float = settings.REQUEST_TIMEOUT_SECONDS,
    session: requests.Session | None = None,
    raise_on_error: bool = False,
) -> pd.DataFrame:
    """Descarga y combina las noticias de todos los feeds configurados.

    Args:
        feeds: diccionario ``{nombre_fuente: url}``. Por defecto usa Expansión.
        max_items_per_feed: máximo de noticias a conservar por fuente.
        timeout: segundos de espera por petición.
        session: sesión HTTP (se inyecta en las pruebas).
        raise_on_error: si es ``True``, lanza la excepción cuando falla un feed.

    Returns:
        DataFrame con las noticias limpias y sin duplicados. Puede estar vacío
        si todas las fuentes fallaron.
    """
    feeds = dict(feeds or settings.RSS_FEEDS)
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    collected_at = datetime.now(tz=settings.TIMEZONE_UTC)

    for source_name, url in feeds.items():
        try:
            logger.info("Descargando feed: %s", source_name)
            raw = fetch_feed_xml(url, timeout=timeout, session=session)
            frame = parse_feed(raw, source_name, url, collected_at=collected_at)
            frame = frame.sort_values("published_utc", ascending=False).head(max_items_per_feed)
            frames.append(frame)
            logger.info("  %s: %d noticias", source_name, len(frame))
        except NewsCollectionError as exc:
            message = str(exc)
            errors.append(message)
            logger.error("  Falló %s: %s", source_name, message)
            if raise_on_error:
                raise
        except Exception as exc:  # una fuente rota nunca debe tumbar todo el flujo
            message = f"Error inesperado en {source_name}: {exc}"
            errors.append(message)
            logger.exception(message)
            if raise_on_error:
                raise NewsCollectionError(message) from exc

    if not frames:
        if errors:
            logger.warning("Ningún feed respondió correctamente.")
        return pd.DataFrame(columns=NEWS_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    return deduplicate_news(combined)


# ---------------------------------------------------------------------------
# Persistencia del histórico
# ---------------------------------------------------------------------------
def load_news_history(path=None) -> pd.DataFrame:
    """Carga el histórico de noticias guardado en disco.

    Devuelve un DataFrame vacío (con las columnas correctas) si el archivo aún
    no existe. Así el resto del código no necesita comprobar ``None``.

    ``path`` se resuelve en tiempo de ejecución (no como valor por defecto) para
    que las pruebas puedan redirigir el almacenamiento a una carpeta temporal.
    """
    path = settings.RAW_NEWS_FILE if path is None else path
    df = load_csv(path)
    if df is None:
        return pd.DataFrame(columns=NEWS_COLUMNS)

    for column in ("published_utc", "collected_utc"):
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], utc=True, errors="coerce")
    df = df.dropna(subset=["published_utc"])
    if "news_id" not in df.columns:
        df["news_id"] = df["title"].map(content_hash)
    if "date_missing" not in df.columns:
        df["date_missing"] = False
    if "all_categories" not in df.columns:
        df["all_categories"] = df.get("category", "")
    return df


def save_news_history(
    new_news: pd.DataFrame,
    path=None,
    max_rows: int = settings.MAX_HISTORY_ROWS,
) -> pd.DataFrame:
    """Añade las noticias nuevas al histórico y guarda el resultado.

    Returns:
        El histórico combinado (útil para seguir trabajando sin releer el CSV).
    """
    path = settings.RAW_NEWS_FILE if path is None else path
    history = load_news_history(path)
    frames = [frame for frame in (history, new_news) if frame is not None and not frame.empty]

    if not frames:
        return pd.DataFrame(columns=NEWS_COLUMNS)

    combined = pd.concat(frames, ignore_index=True)
    # Se aplican los mismos criterios de deduplicación que al parser: así una
    # nota reeditada (mismo enlace o titular) no se guarda dos veces.
    combined = deduplicate_news(combined)
    combined = combined.sort_values("published_utc", ascending=False).head(max_rows)
    combined = combined.reset_index(drop=True)

    # Se guardan las fechas como texto ISO para que el CSV sea legible.
    to_save = combined.copy()
    for column in ("published_utc", "collected_utc"):
        if column in to_save.columns:
            to_save[column] = pd.to_datetime(to_save[column], utc=True).dt.strftime(
                "%Y-%m-%dT%H:%M:%S%z"
            )

    save_csv(to_save, path)
    logger.info("Histórico guardado: %d noticias en %s", len(combined), path)
    return combined


if __name__ == "__main__":  # pragma: no cover - utilidad manual
    # Ejecuta `python -m src.news_collector` para probar la descarga.
    news = collect_news()
    print(news[["published_utc", "title", "category"]].head(10).to_string(index=False))
    print(f"\nTotal de noticias únicas: {len(news)}")
