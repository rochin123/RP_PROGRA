"""Utilidades compartidas por los módulos del proyecto.

Aquí viven funciones pequeñas y genéricas (limpieza de texto, hashes, guardado
atómico de CSV, logging) para no repetir código en cada módulo.

Todas las funciones están pensadas para ser probadas sin conexión a internet.
"""

from __future__ import annotations

import hashlib
import html
import logging
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_LOGGER_CONFIGURED = False


def get_logger(name: str) -> logging.Logger:
    """Devuelve un logger configurado una sola vez.

    Se usa en todos los módulos para reportar avances y errores sin llenar la
    consola de mensajes duplicados.
    """
    global _LOGGER_CONFIGURED
    if not _LOGGER_CONFIGURED:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        _LOGGER_CONFIGURED = True
    return logging.getLogger(name)


logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Limpieza de texto
# ---------------------------------------------------------------------------
# Etiquetas HTML y bloques CDATA que suelen venir dentro de la descripción RSS.
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CDATA_RE = re.compile(r"<!\[CDATA\[(.*?)\]\]>", flags=re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+")


def strip_html(text: object) -> str:
    """Quita etiquetas HTML, CDATA y espacios repetidos de un texto.

    Ejemplo:
        >>> strip_html("<p>Hola <b>mundo</b></p>")
        'Hola mundo'
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = _CDATA_RE.sub(r"\1", text)
    text = _HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = text.replace("\xa0", " ")
    text = _WHITESPACE_RE.sub(" ", text)
    return text.strip()


def truncate_text(text: object, max_chars: int) -> str:
    """Recorta un texto a ``max_chars`` caracteres sin cortar palabras."""
    cleaned = strip_html(text)
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return (cut or cleaned[:max_chars]).rstrip(",.;:") + "…"


def remove_accents(text: str) -> str:
    """Elimina acentos/diacríticos (útil para comparar titulares)."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def normalize_text(text: object) -> str:
    """Normaliza un texto para comparaciones: minúsculas, sin acentos ni signos.

    Se usa para detectar noticias duplicadas aunque cambien mayúsculas,
    acentos o puntuación.
    """
    cleaned = strip_html(text).lower()
    cleaned = remove_accents(cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def content_hash(text: object, length: int = 16) -> str:
    """Hash estable (SHA-1 truncado) de un texto normalizado.

    Se usa como llave de la caché de sentimiento: dos titulares idénticos
    producen el mismo hash y solo se clasifican una vez.
    """
    normalized = normalize_text(text)
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
    return digest[:length]


# ---------------------------------------------------------------------------
# Archivos
# ---------------------------------------------------------------------------
def ensure_parent_dir(path: Path) -> None:
    """Crea la carpeta padre de ``path`` si no existe."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def save_csv(df: pd.DataFrame, path: Path, **kwargs: object) -> Path:
    """Guarda un DataFrame en CSV de forma atómica.

    Se escribe primero en un archivo temporal y luego se reemplaza el original.
    Así, si el proceso se interrumpe a mitad de la escritura, no se corrompe el
    histórico anterior.
    """
    path = Path(path)
    ensure_parent_dir(path)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temp_path, index=False, encoding="utf-8", **kwargs)  # type: ignore[arg-type]
    temp_path.replace(path)
    return path


def load_csv(path: Path, parse_dates: Iterable[str] | None = None) -> pd.DataFrame | None:
    """Carga un CSV si existe; devuelve ``None`` si no está o está vacío."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(path, parse_dates=list(parse_dates) if parse_dates else None)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        logger.warning("No se pudo leer %s: %s", path.name, exc)
        return None
    return df if not df.empty else None


def file_age_hours(path: Path) -> float:
    """Edad del archivo en horas (``inf`` si el archivo no existe)."""
    path = Path(path)
    if not path.exists():
        return float("inf")
    modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    return (datetime.now(tz=timezone.utc) - modified).total_seconds() / 3600.0
