"""Análisis de sentimiento de noticias financieras.

El proyecto usa modelos de **Hugging Face Transformers**. Como Expansión México
publica en español, el modelo por defecto es un BERT financiero entrenado en
español (``bardsai/finance-sentiment-es-base``). FinBERT
(``ProsusAI/finbert``) se ofrece como alternativa para textos en inglés.

El módulo incluye tres piezas:

1. ``SentimentAnalyzer``: fachada que clasifica textos y devuelve etiquetas
   canónicas (positive / negative / neutral) con sus probabilidades.
2. ``SentimentCache``: caché en CSV para no volver a ejecutar la red neuronal
   sobre un titular ya clasificado.
3. ``LexiconSentimentAnalyzer``: clasificador léxico de respaldo, sin internet,
   que permite que la app y las pruebas funcionen aunque el modelo no se pueda
   descargar. Se documenta explícitamente como respaldo metodológico.

Para quien está aprendiendo: el modelo de Transformers se carga de forma
perezosa (lazy), es decir, solo cuando realmente se necesita. Así, importar este
módulo no descarga cientos de megabytes ni exige tener ``torch`` instalado.
"""

from __future__ import annotations

import importlib.util
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from config import settings
from src.utils import content_hash, get_logger, load_csv, normalize_text, save_csv, truncate_text

logger = get_logger(__name__)

CANONICAL_LABELS: tuple[str, ...] = ("positive", "negative", "neutral")
PROBABILITY_COLUMNS: dict[str, str] = {
    "positive": "p_positive",
    "negative": "p_negative",
    "neutral": "p_neutral",
}
SENTIMENT_COLUMNS: list[str] = [
    "sentiment_label",
    "sentiment_label_es",
    "sentiment_score",
    "p_positive",
    "p_negative",
    "p_neutral",
    "sentiment_confidence",
    "sentiment_backend",
    "sentiment_model",
    "sentiment_input",
]


class SentimentError(RuntimeError):
    """Error controlado del análisis de sentimiento."""


# ---------------------------------------------------------------------------
# Normalización de etiquetas
# ---------------------------------------------------------------------------
# Los modelos de Hugging Face no usan un vocabulario único de etiquetas:
# FinBERT devuelve 'positive'/'negative'/'neutral'; BETO devuelve 'POS'/'NEG'/'NEU';
# algunos modelos devuelven 'LABEL_0' o '1 star'. Esta función los unifica.
_LABEL_ALIASES: dict[str, str] = {
    "positive": "positive",
    "positivo": "positive",
    "pos": "positive",
    "positiva": "positive",
    "bullish": "positive",
    "negative": "negative",
    "negativo": "negative",
    "neg": "negative",
    "negativa": "negative",
    "bearish": "negative",
    "neutral": "neutral",
    "neutro": "neutral",
    "neu": "neutral",
    "neutra": "neutral",
}


def normalize_label(label: object) -> str:
    """Convierte cualquier etiqueta de modelo a ``positive``/``negative``/``neutral``.

    Ejemplos:
        >>> normalize_label("POS")
        'positive'
        >>> normalize_label("2 stars")
        'negative'
    """
    text = str(label).strip().lower()
    text = re.sub(r"[_\-]+", " ", text)

    if text in _LABEL_ALIASES:
        return _LABEL_ALIASES[text]

    # Modelos con escala de 1 a 5 estrellas (p. ej. nlptown/bert-base-multilingual).
    stars = re.search(r"([1-5])\s*star", text)
    if stars:
        value = int(stars.group(1))
        if value >= 4:
            return "positive"
        if value <= 2:
            return "negative"
        return "neutral"

    # Etiquetas tipo 'label 0'. No se puede inferir el orden sin mirar el modelo,
    # así que se trata como neutral para no inventar una señal.
    if "label" in text:
        return "neutral"

    logger.warning("Etiqueta desconocida %r; se clasifica como neutral.", label)
    return "neutral"


# ---------------------------------------------------------------------------
# Backend léxico (respaldo sin internet)
# ---------------------------------------------------------------------------
# Léxico financiero bilingüe reducido. No pretende sustituir a un modelo
# entrenado: es un respaldo transparente y auditable para que el proyecto
# funcione sin conexión y para que las pruebas sean deterministas.
# Las claves se normalizan más abajo (sin acentos ni mayúsculas) para que
# coincidan con los tokens del texto.
_NEGATIONS: set[str] = {"no", "sin", "nunca", "ni", "tampoco", "not"}
_INTENSIFIERS_RAW: dict[str, float] = {
    "muy": 1.4, "más": 1.2, "fuerte": 1.3,
    "significativo": 1.3, "significativa": 1.3, "sharp": 1.3, "strongly": 1.4,
    "ligeramente": 0.6, "leve": 0.6, "slightly": 0.6,
}

_TOKEN_RE = re.compile(r"[a-záéíóúüñ]+", flags=re.IGNORECASE)


def _normalize_lexicon(words: dict[str, float]) -> dict[str, float]:
    """Quita acentos y mayúsculas de las claves del léxico.

    Los textos se normalizan con ``normalize_text`` (que elimina acentos), así
    que las claves del diccionario deben estar en el mismo formato; de lo
    contrario "récord" o "pérdidas" nunca coincidirían.
    """
    normalized: dict[str, float] = {}
    for word, weight in words.items():
        key = normalize_text(word)
        if key:
            normalized[key] = weight
    return normalized


_POSITIVE_WORDS = _normalize_lexicon(
    {
        # Español
        "sube": 1.0, "suben": 1.0, "subió": 1.0, "alza": 1.0, "gana": 1.0,
        "ganan": 1.0, "ganancia": 1.2, "ganancias": 1.2, "crece": 1.0,
        "crecen": 1.0, "crecimiento": 1.0, "récord": 1.2, "máximo": 1.0,
        "supera": 1.0, "superan": 1.0, "mejora": 1.0, "mejoran": 1.0,
        "recupera": 1.0, "recuperación": 1.1, "repunta": 1.1,
        "optimista": 1.2, "optimismo": 1.2, "beneficio": 1.0, "beneficios": 1.0,
        "utilidad": 1.0, "utilidades": 1.0, "acuerdo": 0.8, "inversión": 0.6,
        "empleo": 0.8, "estabilidad": 0.8, "impulso": 0.9, "fortalece": 0.9,
        "expansión": 0.8, "expande": 0.8, "confianza": 0.8, "apoyo": 0.6,
        "éxito": 1.0, "exitoso": 1.0, "favorable": 0.9, "avance": 0.8,
        "avanza": 0.8, "rentable": 1.1, "rentabilidad": 1.0, "aumenta": 0.7,
        "positivo": 1.0, "positiva": 1.0,
        # Inglés
        "rise": 1.0, "rises": 1.0, "gain": 1.0, "gains": 1.0, "growth": 1.0,
        "record": 1.1, "beat": 0.9, "beats": 0.9, "surge": 1.2, "rally": 1.1,
        "profit": 1.0, "profits": 1.0, "upgrade": 1.0, "bullish": 1.2,
        "recovery": 1.0, "strong": 0.8, "optimism": 1.1, "outperform": 1.1,
    }
)

_NEGATIVE_WORDS = _normalize_lexicon(
    {
        # Español
        "cae": 1.0, "caen": 1.0, "cayó": 1.0, "baja": 1.0, "bajan": 1.0,
        "pierde": 1.1, "pierden": 1.1, "pérdida": 1.2, "pérdidas": 1.2,
        "desplome": 1.5, "desploma": 1.5, "derrumbe": 1.5, "crisis": 1.4,
        "recesión": 1.5, "inflación": 1.0, "desempleo": 1.2, "despidos": 1.3,
        "recorte": 1.0, "recortes": 1.0, "deuda": 0.9, "déficit": 1.0,
        "riesgo": 0.9, "riesgos": 0.9, "incertidumbre": 1.1, "temor": 1.1,
        "preocupación": 1.0, "caída": 1.2, "arancel": 1.1, "aranceles": 1.1,
        "conflicto": 1.0, "guerra": 1.2, "quiebra": 1.5, "suspensión": 1.0,
        "sanción": 1.0, "sanciones": 1.0, "corrupción": 1.1, "fraude": 1.3,
        "multa": 1.0, "negativo": 1.0, "negativa": 1.0, "debilidad": 1.0,
        "débil": 0.9, "contracción": 1.3, "contrae": 1.2, "estancamiento": 1.2,
        "volatilidad": 0.9, "alerta": 0.9,
        # Inglés
        "fall": 1.0, "falls": 1.0, "drop": 1.1, "drops": 1.1, "loss": 1.2,
        "losses": 1.2, "crash": 1.4, "recession": 1.4, "inflation": 0.9,
        "risk": 0.9, "risks": 0.9, "uncertainty": 1.1, "layoffs": 1.3,
        "downgrade": 1.1, "bearish": 1.2, "weak": 0.9, "decline": 1.1,
        "declines": 1.1, "tariff": 1.1, "tariffs": 1.1, "default": 1.3,
        "bankruptcy": 1.4,
    }
)

_INTENSIFIERS = _normalize_lexicon(_INTENSIFIERS_RAW)


def _softmax(logits: Sequence[float]) -> np.ndarray:
    """Softmax numéricamente estable."""
    array = np.asarray(logits, dtype=float)
    array = array - np.max(array)
    exponentials = np.exp(array)
    return exponentials / exponentials.sum()


@dataclass
class SentimentResult:
    """Resultado de clasificar un solo texto."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    backend: str


class LexiconSentimentAnalyzer:
    """Clasificador léxico de respaldo (sin red neuronal).

    Funciona con reglas explícitas:
        * cada palabra del léxico suma o resta puntos;
        * una negación ("no", "sin") en las tres palabras previas invierte el signo;
        * un intensificador ("muy", "fuerte") multiplica el peso.

    Las puntuaciones se convierten en probabilidades con softmax, de modo que la
    salida tiene exactamente la misma estructura que la de un modelo Transformer.
    """

    backend_name = "lexicon"

    def __init__(self) -> None:
        self._positive = _POSITIVE_WORDS
        self._negative = _NEGATIVE_WORDS

    def _score_text(self, text: str) -> tuple[float, int]:
        tokens = _TOKEN_RE.findall(normalize_text(text))
        score = 0.0
        hits = 0

        for position, token in enumerate(tokens):
            weight = self._positive.get(token, 0.0) - self._negative.get(token, 0.0)
            if weight == 0.0:
                continue

            # Negación en las tres palabras anteriores.
            window = tokens[max(0, position - 3) : position]
            if any(word in _NEGATIONS for word in window):
                weight *= -0.8

            # Intensificador inmediatamente anterior.
            if position > 0 and tokens[position - 1] in _INTENSIFIERS:
                weight *= _INTENSIFIERS[tokens[position - 1]]

            score += weight
            hits += 1

        return score, hits

    def analyze_text(self, text: str) -> SentimentResult:
        score, hits = self._score_text(text)
        if hits == 0:
            probabilities = {"positive": 1 / 3, "negative": 1 / 3, "neutral": 1 / 3}
            return SentimentResult("neutral", float(1 / 3), probabilities, self.backend_name)

        # La saturación evita que un titular con muchas palabras extremas
        # produzca una confianza artificialmente cercana a 1.
        scaled = 2.0 * math.tanh(score / 2.0 * 0.9)
        if abs(scaled) < 1e-9:
            # Palabras positivas y negativas que se cancelan: no hay señal.
            probabilities = {"positive": 1 / 3, "negative": 1 / 3, "neutral": 1 / 3}
            return SentimentResult("neutral", float(1 / 3), probabilities, self.backend_name)

        logits = {"positive": scaled, "negative": -scaled, "neutral": 0.0}
        probs = _softmax([logits["positive"], logits["negative"], logits["neutral"]])
        probabilities = {
            "positive": float(probs[0]),
            "negative": float(probs[1]),
            "neutral": float(probs[2]),
        }
        label = max(probabilities, key=probabilities.get)
        return SentimentResult(label, float(probabilities[label]), probabilities, self.backend_name)

    def analyze_texts(
        self,
        texts: Iterable[str],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[SentimentResult]:
        texts = list(texts)
        results: list[SentimentResult] = []
        for index, text in enumerate(texts, start=1):
            results.append(self.analyze_text(text))
            if progress_callback and index % 25 == 0:
                progress_callback(index, len(texts))
        return results


class TransformerSentimentAnalyzer:
    """Clasificador basado en un modelo de Hugging Face.

    El modelo se carga la primera vez que se llama a ``load()``. Se usa
    ``AutoTokenizer`` + ``AutoModelForSequenceClassification`` directamente, sin
    la función ``pipeline``, para dejar explícito el proceso de tokenización y de
    softmax (útil para explicarlo académicamente).
    """

    backend_name = "transformer"

    def __init__(
        self,
        model_name: str = settings.DEFAULT_SENTIMENT_MODEL,
        device: str = settings.SENTIMENT_DEVICE,
        max_length: int = settings.SENTIMENT_MAX_LENGTH,
        batch_size: int = settings.SENTIMENT_BATCH_SIZE,
    ) -> None:
        self.model_name = model_name
        self.device_preference = device
        self.max_length = max_length
        self.batch_size = max(1, batch_size)
        self._torch = None
        self._tokenizer = None
        self._model = None
        self.device = "cpu"

    # -- carga perezosa -----------------------------------------------------
    @staticmethod
    def dependencies_available() -> bool:
        """Indica si ``torch`` y ``transformers`` están instalados."""
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )

    def load(self) -> "TransformerSentimentAnalyzer":
        """Descarga (si hace falta) y prepara el modelo en memoria."""
        if self._model is not None:
            return self

        if not self.dependencies_available():
            raise SentimentError(
                "Faltan 'torch' y/o 'transformers'. Instala con "
                "`pip install -r requirements.txt` o usa el backend léxico."
            )

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except Exception as exc:  # pragma: no cover - depende del entorno
            raise SentimentError(f"No se pudo importar Transformers: {exc}") from exc

        logger.info("Cargando modelo de sentimiento: %s", self.model_name)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        except Exception as exc:  # pragma: no cover - requiere red/modelo
            raise SentimentError(
                f"No se pudo cargar el modelo '{self.model_name}': {exc}"
            ) from exc

        self._torch = torch
        if self.device_preference == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self.device_preference

        try:
            self._model.to(self.device)
        except Exception as exc:  # por ejemplo, se pidió CUDA y no está disponible
            logger.warning("No se pudo usar %s (%s); se usará CPU.", self.device, exc)
            self.device = "cpu"
            self._model.to(self.device)
        self._model.eval()
        logger.info("Modelo cargado en %s", self.device.upper())
        return self

    # -- inferencia ---------------------------------------------------------
    def _label_order(self) -> list[str]:
        """Devuelve las etiquetas del modelo en el orden de sus logits."""
        config = self._model.config
        id2label = getattr(config, "id2label", {}) or {}
        # Los IDs pueden venir como claves enteras o como cadenas según cómo se
        # haya serializado el config.json del modelo.
        normalized = {int(key): value for key, value in id2label.items()}
        if not normalized:
            raise SentimentError(
                "El modelo no declara sus etiquetas (id2label); no se puede asignar "
                "el orden de las probabilidades sin inventarlo."
            )
        return [normalize_label(normalized[index]) for index in range(len(normalized))]

    def analyze_texts(
        self,
        texts: Iterable[str],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[SentimentResult]:
        self.load()
        texts = [truncate_text(text, 512) or "sin texto" for text in texts]
        order = self._label_order()
        results: list[SentimentResult] = []

        with self._torch.no_grad():  # type: ignore[union-attr]
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                logits = self._model(**encoded).logits
                probabilities = self._torch.softmax(logits, dim=-1).cpu().numpy()

                for row in probabilities:
                    mapping = {
                        label: float(row[index])
                        for index, label in enumerate(order)
                        if index < len(row)
                    }
                    # Garantiza que siempre existan las tres claves canónicas.
                    for label in CANONICAL_LABELS:
                        mapping.setdefault(label, 0.0)
                    label = max(mapping, key=mapping.get)
                    results.append(
                        SentimentResult(
                            label=label,
                            confidence=float(mapping[label]),
                            probabilities=mapping,
                            backend=self.backend_name,
                        )
                    )

                if progress_callback:
                    progress_callback(min(start + len(batch), len(texts)), len(texts))

        return results


# ---------------------------------------------------------------------------
# Fachada
# ---------------------------------------------------------------------------
class SentimentAnalyzer:
    """Fachada única para clasificar textos con el backend que esté disponible."""

    def __init__(
        self,
        model_name: str = settings.DEFAULT_SENTIMENT_MODEL,
        backend: str = settings.DEFAULT_SENTIMENT_BACKEND,
        batch_size: int = settings.SENTIMENT_BATCH_SIZE,
        max_length: int = settings.SENTIMENT_MAX_LENGTH,
        device: str = settings.SENTIMENT_DEVICE,
    ) -> None:
        self.model_name = model_name
        self.requested_backend = backend
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self.fallback_reason: str | None = None
        self._backend = self._build_backend()

    def _build_backend(self):
        """Elige el backend concreto según la petición y lo instalado."""
        if self.requested_backend == "lexicon":
            logger.info("Backend de sentimiento: léxico (solicitado explícitamente).")
            return LexiconSentimentAnalyzer()

        transformer = TransformerSentimentAnalyzer(
            model_name=self.model_name,
            device=self.device,
            max_length=self.max_length,
            batch_size=self.batch_size,
        )

        if self.requested_backend == "transformer":
            return transformer

        # backend == "auto": se intenta cargar el modelo; si falla, léxico.
        if not transformer.dependencies_available():
            self.fallback_reason = (
                "torch/transformers no están instalados; se usa el clasificador léxico."
            )
            logger.warning(self.fallback_reason)
            return LexiconSentimentAnalyzer()

        try:
            transformer.load()
            return transformer
        except SentimentError as exc:
            self.fallback_reason = f"No se pudo cargar el modelo ({exc}); se usa el léxico."
            logger.warning(self.fallback_reason)
            return LexiconSentimentAnalyzer()

    @property
    def backend_name(self) -> str:
        """Nombre del backend efectivamente en uso (``transformer``/``lexicon``)."""
        return getattr(self._backend, "backend_name", "desconocido")

    @property
    def active_model(self) -> str:
        """Identificador del modelo en uso, tal como se guarda en los datos."""
        if self.backend_name == "transformer":
            return self.model_name
        return "lexicon-es-finance-v1"

    def analyze_texts(
        self,
        texts: Iterable[str],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[SentimentResult]:
        """Clasifica una lista de textos."""
        return self._backend.analyze_texts(texts, progress_callback=progress_callback)


def analyze_headline(
    headline: str,
    analyzer: SentimentAnalyzer | None = None,
) -> SentimentResult:
    """Clasifica un solo titular y devuelve etiqueta, probabilidades y confianza.

    Es la función "independiente" que pide el proyecto para usar el análisis
    fuera del dashboard, por ejemplo en un notebook::

        >>> result = analyze_headline("El peso mexicano sube 1.2%")
        >>> result.label, round(result.confidence, 3)  # doctest: +SKIP
        ('positive', 0.87)

    La primera llamada con el backend ``auto`` puede descargar el modelo de
    Hugging Face; después queda en memoria y en la caché de disco.
    """
    if not isinstance(headline, str) or not headline.strip():
        raise SentimentError("El titular está vacío; no se puede clasificar.")
    analyzer = analyzer or SentimentAnalyzer()
    return analyzer.analyze_texts([headline])[0]


# ---------------------------------------------------------------------------
# Caché de sentimiento
# ---------------------------------------------------------------------------
class SentimentCache:
    """Caché persistente en CSV: ``hash(texto)`` -> probabilidades.

    Evita reclasificar titulares repetidos (por ejemplo, cuando el feed se
    actualiza cada pocos minutos) y acelera el arranque del dashboard.
    """

    COLUMNS = [
        "text_hash",
        "model",
        "label",
        "p_positive",
        "p_negative",
        "p_neutral",
        "confidence",
        "text_sample",
        "updated_utc",
    ]

    def __init__(self, path: Path | None = None, model_name: str = "") -> None:
        # La ruta se resuelve al construir el objeto para que las pruebas puedan
        # usar una carpeta temporal sin tocar la configuración global.
        self.path = Path(path) if path is not None else settings.SENTIMENT_CACHE_FILE
        self.model_name = model_name
        self._data: dict[tuple[str, str], dict[str, object]] = {}
        self._dirty = False
        self._load()

    def _load(self) -> None:
        df = load_csv(self.path)
        if df is None:
            return
        for row in df.to_dict("records"):
            key = (str(row.get("text_hash", "")), str(row.get("model", "")))
            self._data[key] = row

    def get(self, text_hash: str) -> dict[str, object] | None:
        """Devuelve el registro cacheado para un hash y modelo actuales."""
        record = self._data.get((text_hash, self.model_name))
        if record is None:
            return None
        try:
            return {
                "label": normalize_label(record["label"]),
                "p_positive": float(record["p_positive"]),
                "p_negative": float(record["p_negative"]),
                "p_neutral": float(record["p_neutral"]),
                "confidence": float(record["confidence"]),
            }
        except (KeyError, TypeError, ValueError):
            return None

    def put(self, text_hash: str, result: SentimentResult, text_sample: str = "") -> None:
        """Añade o actualiza un registro en memoria."""
        self._data[(text_hash, self.model_name)] = {
            "text_hash": text_hash,
            "model": self.model_name,
            "label": result.label,
            "p_positive": result.probabilities["positive"],
            "p_negative": result.probabilities["negative"],
            "p_neutral": result.probabilities["neutral"],
            "confidence": result.confidence,
            "text_sample": truncate_text(text_sample, 120),
            "updated_utc": datetime.now(tz=settings.TIMEZONE_UTC).strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        self._dirty = True

    def save(self, force: bool = False) -> None:
        """Escribe la caché en disco si hubo cambios."""
        if not self._dirty and not force:
            return
        if not self._data:
            return
        df = pd.DataFrame(self._data.values(), columns=self.COLUMNS)
        save_csv(df, self.path)
        self._dirty = False
        logger.info("Caché de sentimiento guardada: %d registros.", len(df))


# ---------------------------------------------------------------------------
# Análisis sobre un DataFrame de noticias
# ---------------------------------------------------------------------------
def build_sentiment_text(
    title: object,
    description: object = "",
    max_chars: int = settings.SENTIMENT_DESCRIPTION_CHARS,
) -> str:
    """Construye el texto que se clasifica: titular + parte de la descripción.

    El titular es la señal principal (es lo que el inversionista ve primero) y
    la descripción añade contexto. Se recorta para evitar ruido.
    """
    title_text = str(title or "").strip()
    description_text = truncate_text(description, max_chars) if description else ""
    if not description_text:
        return title_text
    return f"{title_text}. {description_text}"


def analyze_news(
    news: pd.DataFrame,
    analyzer: SentimentAnalyzer | None = None,
    cache: SentimentCache | None = None,
    use_cache: bool = settings.SENTIMENT_CACHE_ENABLED,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Añade columnas de sentimiento a un DataFrame de noticias.

    Columnas añadidas (ver ``SENTIMENT_COLUMNS``):
        * ``sentiment_label``: positive / negative / neutral.
        * ``sentiment_label_es``: etiqueta legible en español.
        * ``sentiment_score``: tono neto del artículo, ``p_positive - p_negative``
          (entre -1 y +1).
        * ``p_positive``, ``p_negative``, ``p_neutral``: probabilidades.
        * ``sentiment_confidence``: probabilidad de la clase elegida.
        * ``sentiment_backend`` y ``sentiment_model``: trazabilidad.
    """
    if news is None or news.empty:
        result = news.copy() if news is not None else pd.DataFrame()
        for column in SENTIMENT_COLUMNS:
            if column not in result.columns:
                result[column] = pd.Series(dtype="object")
        return result

    analyzer = analyzer or SentimentAnalyzer()
    if cache is None and use_cache:
        cache = SentimentCache(model_name=analyzer.active_model)

    df = news.copy()
    if "title" not in df.columns:
        raise SentimentError("El DataFrame de noticias necesita la columna 'title'.")

    descriptions = (
        df["description"] if "description" in df.columns else pd.Series("", index=df.index, dtype="object")
    )
    df["sentiment_input"] = [
        build_sentiment_text(title, description)
        for title, description in zip(df["title"], descriptions)
    ]
    df["text_hash"] = df["sentiment_input"].map(content_hash)

    results: list[dict[str, object]] = [{} for _ in range(len(df))]
    pending_positions: list[int] = []
    pending_texts: list[str] = []

    # 1. Recuperar de caché lo que ya está clasificado.
    for position, (_, row) in enumerate(df.iterrows()):
        cached = cache.get(row["text_hash"]) if cache else None
        if cached:
            results[position] = cached
        else:
            pending_positions.append(position)
            pending_texts.append(row["sentiment_input"])

    # 2. Clasificar solo lo nuevo.
    if pending_texts:
        logger.info("Clasificando %d noticias nuevas...", len(pending_texts))
        predictions = analyzer.analyze_texts(pending_texts, progress_callback=progress_callback)
        for position, text, prediction in zip(pending_positions, pending_texts, predictions):
            record = {
                "label": prediction.label,
                "p_positive": prediction.probabilities["positive"],
                "p_negative": prediction.probabilities["negative"],
                "p_neutral": prediction.probabilities["neutral"],
                "confidence": prediction.confidence,
            }
            results[position] = record
            if cache:
                cache.put(df.iloc[position]["text_hash"], prediction, text_sample=text)

    # 3. Volcar los resultados en columnas.
    df["sentiment_label"] = [record.get("label", "neutral") for record in results]
    df["p_positive"] = [float(record.get("p_positive", 0.0)) for record in results]
    df["p_negative"] = [float(record.get("p_negative", 0.0)) for record in results]
    df["p_neutral"] = [float(record.get("p_neutral", 0.0)) for record in results]
    confidence_key = "confidence"
    df["sentiment_confidence"] = [float(record.get(confidence_key, 0.0)) for record in results]
    df["sentiment_backend"] = analyzer.backend_name
    df["sentiment_model"] = analyzer.active_model
    df["sentiment_label_es"] = df["sentiment_label"].map(settings.SENTIMENT_LABELS_ES)
    df["sentiment_score"] = (df["p_positive"] - df["p_negative"]).clip(-1, 1)

    # Las filas con caché pueden no traer 'label' si el CSV estaba incompleto.
    df["sentiment_label"] = df["sentiment_label"].fillna("neutral")

    if cache:
        cache.save()

    return df
