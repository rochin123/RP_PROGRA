"""Pruebas del análisis de sentimiento (sin descargar modelos)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.sentiment_analyzer import (
    LexiconSentimentAnalyzer,
    SentimentAnalyzer,
    SentimentCache,
    SentimentError,
    SentimentResult,
    analyze_headline,
    analyze_news,
    build_sentiment_text,
    normalize_label,
)


# ---------------------------------------------------------------------------
# Normalización de etiquetas
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        ("positive", "positive"),
        ("POS", "positive"),
        ("Positivo", "positive"),
        ("negative", "negative"),
        ("NEG", "negative"),
        ("neutral", "neutral"),
        ("NEU", "neutral"),
        ("1 star", "negative"),
        ("3 stars", "neutral"),
        ("5 stars", "positive"),
        ("LABEL_0", "neutral"),
    ],
)
def test_normalize_label(entrada, esperado):
    """Las etiquetas de distintos modelos se unifican."""
    assert normalize_label(entrada) == esperado


# ---------------------------------------------------------------------------
# Backend léxico
# ---------------------------------------------------------------------------
def test_lexicon_positivo():
    analyzer = LexiconSentimentAnalyzer()
    resultado = analyzer.analyze_text("El peso sube y el mercado celebra ganancias récord")
    assert resultado.label == "positive"
    assert resultado.probabilities["positive"] > resultado.probabilities["negative"]


def test_lexicon_negativo():
    analyzer = LexiconSentimentAnalyzer()
    resultado = analyzer.analyze_text("Crisis y desplome: pérdidas por la recesión")
    assert resultado.label == "negative"
    assert resultado.probabilities["negative"] > resultado.probabilities["positive"]


def test_lexicon_neutral_sin_palabras():
    analyzer = LexiconSentimentAnalyzer()
    resultado = analyzer.analyze_text("La empresa publicó su informe trimestral")
    assert resultado.label == "neutral"
    assert resultado.confidence == pytest.approx(1 / 3)


def test_lexicon_negacion():
    """Una negación invierte el tono de la palabra clave."""
    analyzer = LexiconSentimentAnalyzer()
    positivo = analyzer.analyze_text("El mercado sube con fuerza")
    negado = analyzer.analyze_text("El mercado no sube")
    assert positivo.label == "positive"
    assert negado.label == "negative"


def test_lexicon_probabilidades_suman_uno():
    analyzer = LexiconSentimentAnalyzer()
    resultado = analyzer.analyze_text("El mercado sube con fuerza")
    total = sum(resultado.probabilities.values())
    assert total == pytest.approx(1.0)


def test_lexicon_palabras_que_se_cancelan_es_neutral():
    analyzer = LexiconSentimentAnalyzer()
    # "sube" (+1) y "cae" (-1) se cancelan; no hay señal de tono.
    resultado = analyzer.analyze_text("El mercado sube y luego cae")
    assert resultado.label == "neutral"


def test_analyze_headline_funcion_independiente():
    """La función de un solo titular devuelve la estructura completa."""
    result = analyze_headline("Crisis y desplome en los mercados", analyzer=SentimentAnalyzer(backend="lexicon"))
    assert result.label == "negative"
    assert 0.0 <= result.confidence <= 1.0
    assert set(result.probabilities) == {"positive", "negative", "neutral"}


def test_analyze_headline_vacio():
    with pytest.raises(SentimentError):
        analyze_headline("   ")


# ---------------------------------------------------------------------------
# Fachada y respaldo
# ---------------------------------------------------------------------------
def test_analyzer_backend_lexico_explicito():
    """El backend 'lexicon' nunca intenta cargar transformers."""
    analyzer = SentimentAnalyzer(backend="lexicon")
    assert analyzer.backend_name == "lexicon"
    assert analyzer.active_model == "lexicon-es-finance-v1"


def test_analyzer_auto_cae_a_lexico_si_falta_dependencia(monkeypatch):
    """Si transformers no está disponible, 'auto' usa el léxico."""
    monkeypatch.setattr(
        "src.sentiment_analyzer.TransformerSentimentAnalyzer.dependencies_available",
        staticmethod(lambda: False),
    )
    analyzer = SentimentAnalyzer(backend="auto")
    assert analyzer.backend_name == "lexicon"
    assert analyzer.fallback_reason is not None


def test_build_sentiment_text():
    """El texto clasificado combina titular y descripción."""
    texto = build_sentiment_text("Titular", "Descripción breve")
    assert texto.startswith("Titular.")
    assert "Descripción breve" in texto
    assert build_sentiment_text("Titular", "") == "Titular"


# ---------------------------------------------------------------------------
# Análisis sobre DataFrames
# ---------------------------------------------------------------------------
class _AnalyzerFalso:
    """Analizador de juguete que cuenta cuántas veces se le llama."""

    backend_name = "fake"
    active_model = "fake-model"

    def __init__(self):
        self.llamadas = 0
        self.textos: list[str] = []

    def analyze_texts(self, texts, progress_callback=None):
        self.llamadas += 1
        self.textos.extend(texts)
        resultados = []
        for texto in texts:
            texto = texto.lower()
            if "sube" in texto:
                probs = {"positive": 0.8, "negative": 0.1, "neutral": 0.1}
                etiqueta = "positive"
            elif "crisis" in texto:
                probs = {"positive": 0.1, "negative": 0.8, "neutral": 0.1}
                etiqueta = "negative"
            else:
                probs = {"positive": 0.2, "negative": 0.2, "neutral": 0.6}
                etiqueta = "neutral"
            resultados.append(SentimentResult(etiqueta, probs[etiqueta], probs, self.backend_name))
        return resultados


def test_analyze_news_agrega_columnas():
    """El resultado incluye etiqueta, probabilidades y confianza."""
    df = pd.DataFrame(
        {
            "title": ["El peso sube", "Crisis en los mercados", "Informe trimestral"],
            "description": ["", "", ""],
        }
    )
    analyzer = _AnalyzerFalso()
    resultado = analyze_news(df, analyzer=analyzer, cache=None, use_cache=False)

    assert list(resultado["sentiment_label"]) == ["positive", "negative", "neutral"]
    assert resultado["sentiment_label_es"].tolist() == ["Positiva", "Negativa", "Neutral"]
    assert resultado["p_positive"].iloc[0] == pytest.approx(0.8)
    assert resultado["sentiment_confidence"].iloc[0] == pytest.approx(0.8)
    assert resultado["sentiment_score"].iloc[0] == pytest.approx(0.7)
    assert (resultado["sentiment_score"].abs() <= 1).all()


def test_analyze_news_vacio():
    """Un DataFrame vacío conserva las columnas esperadas."""
    resultado = analyze_news(pd.DataFrame(columns=["title"]), analyzer=_AnalyzerFalso(), use_cache=False)
    assert resultado.empty
    assert "sentiment_label" in resultado.columns


def test_analyze_news_sin_titulo_lanza_error():
    with pytest.raises(SentimentError):
        analyze_news(pd.DataFrame({"texto": ["x"]}), analyzer=_AnalyzerFalso(), use_cache=False)


# ---------------------------------------------------------------------------
# Caché
# ---------------------------------------------------------------------------
def test_sentiment_cache_roundtrip(tmp_path):
    """La caché guarda y recupera resultados desde CSV."""
    ruta = tmp_path / "cache.csv"
    cache = SentimentCache(path=ruta, model_name="fake-model")
    resultado = SentimentResult(
        "positive", 0.9, {"positive": 0.9, "negative": 0.05, "neutral": 0.05}, "fake"
    )
    cache.put("hash-1", resultado, text_sample="El peso sube")
    cache.save()

    nueva = SentimentCache(path=ruta, model_name="fake-model")
    recuperado = nueva.get("hash-1")
    assert recuperado is not None
    assert recuperado["label"] == "positive"
    assert recuperado["p_positive"] == pytest.approx(0.9)
    # Otro modelo no debe reutilizar la caché.
    assert SentimentCache(path=ruta, model_name="otro-modelo").get("hash-1") is None


def test_analyze_news_usa_cache(tmp_path):
    """La segunda ejecución no vuelve a llamar al modelo."""
    df = pd.DataFrame({"title": ["El peso sube", "Crisis en los mercados"], "description": ["", ""]})
    analyzer = _AnalyzerFalso()
    cache = SentimentCache(path=tmp_path / "cache.csv", model_name="fake-model")

    analyze_news(df, analyzer=analyzer, cache=cache, use_cache=True)
    assert analyzer.llamadas == 1

    analyzer.llamadas = 0
    analyze_news(df, analyzer=analyzer, cache=cache, use_cache=True)
    assert analyzer.llamadas == 0
