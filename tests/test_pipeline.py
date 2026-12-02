"""Pruebas de integración del pipeline y de la persistencia local."""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import settings
from src import pipeline


def test_json_safe_convierte_tipos_y_no_finitos():
    data = {
        "entero": np.int64(3),
        "flotante": np.float64(0.5),
        "infinito": float("inf"),
        "nan": float("nan"),
        "booleano": np.bool_(True),
        "fecha": pd.Timestamp("2026-01-02"),
        "nulo": pd.NaT,
    }
    safe = pipeline._json_safe(data)
    assert safe["entero"] == 3
    assert safe["flotante"] == 0.5
    assert safe["infinito"] is None
    assert safe["nan"] is None
    assert safe["booleano"] is True
    assert safe["fecha"].startswith("2026-01-02")
    assert safe["nulo"] is None


def test_guardar_y_recargar_resultados(tmp_path, monkeypatch):
    """El dashboard puede abrir sin internet usando los CSV guardados."""
    monkeypatch.setattr(settings, "PROCESSED_NEWS_FILE", tmp_path / "news_scored.csv")
    monkeypatch.setattr(settings, "DAILY_SENTIMENT_FILE", tmp_path / "daily.csv")
    monkeypatch.setattr(settings, "MERGED_DATASET_FILE", tmp_path / "merged.csv")
    monkeypatch.setattr(settings, "PROCESSED_PRICES_FILE", tmp_path / "prices.csv")
    monkeypatch.setattr(settings, "ANALYSIS_RESULTS_FILE", tmp_path / "analysis.json")

    news = pd.DataFrame(
        {
            "title": ["Noticia positiva"],
            "sentiment_label": ["positive"],
            "sentiment_confidence": [0.9],
            "p_positive": [0.9],
            "p_negative": [0.05],
            "p_neutral": [0.05],
            "sentiment_score": [0.85],
            "published_utc": pd.to_datetime(["2026-01-05 15:00"], utc=True),
            "published_local": pd.to_datetime(["2026-01-05 09:00"]).tz_localize(
                "America/Mexico_City"
            ),
            "trading_date": pd.to_datetime(["2026-01-05"]),
            "date_missing": [False],
            "url": ["https://example.com/nota"],
            "category": ["Mercados"],
        }
    )
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-05"]),
            "n_news": [1],
            "sentiment_index": [1.0],
            "pct_positive": [100.0],
            "pct_negative": [0.0],
            "pct_neutral": [0.0],
        }
    )
    prices = pd.DataFrame(
        {
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
            "volume": [1000],
            "return_pct": [np.nan],
        },
        index=pd.to_datetime(["2026-01-05"]),
    )
    merged = daily.copy()
    merged["close"] = 100.0
    merged["return_pct"] = np.nan

    result = pipeline.PipelineResult(
        news=news,
        daily_sentiment=daily,
        prices=prices,
        merged=merged,
        analysis={"n_observations": 1, "analysis": {}, "error": "muestra pequeña"},
        coverage={"n_news": 1},
        meta={"index_name": "IPC México", "ticker": "^MXX"},
    )
    pipeline._save_result(result)

    loaded = pipeline.load_latest_results()
    assert loaded is not None
    assert len(loaded.news) == 1
    assert loaded.news["title"].iloc[0] == "Noticia positiva"
    assert loaded.prices["close"].iloc[-1] == 100.0
    assert loaded.meta["ticker"] == "^MXX"
