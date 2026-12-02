"""Configuración compartida de las pruebas.

Aquí se definen:
    * la ruta raíz del proyecto para poder importar ``config`` y ``src``;
    * un feed RSS **sintético** (datos de juguete, no noticias reales) para
      probar el parser sin internet;
    * DataFrames de ejemplo para las pruebas de procesamiento y estadística.

Ninguna prueba realiza peticiones HTTP ni descarga modelos de Hugging Face.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Feed RSS de juguete
# ---------------------------------------------------------------------------
SAMPLE_RSS = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:content="http://purl.org/rss/1.0/modules/content/"
     xmlns:dc="http://purl.org/dc/elements/1.1/">
  <channel>
    <title>Expansión (fixture de prueba)</title>
    <link>https://expansion.mx</link>
    <description>Feed sintético para pruebas automatizadas</description>
    <language>es-mx</language>
    <item>
      <title>El peso mexicano sube tras el acuerdo comercial</title>
      <link>https://example.com/nota-1</link>
      <description>La moneda nacional gana terreno frente al dólar.</description>
      <category>Economía</category>
      <pubDate>Wed, 02 Dec 2026 15:00:00 GMT</pubDate>
      <guid isPermaLink="false">guid-1</guid>
      <dc:creator>Redacción</dc:creator>
    </item>
    <item>
      <title>EL PESO MEXICANO SUBE TRAS EL ACUERDO COMERCIAL</title>
      <link>https://example.com/nota-1-duplicada</link>
      <description>Copia del mismo titular con mayúsculas distintas.</description>
      <category>Economía</category>
      <pubDate>Wed, 02 Dec 2026 15:05:00 GMT</pubDate>
      <guid isPermaLink="false">guid-1b</guid>
    </item>
    <item>
      <title>Crisis en el sector energético golpea a Pemex</title>
      <link>https://example.com/nota-2</link>
      <description><![CDATA[<p>La empresa reporta <b>pérdidas</b> y recortes de empleo.</p>]]></description>
      <category>Empresas</category>
      <pubDate>Tue, 01 Dec 2026 18:30:00 GMT</pubDate>
      <guid isPermaLink="false">guid-2</guid>
    </item>
    <item>
      <title>Banco de México mantiene la tasa de interés sin cambios</title>
      <link>https://example.com/nota-3</link>
      <description>El banco central decidió mantener el nivel actual.</description>
      <category>Mercados</category>
      <pubDate>Mon, 30 Nov 2026 14:00:00 GMT</pubDate>
      <guid isPermaLink="false">guid-3</guid>
    </item>
    <item>
      <title>Desplome de las acciones tecnológicas en Wall Street</title>
      <link>https://example.com/nota-4</link>
      <content:encoded><![CDATA[<p>Los índices caen con fuerza por la incertidumbre.</p>]]></content:encoded>
      <category>Mercados</category>
      <pubDate>Sun, 29 Nov 2026 22:15:00 GMT</pubDate>
      <guid isPermaLink="false">guid-4</guid>
    </item>
  </channel>
</rss>
"""


@pytest.fixture()
def sample_rss_bytes() -> bytes:
    """Feed RSS sintético en bytes, tal como llegaría de la red."""
    return SAMPLE_RSS.encode("utf-8")


@pytest.fixture()
def collected_at() -> datetime:
    """Fecha 'de recolección' fija para que las pruebas sean deterministas."""
    return datetime(2026, 12, 2, 20, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# DataFrames de ejemplo
# ---------------------------------------------------------------------------
@pytest.fixture()
def sample_news() -> pd.DataFrame:
    """Noticias ya clasificadas, distribuidas en varias fechas."""
    rows = [
        ("n1", "El peso sube y el mercado celebra", "positive", 0.9, 0.05, 0.05, "2026-11-24 15:00"),
        ("n2", "Crisis energética golpea a Pemex", "negative", 0.05, 0.9, 0.05, "2026-11-24 18:00"),
        ("n3", "Banco de México mantiene tasas", "neutral", 0.2, 0.2, 0.6, "2026-11-25 14:00"),
        ("n4", "Récord histórico en la bolsa", "positive", 0.85, 0.05, 0.10, "2026-11-25 16:00"),
        ("n5", "Desplome de tecnológicas en Wall Street", "negative", 0.05, 0.88, 0.07, "2026-11-26 15:30"),
        ("n6", "Inflación cede ligeramente en noviembre", "positive", 0.7, 0.1, 0.2, "2026-11-26 16:00"),
        ("n7", "Incertidumbre por aranceles comerciales", "negative", 0.1, 0.75, 0.15, "2026-11-27 13:00"),
        ("n8", "Empleo crece en el norte del país", "positive", 0.8, 0.1, 0.1, "2026-11-27 17:00"),
        ("n9", "La BMV cierra sin cambios relevantes", "neutral", 0.25, 0.25, 0.5, "2026-11-30 14:30"),
        ("n10", "Deuda pública preocupa a analistas", "negative", 0.1, 0.8, 0.1, "2026-11-30 19:00"),
        ("n11", "Acuerdo comercial impulsa la inversión", "positive", 0.9, 0.05, 0.05, "2026-12-01 15:00"),
        ("n12", "El mercado anticipa recorte de tasas", "neutral", 0.3, 0.3, 0.4, "2026-12-01 20:00"),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "news_id", "title", "sentiment_label", "p_positive", "p_negative",
            "p_neutral", "published_utc",
        ],
    )
    df["description"] = ""
    df["url"] = [f"https://example.com/{nid}" for nid in df["news_id"]]
    df["source"] = "Expansión México"
    df["category"] = ["Mercados", "Empresas", "Mercados", "Mercados", "Mercados", "Economía",
                      "Economía", "Economía", "Mercados", "Economía", "Economía", "Mercados"]
    df["author"] = "Redacción"
    df["published_utc"] = pd.to_datetime(df["published_utc"], utc=True)
    df["collected_utc"] = pd.Timestamp("2026-12-02 20:00", tz="UTC")
    df["guid"] = df["news_id"]
    df["sentiment_label_es"] = df["sentiment_label"].map(
        {"positive": "Positiva", "negative": "Negativa", "neutral": "Neutral"}
    )
    df["sentiment_score"] = df["p_positive"] - df["p_negative"]
    df["sentiment_confidence"] = df[["p_positive", "p_negative", "p_neutral"]].max(axis=1)
    df["sentiment_backend"] = "lexicon"
    df["sentiment_model"] = "lexicon-es-finance-v1"
    df["sentiment_input"] = df["title"]
    return df


@pytest.fixture()
def sample_prices() -> pd.DataFrame:
    """Precios diarios sintéticos con 30 sesiones y rendimientos calculados."""
    from src.market_data import compute_daily_returns

    dates = pd.bdate_range("2026-10-23", periods=30)
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.normal(0, 1.0, len(dates)))
    prices = pd.DataFrame(
        {
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, len(dates)),
        },
        index=dates,
    )
    return compute_daily_returns(prices)


@pytest.fixture()
def merged_dataset(sample_news: pd.DataFrame, sample_prices: pd.DataFrame) -> pd.DataFrame:
    """Dataset unido de sentimiento y mercado, listo para el análisis."""
    from src.data_processor import build_analysis_dataset

    _, _, merged = build_analysis_dataset(sample_news, sample_prices)
    return merged
