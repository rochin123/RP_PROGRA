"""Pruebas del módulo de recopilación de noticias."""

from __future__ import annotations

import pytest
import requests

from src import news_collector
from src.utils import strip_html, normalize_text


def test_parse_feed_extrae_campos(sample_rss_bytes, collected_at):
    """El parser debe obtener titulares, enlaces, fechas y categorías."""
    df = news_collector.parse_feed(
        sample_rss_bytes, "Expansión México", "https://example.com/rss", collected_at=collected_at
    )

    assert not df.empty
    assert {"title", "url", "published_utc", "description", "category"} <= set(df.columns)
    assert df["source"].eq("Expansión México").all()
    assert df["published_utc"].dt.tz is not None
    # El feed de prueba tiene 5 entradas y una es duplicada.
    assert len(df) == 4


def test_parse_feed_elimina_duplicados_por_titular(sample_rss_bytes):
    """Dos titulares iguales con distinta capitalización son la misma noticia."""
    df = news_collector.parse_feed(sample_rss_bytes, "Expansión México", "https://example.com/rss")
    titulos = df["title"].str.lower().tolist()
    assert titulos.count("el peso mexicano sube tras el acuerdo comercial") == 1


def test_parse_feed_limpia_html(sample_rss_bytes):
    """Las descripciones no deben conservar etiquetas HTML."""
    df = news_collector.parse_feed(sample_rss_bytes, "Expansión México", "https://example.com/rss")
    descripcion = df.loc[df["title"].str.contains("Crisis"), "description"].iloc[0]
    assert "<p>" not in descripcion
    assert "<b>" not in descripcion
    assert "pérdidas" in descripcion


def test_parse_feed_usa_content_encoded(sample_rss_bytes):
    """Si no hay <description>, se usa <content:encoded>."""
    df = news_collector.parse_feed(sample_rss_bytes, "Expansión México", "https://example.com/rss")
    fila = df.loc[df["title"].str.contains("Desplome"), "description"].iloc[0]
    assert "incertidumbre" in fila


def test_parse_feed_sin_entradas_lanza_error():
    """Un XML válido pero sin noticias debe producir un error controlado."""
    vacio = b"<?xml version='1.0'?><rss version='2.0'><channel></channel></rss>"
    with pytest.raises(news_collector.NewsCollectionError):
        news_collector.parse_feed(vacio, "Fuente", "https://example.com/rss")


def test_parse_feed_marca_noticia_sin_fecha(collected_at):
    """Una entrada sin fecha se conserva, pero se marca ``date_missing``."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Prueba</title>
      <item>
        <title>Noticia sin fecha de publicación</title>
        <link>https://example.com/sin-fecha</link>
        <description>Texto de prueba.</description>
      </item>
    </channel></rss>"""
    df = news_collector.parse_feed(
        xml.encode("utf-8"), "Expansión México", "https://example.com/rss", collected_at=collected_at
    )
    assert len(df) == 1
    assert bool(df["date_missing"].iloc[0]) is True
    assert df["published_utc"].iloc[0] == collected_at


def test_parse_feed_excluye_categoria_publicitaria():
    """Las piezas patrocinadas no deben entrar al análisis de sentimiento."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Prueba</title>
      <item>
        <title>Contenido patrocinado</title>
        <link>https://example.com/ad</link>
        <category>Bespoke ad</category>
        <pubDate>Wed, 02 Dec 2026 15:00:00 GMT</pubDate>
      </item>
      <item>
        <title>Noticia real de mercados</title>
        <link>https://example.com/nota</link>
        <category>Mercados</category>
        <pubDate>Wed, 02 Dec 2026 15:00:00 GMT</pubDate>
      </item>
    </channel></rss>"""
    df = news_collector.parse_feed(
        xml.encode("utf-8"), "Expansión México", "https://example.com/rss"
    )
    assert len(df) == 1
    assert df["title"].iloc[0] == "Noticia real de mercados"


def test_fetch_feed_xml_maneja_error_de_red(monkeypatch):
    """Un fallo de conexión se convierte en NewsCollectionError."""

    class SesionRota:
        def get(self, *args, **kwargs):
            raise requests.ConnectionError("sin conexión")

        def close(self):
            pass

    with pytest.raises(news_collector.NewsCollectionError):
        news_collector.fetch_feed_xml("https://example.com/rss", session=SesionRota())


def test_collect_news_continua_si_un_feed_falla(monkeypatch, sample_rss_bytes):
    """Si una fuente falla, las demás deben seguir procesándose."""
    llamadas = {"n": 0}

    def falso_fetch(url, timeout=30, session=None):
        llamadas["n"] += 1
        if "roto" in url:
            raise news_collector.NewsCollectionError("feed caído")
        return sample_rss_bytes

    monkeypatch.setattr(news_collector, "fetch_feed_xml", falso_fetch)

    feeds = {"Buena": "https://example.com/rss", "Rota": "https://example.com/roto"}
    df = news_collector.collect_news(feeds=feeds)

    assert llamadas["n"] == 2
    assert len(df) == 4


def test_collect_news_devuelve_vacio_si_todo_falla(monkeypatch):
    """Si todas las fuentes fallan, se devuelve un DataFrame vacío con columnas."""

    def siempre_falla(*args, **kwargs):
        raise news_collector.NewsCollectionError("caído")

    monkeypatch.setattr(news_collector, "fetch_feed_xml", siempre_falla)
    df = news_collector.collect_news(feeds={"A": "https://a", "B": "https://b"})

    assert df.empty
    assert "title" in df.columns


def test_collect_news_raise_on_error(monkeypatch):
    """Con raise_on_error=True la excepción se propaga."""

    def siempre_falla(*args, **kwargs):
        raise news_collector.NewsCollectionError("caído")

    monkeypatch.setattr(news_collector, "fetch_feed_xml", siempre_falla)
    with pytest.raises(news_collector.NewsCollectionError):
        news_collector.collect_news(feeds={"A": "https://a"}, raise_on_error=True)


def test_historico_guarda_y_deduplica(tmp_path, sample_rss_bytes):
    """El histórico conserva las noticias y no duplica al guardar dos veces."""
    ruta = tmp_path / "news.csv"
    df = news_collector.parse_feed(sample_rss_bytes, "Expansión México", "https://example.com/rss")

    primero = news_collector.save_news_history(df, path=ruta)
    segundo = news_collector.save_news_history(df, path=ruta)

    assert len(primero) == 4
    assert len(segundo) == 4
    assert ruta.exists()

    recargado = news_collector.load_news_history(ruta)
    assert len(recargado) == 4
    assert recargado["published_utc"].dt.tz is not None


def test_deduplicate_news_por_enlace():
    """Dos noticias con el mismo enlace se consideran duplicadas."""
    import pandas as pd

    df = pd.DataFrame(
        {
            "news_id": ["a", "b"],
            "title": ["Titular uno", "Titular dos"],
            "url": ["https://x/1", "https://x/1"],
            "guid": ["g1", "g2"],
            "published_utc": pd.to_datetime(["2026-12-01", "2026-12-02"], utc=True),
        }
    )
    resultado = news_collector.deduplicate_news(df)
    assert len(resultado) == 1
    # Se conserva la más reciente.
    assert resultado.iloc[0]["title"] == "Titular dos"


def test_strip_html_y_normalize_text():
    """Utilidades de limpieza de texto."""
    assert strip_html("<p>Hola <b>mundo</b></p>") == "Hola mundo"
    assert strip_html(None) == ""
    assert normalize_text("  El AÑO 2026, ¡récord! ") == "el ano 2026 record"
