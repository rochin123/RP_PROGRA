"""Paquete con la lógica del Monitor de sentimiento en noticias financieras.

Módulos:
    * ``news_collector``    -> descarga y limpieza de noticias RSS.
    * ``sentiment_analyzer``-> clasificación con Transformers (y respaldo léxico).
    * ``market_data``       -> precios y rendimientos con yfinance.
    * ``data_processor``    -> unión por fecha e indicador diario.
    * ``economic_analysis`` -> correlaciones, regresión y rezagos.
    * ``visualizations``    -> gráficas de Plotly.
    * ``pipeline``          -> flujo completo y CLI.
    * ``utils``             -> limpieza, hashes, CSV y logging.
"""

from __future__ import annotations

__all__ = [
    "news_collector",
    "sentiment_analyzer",
    "market_data",
    "data_processor",
    "economic_analysis",
    "visualizations",
    "pipeline",
    "utils",
]
