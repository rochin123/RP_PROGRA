"""Pruebas de la descarga y el cálculo de rendimientos de mercado.

No se conecta a internet: ``yfinance`` se sustituye por una función de juguete.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import market_data


def _fake_prices(periods: int = 25, start: str = "2026-01-02") -> pd.DataFrame:
    """Precios sintéticos con columnas OHLCV y un índice de días hábiles."""
    dates = pd.bdate_range(start, periods=periods)
    close = 100.0 + np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            "open": close - 0.4,
            "high": close + 0.8,
            "low": close - 0.8,
            "close": close,
            "volume": np.full(periods, 1_000_000),
        },
        index=dates,
    )


# ---------------------------------------------------------------------------
# Rendimientos
# ---------------------------------------------------------------------------
def test_compute_daily_returns_calcula_porcentajes():
    """El rendimiento diario debe ser ((cierre_t / cierre_t-1) - 1) * 100."""
    dates = pd.bdate_range("2026-01-05", periods=4)
    prices = pd.DataFrame(
        {"close": [100.0, 110.0, 99.0, 99.0]},
        index=dates,
    )

    result = market_data.compute_daily_returns(prices)

    assert np.isnan(result["return_pct"].iloc[0])
    assert result["return_pct"].iloc[1] == pytest.approx(10.0)
    assert result["return_pct"].iloc[2] == pytest.approx(-10.0)
    assert result["return_pct"].iloc[3] == pytest.approx(0.0)
    assert result["cumulative_return"].iloc[-1] == pytest.approx(-1.0)
    assert result["drawdown"].min() == pytest.approx(-10.0)


def test_compute_daily_returns_exige_precios():
    with pytest.raises(market_data.MarketDataError):
        market_data.compute_daily_returns(pd.DataFrame())
    with pytest.raises(market_data.MarketDataError):
        market_data.compute_daily_returns(pd.DataFrame({"close": [1.0]}))


def test_summarize_market():
    prices = market_data.compute_daily_returns(_fake_prices(30))
    summary = market_data.summarize_market(prices, label="Índice de prueba")

    assert summary["trading_days"] == 30
    assert summary["start_price"] == pytest.approx(100.0)
    assert summary["end_price"] == pytest.approx(129.0)
    assert summary["total_return_pct"] == pytest.approx(29.0)
    assert np.isfinite(summary["annual_volatility_pct"])
    assert summary["best_day_pct"] >= summary["worst_day_pct"]


# ---------------------------------------------------------------------------
# Columnas de yfinance
# ---------------------------------------------------------------------------
def test_flatten_columns_multiindex():
    columns = pd.MultiIndex.from_tuples(
        [("Open", "^GSPC"), ("High", "^GSPC"), ("Low", "^GSPC"), ("Close", "^GSPC"), ("Volume", "^GSPC")]
    )
    raw = pd.DataFrame([[1, 2, 0.5, 1.5, 100]], columns=columns)
    flat = market_data._flatten_columns(raw)
    assert list(flat.columns) == ["open", "high", "low", "close", "volume"]


# ---------------------------------------------------------------------------
# Caché y errores de red
# ---------------------------------------------------------------------------
def test_get_market_data_descarga_y_luego_usa_cache(tmp_path, monkeypatch):
    """La segunda llamada no debe volver a descargar si la caché es reciente."""
    calls: list[tuple] = []

    def fake_download(ticker, start, end, **kwargs):
        calls.append((ticker, start, end))
        return _fake_prices(25, start="2026-01-02")

    monkeypatch.setattr(market_data, "download_prices", fake_download)

    first = market_data.get_market_data(
        "^TEST",
        start="2026-01-05",
        end="2026-01-30",
        cache_dir=tmp_path,
        ttl_hours=100,
    )
    assert not first.empty
    assert len(calls) == 1
    assert (tmp_path / "prices_TEST.csv").exists()

    second = market_data.get_market_data(
        "^TEST",
        start="2026-01-05",
        end="2026-01-30",
        cache_dir=tmp_path,
        ttl_hours=100,
    )
    assert len(calls) == 1
    assert len(second) == len(first)


def test_get_market_data_usa_cache_si_la_descarga_falla(tmp_path, monkeypatch):
    """Ante un fallo de red, se devuelve la caché anterior en lugar de romperse."""
    monkeypatch.setattr(
        market_data,
        "download_prices",
        lambda *args, **kwargs: _fake_prices(25, start="2026-01-02"),
    )
    first = market_data.get_market_data(
        "^TEST", start="2026-01-05", end="2026-01-30", cache_dir=tmp_path, ttl_hours=100
    )
    assert not first.empty

    def broken_download(*args, **kwargs):
        raise market_data.MarketDataError("sin conexión")

    monkeypatch.setattr(market_data, "download_prices", broken_download)
    second = market_data.get_market_data(
        "^TEST",
        start="2026-01-05",
        end="2026-01-30",
        cache_dir=tmp_path,
        force_refresh=True,
    )
    assert len(second) == len(first)


def test_get_market_data_valida_rango(tmp_path, monkeypatch):
    monkeypatch.setattr(
        market_data, "download_prices", lambda *args, **kwargs: _fake_prices(25)
    )
    with pytest.raises(market_data.MarketDataError):
        market_data.get_market_data("^TEST", start="2026-02-01", end="2026-01-01", cache_dir=tmp_path)


def test_error_controlado_sin_datos(tmp_path, monkeypatch):
    def empty_download(*args, **kwargs):
        raise market_data.MarketDataError("yfinance no devolvió datos")

    monkeypatch.setattr(market_data, "download_prices", empty_download)
    with pytest.raises(market_data.MarketDataError):
        market_data.get_market_data("^NOPE", start="2026-01-01", end="2026-01-30", cache_dir=tmp_path)
