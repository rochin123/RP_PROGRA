"""Pruebas del procesamiento de fechas, indicador diario y unión de datos."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import data_processor


def _scored_news() -> pd.DataFrame:
    """Noticias ya clasificadas, con fechas UTC y columnas mínimas."""
    return pd.DataFrame(
        {
            "title": ["Sube el mercado", "Crisis energética", "Sin cambios", "Buen dato"],
            "sentiment_label": ["positive", "negative", "neutral", "positive"],
            "p_positive": [0.8, 0.1, 0.2, 0.7],
            "p_negative": [0.1, 0.8, 0.2, 0.1],
            "p_neutral": [0.1, 0.1, 0.6, 0.2],
            "sentiment_confidence": [0.8, 0.8, 0.6, 0.7],
            "sentiment_score": [0.7, -0.7, 0.0, 0.6],
            "published_utc": pd.to_datetime(
                [
                    "2026-01-05 15:00",
                    "2026-01-05 18:00",
                    "2026-01-06 14:00",
                    "2026-01-06 16:00",
                ],
                utc=True,
            ),
            "date_missing": [False, False, False, False],
        }
    )


def test_assign_provisional_after_close_y_finde():
    local = pd.Series(
        pd.to_datetime(
            ["2026-01-09 16:00", "2026-01-10 10:00", "2026-01-12 10:00"]
        ).tz_localize("America/Mexico_City")
    )
    result = data_processor.assign_provisional_trading_date(local)
    assert result.iloc[0].date() == pd.Timestamp("2026-01-12").date()  # viernes tras cierre
    assert result.iloc[1].date() == pd.Timestamp("2026-01-12").date()  # sábado
    assert result.iloc[2].date() == pd.Timestamp("2026-01-12").date()  # lunes antes del cierre


def test_align_to_trading_days_fuera_de_rango():
    trading = pd.bdate_range("2026-01-02", "2026-01-09")
    dates = pd.Series(pd.to_datetime(["2026-01-01", "2026-01-05", "2026-01-10"]))
    aligned = data_processor.align_to_trading_days(dates, trading)

    assert pd.isna(aligned.iloc[0])
    assert aligned.iloc[1].date() == pd.Timestamp("2026-01-05").date()
    assert pd.isna(aligned.iloc[2])


def test_prepare_news_dataset_marca_sin_fecha():
    news = _scored_news()
    news.loc[0, "date_missing"] = True
    prices = pd.DataFrame(
        {"close": [100.0, 101.0, 102.0]},
        index=pd.bdate_range("2026-01-05", periods=3),
    )
    prepared = data_processor.prepare_news_dataset(news, prices)

    assert "published_local" in prepared.columns
    assert "trading_date" in prepared.columns
    assert pd.isna(prepared.loc[0, "trading_date"])
    assert prepared.loc[1, "trading_date"].date() == pd.Timestamp("2026-01-05").date()


def test_compute_daily_sentiment_formula_y_porcentajes():
    news = _scored_news()
    news["trading_date"] = pd.to_datetime(
        ["2026-01-05", "2026-01-05", "2026-01-06", "2026-01-06"]
    )
    daily = data_processor.compute_daily_sentiment(news)

    assert len(daily) == 2
    first = daily.iloc[0]
    assert first["n_news"] == 2
    assert first["n_positive"] == 1
    assert first["n_negative"] == 1
    assert first["sentiment_index"] == pytest.approx(0.0)
    assert first["pct_positive"] == pytest.approx(50.0)
    assert first["pct_negative"] == pytest.approx(50.0)
    assert first["pct_neutral"] == pytest.approx(0.0)

    second = daily.iloc[1]
    assert second["sentiment_index"] == pytest.approx(0.5)
    assert second["pct_positive"] == pytest.approx(50.0)
    assert second["pct_neutral"] == pytest.approx(50.0)


def test_compute_daily_sentiment_sin_trading_date_lanza_vacio():
    news = _scored_news()
    news["trading_date"] = pd.NaT
    daily = data_processor.compute_daily_sentiment(news)
    assert daily.empty
    assert "sentiment_index" in daily.columns


def test_merge_sentiment_market():
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-01-05", "2026-01-06"]),
            "sentiment_index": [0.2, -0.4],
            "n_news": [5, 3],
            "pct_positive": [60.0, 20.0],
            "pct_negative": [40.0, 60.0],
            "pct_neutral": [0.0, 20.0],
        }
    )
    prices = pd.DataFrame(
        {"close": [100.0, 102.0], "return_pct": [np.nan, 2.0]},
        index=pd.to_datetime(["2026-01-05", "2026-01-06"]),
    )
    merged = data_processor.merge_sentiment_market(daily, prices)

    assert list(merged["date"]) == list(pd.to_datetime(["2026-01-05", "2026-01-06"]))
    assert merged["close"].tolist() == [100.0, 102.0]
    assert merged["return_pct"].iloc[1] == pytest.approx(2.0)
    assert "pct_positive" in merged.columns


def test_filter_by_date_range_con_zona_horaria():
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2026-01-05 10:00", "2026-01-06 10:00", "2026-01-07 10:00"]
            ).tz_localize("America/Mexico_City"),
            "value": [1, 2, 3],
        }
    )
    filtered = data_processor.filter_by_date_range(
        frame, start="2026-01-06", end="2026-01-06"
    )
    assert len(filtered) == 1
    assert filtered["value"].iloc[0] == 2
