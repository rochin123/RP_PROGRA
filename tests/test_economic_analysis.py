"""Pruebas del análisis estadístico sentimiento-mercado (sin internet)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import economic_analysis


# ---------------------------------------------------------------------------
# Correlaciones
# ---------------------------------------------------------------------------
def test_pearson_relacion_lineal_perfecta():
    x = np.arange(1, 11, dtype=float)
    y = 2 * x + 1
    result = economic_analysis.pearson_correlation(x, y)

    assert result.method == "Pearson"
    assert result.coefficient == pytest.approx(1.0)
    assert result.n_observations == 10
    assert result.significant is True
    assert "positiva" in result.interpretation


def test_spearman_relacion_monotona():
    x = np.arange(1, 11, dtype=float)
    y = np.exp(x)  # monótona, no lineal
    result = economic_analysis.spearman_correlation(x, y)
    assert result.coefficient == pytest.approx(1.0)
    assert result.n_observations == 10


def test_correlacion_con_pocas_observaciones_lanza_error():
    with pytest.raises(economic_analysis.AnalysisError):
        economic_analysis.pearson_correlation([1, 2, 3], [1, 2, 3])


def test_correlacion_con_serie_constante_lanza_error():
    with pytest.raises(economic_analysis.AnalysisError):
        economic_analysis.pearson_correlation([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], list(range(10)))


# ---------------------------------------------------------------------------
# Regresión
# ---------------------------------------------------------------------------
def test_regresion_lineal_recupera_pendiente():
    x = np.arange(1, 21, dtype=float)
    y = 1.5 * x - 2.0
    result = economic_analysis.linear_regression(x, y, robust_errors=False)

    assert result.slope == pytest.approx(1.5)
    assert result.intercept == pytest.approx(-2.0)
    assert result.r_squared == pytest.approx(1.0)
    assert result.n_observations == 20


def test_regresion_con_errores_robustos_no_falla():
    rng = np.random.default_rng(7)
    x = rng.normal(size=40)
    y = 0.4 * x + rng.normal(scale=0.8, size=40)
    result = economic_analysis.linear_regression(x, y, robust_errors=True)

    assert np.isfinite(result.slope)
    assert result.std_error_slope > 0
    assert result.robust_errors is True
    assert result.extra["max_lags_hac"] >= 1


def test_regresion_sin_suficientes_datos():
    with pytest.raises(economic_analysis.AnalysisError):
        economic_analysis.linear_regression([1, 2], [1, 2])


# ---------------------------------------------------------------------------
# Rezagos
# ---------------------------------------------------------------------------
def test_lagged_correlations_estructura():
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(
        {
            "date": pd.bdate_range("2026-01-01", periods=30),
            "sentiment_index": rng.normal(size=30),
            "return_pct": rng.normal(size=30),
        }
    )
    lags = economic_analysis.lagged_correlations(frame, max_lag=3)

    assert list(lags.columns) == [
        "lag",
        "correlation",
        "p_value",
        "n_observations",
        "significant",
    ]
    assert lags["lag"].tolist() == [0, 1, 2, 3]
    assert lags["n_observations"].iloc[0] == 30
    assert lags["n_observations"].iloc[-1] == 27


def test_lagged_correlations_sin_columnas():
    with pytest.raises(economic_analysis.AnalysisError):
        economic_analysis.lagged_correlations(pd.DataFrame({"x": [1, 2]}))


# ---------------------------------------------------------------------------
# Análisis completo
# ---------------------------------------------------------------------------
def _merged_sample(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    sentiment = rng.uniform(-1, 1, size=n)
    returns = 0.3 * sentiment + rng.normal(scale=0.8, size=n)
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2026-01-01", periods=n),
            "sentiment_index": sentiment,
            "return_pct": returns,
            "n_news": rng.integers(1, 8, size=n),
        }
    )


def test_run_economic_analysis_completo():
    result = economic_analysis.run_economic_analysis(_merged_sample(30))

    assert result["error"] is None
    assert result["n_observations"] == 30
    assert result["analysis"]["pearson"]["n_observations"] == 30
    assert "regression" in result["analysis"]
    assert "lags" in result["analysis"]
    assert "no implica causalidad" in result["interpretation"].lower()


def test_run_economic_analysis_muestra_insuficiente():
    result = economic_analysis.run_economic_analysis(_merged_sample(4))
    assert result["error"] is not None
    assert "al menos" in result["error"].lower()
    assert result["analysis"] == {}


def test_run_economic_analysis_sin_datos():
    result = economic_analysis.run_economic_analysis(pd.DataFrame())
    assert result["error"] == "No hay observaciones para analizar."
