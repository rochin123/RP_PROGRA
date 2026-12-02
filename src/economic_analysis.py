"""Análisis económico y estadístico de la relación sentimiento-mercado.

Se calculan tres cosas que suelen pedirse en un trabajo de Economía:

1. **Correlación de Pearson**: mide la relación *lineal* entre el sentimiento
   diario y el rendimiento del índice. Va de -1 a +1.
2. **Correlación de Spearman**: mide la relación *monótona* usando rangos; es
   más robusta ante valores atípicos y no exige normalidad.
3. **Regresión lineal simple** por mínimos cuadrados ordinarios (MCO):
   ``rendimiento_t = alpha + beta * sentimiento_t + error_t``.
   Se reportan beta, R², error estándar, valor p e intervalo de confianza.
   Opcionalmente se usan errores estándar robustos a heterocedasticidad y
   autocorrelación (Newey-West), habituales en series de tiempo financieras.

Además se calculan **correlaciones con rezagos**: ¿el sentimiento de ayer se
relaciona con el rendimiento de hoy? ¿O al revés?

ADVERTENCIA METODOLÓGICA (importante para la defensa académica):
una correlación, aunque sea estadísticamente significativa, **no demuestra
causalidad**. Puede haber variables omitidas, causalidad inversa (el mercado
también genera noticias), coincidencia o problemas de selección de la muestra.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from config import settings
from src.utils import get_logger

logger = get_logger(__name__)


class AnalysisError(RuntimeError):
    """Error controlado del análisis estadístico."""


@dataclass
class CorrelationResult:
    """Resultado de una correlación."""

    method: str
    coefficient: float
    p_value: float
    n_observations: int
    significant: bool
    interpretation: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "coefficient": self.coefficient,
            "p_value": self.p_value,
            "n_observations": self.n_observations,
            "significant": self.significant,
            "interpretation": self.interpretation,
        }


@dataclass
class RegressionResult:
    """Resultado de una regresión lineal simple."""

    slope: float
    intercept: float
    r_squared: float
    p_value_slope: float
    std_error_slope: float
    conf_int_low: float
    conf_int_high: float
    n_observations: int
    robust_errors: bool = False
    interpretation: str = ""
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "slope": self.slope,
            "intercept": self.intercept,
            "r_squared": self.r_squared,
            "p_value_slope": self.p_value_slope,
            "std_error_slope": self.std_error_slope,
            "conf_int_low": self.conf_int_low,
            "conf_int_high": self.conf_int_high,
            "n_observations": self.n_observations,
            "robust_errors": self.robust_errors,
            "interpretation": self.interpretation,
            "extra": self.extra,
        }


# ---------------------------------------------------------------------------
# Preparación de pares válidos
# ---------------------------------------------------------------------------
def _clean_pairs(
    x: pd.Series | np.ndarray | list[float],
    y: pd.Series | np.ndarray | list[float],
    min_observations: int = settings.MIN_OBSERVATIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Empareja dos series, elimina nulos y valida el tamaño mínimo."""
    x_series = pd.Series(x, dtype="float64") if not isinstance(x, pd.Series) else x.astype("float64")
    y_series = pd.Series(y, dtype="float64") if not isinstance(y, pd.Series) else y.astype("float64")

    frame = pd.DataFrame({"x": x_series.reset_index(drop=True), "y": y_series.reset_index(drop=True)})
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()

    if len(frame) < min_observations:
        raise AnalysisError(
            f"Se necesitan al menos {min_observations} observaciones válidas y hay {len(frame)}."
        )
    if frame["x"].nunique() < 2 or frame["y"].nunique() < 2:
        raise AnalysisError(
            "Alguna de las series es constante; no se puede calcular una correlación."
        )
    return frame["x"].to_numpy(), frame["y"].to_numpy()


# ---------------------------------------------------------------------------
# Correlaciones
# ---------------------------------------------------------------------------
def _strength_label(coefficient: float) -> str:
    """Describe la magnitud de una correlación en palabras."""
    magnitude = abs(coefficient)
    if magnitude < 0.1:
        return "prácticamente nula"
    if magnitude < 0.3:
        return "débil"
    if magnitude < 0.5:
        return "moderada"
    if magnitude < 0.7:
        return "moderada a fuerte"
    return "fuerte"


def pearson_correlation(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    min_observations: int = settings.MIN_OBSERVATIONS,
    alpha: float = settings.ALPHA,
) -> CorrelationResult:
    """Correlación de Pearson con su valor p (prueba bilateral)."""
    x_values, y_values = _clean_pairs(x, y, min_observations)

    # scipy >= 1.14 devuelve un objeto; versiones anteriores, una tupla.
    result = stats.pearsonr(x_values, y_values)
    coefficient = float(result.statistic) if hasattr(result, "statistic") else float(result[0])
    p_value = float(result.pvalue) if hasattr(result, "pvalue") else float(result[1])

    significant = bool(p_value < alpha)
    direction = "positiva" if coefficient >= 0 else "negativa"
    interpretation = (
        f"Correlación de Pearson {direction} {_strength_label(coefficient)} "
        f"(r = {coefficient:.3f}, p = {p_value:.4f}, n = {len(x_values)}). "
        + ("Es estadísticamente significativa al 5 %." if significant else "No es estadísticamente significativa al 5 %.")
    )
    return CorrelationResult("Pearson", coefficient, p_value, len(x_values), significant, interpretation)


def spearman_correlation(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    min_observations: int = settings.MIN_OBSERVATIONS,
    alpha: float = settings.ALPHA,
) -> CorrelationResult:
    """Correlación de Spearman (basada en rangos) con su valor p."""
    x_values, y_values = _clean_pairs(x, y, min_observations)

    result = stats.spearmanr(x_values, y_values)
    coefficient = float(result.statistic) if hasattr(result, "statistic") else float(result[0])
    p_value = float(result.pvalue) if hasattr(result, "pvalue") else float(result[1])

    significant = bool(p_value < alpha)
    direction = "positiva" if coefficient >= 0 else "negativa"
    interpretation = (
        f"Correlación de Spearman {direction} {_strength_label(coefficient)} "
        f"(rho = {coefficient:.3f}, p = {p_value:.4f}, n = {len(x_values)}). "
        "Spearman evalúa relaciones monótonas y es menos sensible a valores atípicos."
    )
    return CorrelationResult("Spearman", coefficient, p_value, len(x_values), significant, interpretation)


# ---------------------------------------------------------------------------
# Regresión lineal
# ---------------------------------------------------------------------------
def linear_regression(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    robust_errors: bool = True,
    min_observations: int = settings.MIN_OBSERVATIONS,
) -> RegressionResult:
    """Regresión lineal simple por MCO: ``y = alpha + beta * x + error``.

    Args:
        x: variable explicativa (sentimiento diario, entre -1 y +1).
        y: variable dependiente (rendimiento porcentual del índice).
        robust_errors: usa errores estándar Newey-West (HAC), recomendables en
            series de tiempo. Con pocas observaciones se recomienda dejarlo en
            ``True`` pero interpretar con cautela.
        min_observations: mínimo de pares válidos.

    Returns:
        ``RegressionResult`` con pendiente, intercepto, R², error estándar,
        valor p e intervalo de confianza al 95 %.
    """
    try:
        import statsmodels.api as sm
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise AnalysisError(
            "statsmodels no está instalado. Ejecuta `pip install -r requirements.txt`."
        ) from exc

    x_values, y_values = _clean_pairs(x, y, min_observations)

    design = sm.add_constant(x_values, has_constant="add")
    model = sm.OLS(y_values, design)

    # Newey-West: corrige heterocedasticidad y autocorrelación. El número de
    # rezagos se limita para que no supere el tamaño de la muestra.
    max_lags = max(1, int(np.floor(4 * (len(y_values) / 100.0) ** (2.0 / 9.0))))
    max_lags = min(max_lags, max(1, len(y_values) // 4))

    try:
        if robust_errors:
            fitted = model.fit(cov_type="HAC", cov_kwds={"maxlags": max_lags})
        else:
            fitted = model.fit()
    except Exception as exc:  # pragma: no cover - depende de statsmodels
        raise AnalysisError(f"No se pudo estimar la regresión: {exc}") from exc

    conf_int = fitted.conf_int(alpha=settings.ALPHA)
    slope = float(fitted.params[1])
    p_value = float(fitted.pvalues[1])
    r_squared = float(fitted.rsquared)
    std_error = float(fitted.bse[1])

    direction = "positiva" if slope >= 0 else "negativa"
    interpretation = (
        f"Por cada punto adicional del índice de sentimiento (en la escala -1 a +1), "
        f"el rendimiento diario esperado cambia en {slope:.3f} puntos porcentuales "
        f"(relación {direction}). R² = {r_squared:.3f}, es decir, el sentimiento explica "
        f"aproximadamente {r_squared * 100:.1f} % de la variación diaria observada. "
        f"Valor p de la pendiente = {p_value:.4f}."
    )

    return RegressionResult(
        slope=slope,
        intercept=float(fitted.params[0]),
        r_squared=r_squared,
        p_value_slope=p_value,
        std_error_slope=std_error,
        conf_int_low=float(conf_int[1][0]),
        conf_int_high=float(conf_int[1][1]),
        n_observations=len(y_values),
        robust_errors=robust_errors,
        interpretation=interpretation,
        extra={
            "f_statistic": float(fitted.fvalue) if fitted.fvalue is not None else float("nan"),
            "aic": float(fitted.aic),
            "max_lags_hac": max_lags if robust_errors else 0,
        },
    )


# ---------------------------------------------------------------------------
# Rezagos
# ---------------------------------------------------------------------------
def lagged_correlations(
    data: pd.DataFrame,
    sentiment_column: str = "sentiment_index",
    return_column: str = "return_pct",
    max_lag: int = settings.MAX_LAG_DAYS,
    min_observations: int = settings.MIN_OBSERVATIONS_LAG,
) -> pd.DataFrame:
    """Correlación entre el sentimiento y el rendimiento con distintos rezagos.

    Interpretación de cada fila (``lag = k``):
        * se correlaciona el sentimiento de ``t - k`` con el rendimiento de ``t``.
        * ``k = 0``: misma sesión.
        * ``k > 0``: el sentimiento *precede* al rendimiento (¿anticipa?).
        * ``k < 0`` (si ``max_lag_negative``): el rendimiento precede al sentimiento.

    Con ``max_lag`` positivo se exploran rezagos de 0 a ``max_lag``. Para ver si
    el mercado anticipa a las noticias se puede usar un ``max_lag`` negativo.

    Returns:
        DataFrame con columnas ``lag``, ``correlation``, ``p_value``,
        ``n_observations`` y ``significant``.
    """
    if data is None or data.empty:
        raise AnalysisError("No hay datos para calcular correlaciones con rezagos.")
    for column in (sentiment_column, return_column):
        if column not in data.columns:
            raise AnalysisError(f"Falta la columna '{column}' en los datos.")

    frame = data[[sentiment_column, return_column]].copy()
    frame[sentiment_column] = pd.to_numeric(frame[sentiment_column], errors="coerce")
    frame[return_column] = pd.to_numeric(frame[return_column], errors="coerce")

    rows: list[dict[str, object]] = []
    lags = range(0, max_lag + 1) if max_lag >= 0 else range(max_lag, 1)

    for lag in lags:
        if lag == 0:
            x = frame[sentiment_column]
            y = frame[return_column]
        elif lag > 0:
            # Sentimiento de hace k días contra el rendimiento de hoy.
            x = frame[sentiment_column].shift(lag)
            y = frame[return_column]
        else:
            # El rendimiento de hace k días contra el sentimiento de hoy.
            x = frame[sentiment_column]
            y = frame[return_column].shift(-lag)

        pair = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < min_observations or pair["x"].nunique() < 2:
            rows.append(
                {
                    "lag": lag,
                    "correlation": float("nan"),
                    "p_value": float("nan"),
                    "n_observations": int(len(pair)),
                    "significant": False,
                }
            )
            continue

        result = stats.pearsonr(pair["x"].to_numpy(), pair["y"].to_numpy())
        coefficient = float(result.statistic) if hasattr(result, "statistic") else float(result[0])
        p_value = float(result.pvalue) if hasattr(result, "pvalue") else float(result[1])
        rows.append(
            {
                "lag": lag,
                "correlation": coefficient,
                "p_value": p_value,
                "n_observations": int(len(pair)),
                "significant": bool(p_value < settings.ALPHA),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Análisis completo
# ---------------------------------------------------------------------------
def run_economic_analysis(
    merged: pd.DataFrame,
    sentiment_column: str = "sentiment_index",
    return_column: str = "return_pct",
    max_lag: int = settings.MAX_LAG_DAYS,
    min_observations: int = settings.MIN_OBSERVATIONS,
) -> dict[str, object]:
    """Ejecuta correlaciones, regresión y rezagos sobre el dataset unido.

    Devuelve un diccionario serializable (apto para JSON) con los resultados y
    una interpretación en lenguaje natural. Si no hay datos suficientes, el
    diccionario incluye ``"error"`` en lugar de lanzar una excepción, para que
    el dashboard pueda mostrar un aviso amable.
    """
    result: dict[str, object] = {
        "n_observations": int(len(merged)) if merged is not None else 0,
        "analysis": {},
        "error": None,
    }

    if merged is None or merged.empty:
        result["error"] = "No hay observaciones para analizar."
        return result

    missing = [column for column in (sentiment_column, return_column) if column not in merged.columns]
    if missing:
        result["error"] = f"Faltan columnas en el dataset: {', '.join(missing)}."
        return result

    data = merged.dropna(subset=[sentiment_column, return_column]).copy()
    result["n_observations"] = int(len(data))

    if len(data) < min_observations:
        result["error"] = (
            f"Se necesitan al menos {min_observations} sesiones con noticias para un análisis "
            f"estadístico mínimamente robusto y solo hay {len(data)}."
        )
        return result

    try:
        pearson = pearson_correlation(
            data[sentiment_column], data[return_column], min_observations=min_observations
        )
        spearman = spearman_correlation(
            data[sentiment_column], data[return_column], min_observations=min_observations
        )
        regression = linear_regression(
            data[sentiment_column],
            data[return_column],
            robust_errors=True,
            min_observations=min_observations,
        )
        lags = lagged_correlations(
            data,
            sentiment_column=sentiment_column,
            return_column=return_column,
            max_lag=max_lag,
            min_observations=min(settings.MIN_OBSERVATIONS_LAG, max(3, len(data) // 3)),
        )
    except AnalysisError as exc:
        result["error"] = str(exc)
        return result
    except Exception as exc:  # una serie problemática no debe tumbar el dashboard
        logger.exception("Fallo inesperado en el análisis estadístico")
        result["error"] = f"No se pudo completar el análisis estadístico: {exc}"
        return result

    result["analysis"] = {
        "pearson": pearson.to_dict(),
        "spearman": spearman.to_dict(),
        "regression": regression.to_dict(),
        "lags": lags.to_dict(orient="records"),
    }
    result["sample"] = {
        "start": str(pd.to_datetime(data["date"]).min().date()) if "date" in data.columns else None,
        "end": str(pd.to_datetime(data["date"]).max().date()) if "date" in data.columns else None,
        "mean_sentiment": float(data[sentiment_column].mean()),
        "mean_return_pct": float(data[return_column].mean()),
        "std_sentiment": float(data[sentiment_column].std(ddof=1)),
        "std_return_pct": float(data[return_column].std(ddof=1)),
    }
    result["interpretation"] = build_interpretation(result)
    return result


def build_interpretation(result: dict[str, object]) -> str:
    """Redacta una interpretación económica breve y prudente en español."""
    analysis = result.get("analysis", {})  # type: ignore[assignment]
    if not analysis:
        return "No hay resultados suficientes para interpretar."

    pearson = analysis["pearson"]  # type: ignore[index]
    regression = analysis["regression"]  # type: ignore[index]
    r = float(pearson["coefficient"])
    p = float(pearson["p_value"])
    n = int(pearson["n_observations"])
    beta = float(regression["slope"])
    r2 = float(regression["r_squared"])

    if p < settings.ALPHA:
        significance = (
            f"La relación es estadísticamente significativa (p = {p:.4f} < 0.05) en la muestra analizada."
        )
    else:
        significance = (
            f"La relación NO es estadísticamente significativa (p = {p:.4f} ≥ 0.05); "
            "no se puede descartar que sea producto del azar."
        )

    if abs(r) < 0.1:
        practical = "La asociación es muy débil, así que el sentimiento apenas aporta información sobre el rendimiento diario."
    elif r > 0:
        practical = (
            "La asociación es positiva: los días con sentimiento más favorable tienden a coincidir "
            "con rendimientos más altos del índice."
        )
    else:
        practical = (
            "La asociación es negativa: los días con sentimiento más favorable tienden a coincidir "
            "con rendimientos más bajos del índice. Esto puede reflejar anticipación del mercado "
            "(las buenas noticias ya estaban descontadas) o simple ruido muestral."
        )

    return (
        f"Con {n} sesiones con noticias, la correlación de Pearson entre el sentimiento diario y "
        f"el rendimiento del índice es r = {r:.3f}. {significance} {practical} "
        f"La regresión estima una pendiente de {beta:.3f} puntos porcentuales por unidad de "
        f"sentimiento, con R² = {r2:.3f}: el sentimiento explica alrededor de {r2 * 100:.1f} % "
        "de la variación diaria. Recuerda que correlación no implica causalidad: puede haber "
        "variables omitidas, causalidad inversa (el mercado genera noticias) o coincidencia."
    )
