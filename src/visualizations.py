"""Gráficas del dashboard con Plotly.

Cada función recibe datos ya procesados y devuelve una figura de Plotly lista
para mostrarse con ``st.plotly_chart``. Todas las funciones están preparadas
para datos vacíos: en ese caso devuelven una figura con un mensaje en lugar de
lanzar una excepción, de modo que el dashboard nunca se rompe por falta de datos.

Se usa ``plotly.graph_objects`` (y no ``plotly.express``) para controlar el
estilo, los colores y los ejes secundarios de forma explícita.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import settings

FONT_FAMILY = "Segoe UI, Roboto, Helvetica, Arial, sans-serif"


# ---------------------------------------------------------------------------
# Utilidades internas
# ---------------------------------------------------------------------------
def _empty_figure(message: str = "No hay datos suficientes para esta gráfica.") -> go.Figure:
    """Figura de aviso para cuando faltan datos."""
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 14, "color": settings.COLORS["neutral"]},
    )
    figure.update_layout(
        template=settings.PLOTLY_TEMPLATE,
        height=320,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
        xaxis={"visible": False},
        yaxis={"visible": False},
    )
    return figure


def _style(
    figure: go.Figure,
    title: str,
    height: int = 380,
    legend_orientation: str = "h",
) -> go.Figure:
    """Aplica el estilo común a todas las gráficas."""
    figure.update_layout(
        title={"text": title, "font": {"size": 16, "color": settings.COLORS["text"]}, "x": 0.01},
        template=settings.PLOTLY_TEMPLATE,
        height=height,
        font={"family": FONT_FAMILY, "size": 12, "color": settings.COLORS["text"]},
        margin={"l": 50, "r": 30, "t": 60, "b": 50},
        hovermode="x unified",
        legend={
            "orientation": legend_orientation,
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    figure.update_xaxes(showgrid=False, linecolor=settings.COLORS["grid"])
    figure.update_yaxes(gridcolor=settings.COLORS["grid"], zeroline=False)
    return figure


# ---------------------------------------------------------------------------
# 1. Distribución del sentimiento
# ---------------------------------------------------------------------------
def sentiment_donut(distribution: pd.DataFrame) -> go.Figure:
    """Dona con la proporción de noticias positivas, negativas y neutrales."""
    if distribution is None or distribution.empty:
        return _empty_figure("Aún no hay noticias clasificadas.")

    labels = distribution["sentiment_label"].tolist()
    values = distribution["n_news"].tolist()
    colors = [settings.COLORS.get(label, settings.COLORS["neutral"]) for label in labels]
    spanish = [settings.SENTIMENT_LABELS_ES.get(label, label) for label in labels]

    figure = go.Figure(
        go.Pie(
            labels=spanish,
            values=values,
            hole=0.62,
            marker={"colors": colors, "line": {"color": "#ffffff", "width": 2}},
            textinfo="label+percent",
            hovertemplate="%{label}<br>Noticias: %{value}<br>Porcentaje: %{percent}<extra></extra>",
            sort=False,
        )
    )
    total = int(sum(values))
    figure.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:12px'>noticias</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 20, "color": settings.COLORS["text"]},
    )
    return _style(figure, "Distribución del sentimiento", height=340)


# ---------------------------------------------------------------------------
# 2. Evolución histórica del sentimiento
# ---------------------------------------------------------------------------
def sentiment_timeline(daily: pd.DataFrame, smooth_window: int = 3) -> go.Figure:
    """Línea del índice de sentimiento diario y su media móvil."""
    if daily is None or daily.empty or "sentiment_index" not in daily.columns:
        return _empty_figure("No hay sentimiento diario calculado.")

    data = daily.copy()
    data["date"] = pd.to_datetime(data["date"])

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["sentiment_index"],
            mode="lines+markers",
            name="Sentimiento diario",
            line={"color": settings.COLORS["sentiment"], "width": 1.6},
            marker={"size": 5, "opacity": 0.6},
            hovertemplate="%{x|%d %b %Y}<br>Sentimiento: %{y:.3f}<extra></extra>",
        )
    )

    if smooth_window > 1 and len(data) >= smooth_window:
        figure.add_trace(
            go.Scatter(
                x=data["date"],
                y=data["sentiment_index"].rolling(smooth_window, min_periods=1).mean(),
                mode="lines",
                name=f"Media móvil ({smooth_window} sesiones)",
                line={"color": settings.COLORS["market"], "width": 2.5},
                hovertemplate="%{x|%d %b %Y}<br>Media: %{y:.3f}<extra></extra>",
            )
        )

    figure.add_hline(y=0, line_dash="dot", line_color=settings.COLORS["neutral"], line_width=1)
    figure.update_yaxes(range=[-1.05, 1.05], title="Índice de sentimiento (-1 a +1)")
    figure.update_xaxes(title=None)
    return _style(figure, "Evolución del sentimiento", height=380)


# ---------------------------------------------------------------------------
# 3. Volumen de noticias por tono
# ---------------------------------------------------------------------------
def news_volume_chart(daily: pd.DataFrame) -> go.Figure:
    """Barras apiladas con el número de noticias por tono y día."""
    if daily is None or daily.empty:
        return _empty_figure("No hay noticias por fecha.")

    data = daily.copy()
    data["date"] = pd.to_datetime(data["date"])

    figure = go.Figure()
    series = [
        ("n_positive", "Positivas", settings.COLORS["positive"]),
        ("n_neutral", "Neutrales", settings.COLORS["neutral"]),
        ("n_negative", "Negativas", settings.COLORS["negative"]),
    ]
    for column, name, color in series:
        if column in data.columns:
            figure.add_trace(
                go.Bar(
                    x=data["date"],
                    y=data[column],
                    name=name,
                    marker_color=color,
                    hovertemplate=f"{name}: %{{y}}<extra></extra>",
                )
            )

    figure.update_layout(barmode="stack", bargap=0.15)
    figure.update_yaxes(title="Noticias")
    return _style(figure, "Volumen de noticias por tono", height=340)


# ---------------------------------------------------------------------------
# 4. Rendimiento del índice
# ---------------------------------------------------------------------------
def market_performance_chart(prices: pd.DataFrame, index_label: str = "Índice") -> go.Figure:
    """Evolución del nivel del índice con área sombreada."""
    if prices is None or prices.empty or "close" not in prices.columns:
        return _empty_figure("No hay precios del índice.")

    data = prices.copy()
    data.index = pd.to_datetime(data.index)

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=data.index,
            y=data["close"],
            mode="lines",
            name=index_label,
            line={"color": settings.COLORS["market"], "width": 2.2},
            fill="tozeroy",
            fillcolor="rgba(251, 191, 36, 0.12)",
            hovertemplate="%{x|%d %b %Y}<br>Nivel: %{y:,.2f}<extra></extra>",
        )
    )

    # Línea horizontal en el nivel inicial, para ver si el periodo termina arriba o abajo.
    initial = float(data["close"].iloc[0])
    figure.add_hline(
        y=initial,
        line_dash="dot",
        line_color=settings.COLORS["neutral"],
        annotation_text=f"Inicio: {initial:,.2f}",
        annotation_position="bottom right",
    )

    figure.update_yaxes(title="Nivel del índice", rangemode="tozero")
    return _style(figure, f"Rendimiento de {index_label}", height=380)


def market_returns_chart(prices: pd.DataFrame, index_label: str = "Índice") -> go.Figure:
    """Barras de rendimiento diario, verdes los días positivos y rojas los negativos."""
    if prices is None or prices.empty or "return_pct" not in prices.columns:
        return _empty_figure("No hay rendimientos calculados.")

    data = prices.copy().sort_index()
    data = data.dropna(subset=["return_pct"])
    if data.empty:
        return _empty_figure("No hay rendimientos válidos.")

    colors = np.where(
        data["return_pct"] >= 0, settings.COLORS["positive"], settings.COLORS["negative"]
    ).tolist()

    figure = go.Figure(
        go.Bar(
            x=pd.to_datetime(data.index),
            y=data["return_pct"],
            marker_color=colors,
            name="Rendimiento diario",
            hovertemplate="%{x|%d %b %Y}<br>Rendimiento: %{y:.2f} %<extra></extra>",
        )
    )
    figure.add_hline(y=0, line_color=settings.COLORS["neutral"], line_width=1)
    figure.update_yaxes(title="Rendimiento diario (%)")
    figure.update_xaxes(title=None)
    return _style(figure, f"Rendimientos diarios de {index_label}", height=340)


# ---------------------------------------------------------------------------
# 5. Comparación sentimiento vs. mercado
# ---------------------------------------------------------------------------
def sentiment_vs_market_chart(merged: pd.DataFrame, index_label: str = "Índice") -> go.Figure:
    """Doble eje: sentimiento (línea) y rendimiento diario (barras)."""
    if merged is None or merged.empty:
        return _empty_figure("No hay sesiones con noticias y mercado para comparar.")

    data = merged.copy()
    data["date"] = pd.to_datetime(data["date"])

    figure = make_subplots(specs=[[{"secondary_y": True}]])

    bar_colors = np.where(data["return_pct"] >= 0, settings.COLORS["positive"], settings.COLORS["negative"])
    figure.add_trace(
        go.Bar(
            x=data["date"],
            y=data["return_pct"],
            name="Rendimiento diario (%)",
            marker_color=bar_colors.tolist(),
            opacity=0.45,
            hovertemplate="%{x|%d %b %Y}<br>Rendimiento: %{y:.2f} %<extra></extra>",
        ),
        secondary_y=True,
    )

    figure.add_trace(
        go.Scatter(
            x=data["date"],
            y=data["sentiment_index"],
            mode="lines+markers",
            name="Sentimiento",
            line={"color": settings.COLORS["sentiment"], "width": 2.4},
            marker={"size": 6},
            hovertemplate="%{x|%d %b %Y}<br>Sentimiento: %{y:.3f}<extra></extra>",
        ),
        secondary_y=False,
    )

    figure.update_yaxes(title_text="Sentimiento (-1 a +1)", range=[-1.05, 1.05], secondary_y=False)
    figure.update_yaxes(title_text=f"Rendimiento {index_label} (%)", secondary_y=True)
    return _style(figure, f"Sentimiento vs. rendimiento de {index_label}", height=420)


# ---------------------------------------------------------------------------
# 6. Diagrama de dispersión con recta ajustada
# ---------------------------------------------------------------------------
def scatter_sentiment_returns(
    merged: pd.DataFrame,
    regression: dict[str, object] | None = None,
    index_label: str = "Índice",
) -> go.Figure:
    """Dispersión sentimiento vs. rendimiento, con la recta de regresión."""
    if merged is None or merged.empty:
        return _empty_figure("No hay datos para la dispersión.")

    data = merged.dropna(subset=["sentiment_index", "return_pct"]).copy()
    if data.empty:
        return _empty_figure("No hay pares válidos de sentimiento y rendimiento.")

    colors = np.where(data["return_pct"] >= 0, settings.COLORS["positive"], settings.COLORS["negative"])
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=data["sentiment_index"],
            y=data["return_pct"],
            mode="markers",
            name="Sesiones",
            marker={
                "size": np.clip(data.get("n_news", pd.Series(3, index=data.index)).fillna(3) * 3 + 6, 6, 26),
                "color": colors.tolist(),
                "opacity": 0.75,
                "line": {"width": 1, "color": "#ffffff"},
            },
            customdata=np.stack(
                [
                    data["date"].dt.strftime("%d %b %Y") if "date" in data.columns else data.index.astype(str),
                    data.get("n_news", pd.Series(0, index=data.index)).fillna(0),
                ],
                axis=-1,
            ),
            hovertemplate=(
                "%{customdata[0]}<br>Sentimiento: %{x:.3f}<br>"
                "Rendimiento: %{y:.2f} %<br>Noticias: %{customdata[1]:.0f}<extra></extra>"
            ),
        )
    )

    if regression and regression.get("slope") is not None and not pd.isna(regression.get("slope")):
        x_line = np.linspace(float(data["sentiment_index"].min()), float(data["sentiment_index"].max()), 50)
        y_line = float(regression["intercept"]) + float(regression["slope"]) * x_line
        figure.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="Recta de regresión",
                line={"color": settings.COLORS["text"], "width": 2, "dash": "dash"},
                hoverinfo="skip",
            )
        )

        r_value = None
        if "r_squared" in regression:
            r_value = float(regression["r_squared"]) ** 0.5
        annotation = (
            f"β = {float(regression['slope']):.3f}<br>"
            f"R² = {float(regression.get('r_squared', float('nan'))):.3f}"
        )
        figure.add_annotation(
            text=annotation,
            x=0.02,
            y=0.98,
            xref="paper",
            yref="paper",
            showarrow=False,
            align="left",
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor=settings.COLORS["grid"],
            font={"size": 12},
        )

    figure.add_hline(y=0, line_dash="dot", line_color=settings.COLORS["neutral"], line_width=1)
    figure.update_xaxes(title="Sentimiento diario (-1 a +1)", range=[-1.05, 1.05])
    figure.update_yaxes(title=f"Rendimiento de {index_label} (%)")
    return _style(figure, "Dispersión: sentimiento vs. rendimiento", height=420)


# ---------------------------------------------------------------------------
# 7. Correlaciones con rezagos
# ---------------------------------------------------------------------------
def lag_correlation_chart(lags: pd.DataFrame) -> go.Figure:
    """Barras de correlación por rezago, marcando los significativos."""
    if lags is None or lags.empty:
        return _empty_figure("No hay suficientes observaciones para calcular rezagos.")

    data = lags.copy()
    colors = [
        settings.COLORS["positive"] if value >= 0 else settings.COLORS["negative"]
        for value in data["correlation"].fillna(0)
    ]
    labels = [
        f"{int(lag)}" + (" *" if significant else "")
        for lag, significant in zip(data["lag"], data["significant"])
    ]

    figure = go.Figure(
        go.Bar(
            x=labels,
            y=data["correlation"],
            marker_color=colors,
            text=[f"{value:.3f}" if pd.notna(value) else "n/d" for value in data["correlation"]],
            textposition="outside",
            hovertemplate=(
                "Rezago: %{x}<br>Correlación: %{y:.3f}<br>"
                "p-valor: %{customdata[0]:.4f}<br>n: %{customdata[1]}<extra></extra>"
            ),
            customdata=np.stack([data["p_value"], data["n_observations"]], axis=-1),
        )
    )
    figure.add_hline(y=0, line_color=settings.COLORS["neutral"], line_width=1)
    figure.update_xaxes(title="Rezago en sesiones (sentimiento t-k vs. rendimiento t)")
    figure.update_yaxes(title="Correlación de Pearson", range=[-1, 1])
    return _style(
        figure,
        "Correlación con rezagos (* = significativa al 5 %)",
        height=360,
    )


# ---------------------------------------------------------------------------
# 8. Sentimiento por categoría
# ---------------------------------------------------------------------------
def category_sentiment_chart(news: pd.DataFrame, top_n: int = 8) -> go.Figure:
    """Tono promedio de las noticias por categoría de Expansión."""
    if news is None or news.empty or "category" not in news.columns:
        return _empty_figure("No hay categorías para analizar.")

    data = news.dropna(subset=["sentiment_score", "category"]).copy()
    if data.empty:
        return _empty_figure("No hay noticias clasificadas con categoría.")

    grouped = (
        data.groupby("category")
        .agg(mean_score=("sentiment_score", "mean"), n_news=("sentiment_score", "size"))
        .sort_values("n_news", ascending=False)
        .head(top_n)
        .sort_values("mean_score")
    )

    colors = [
        settings.COLORS["positive"] if value >= 0.05
        else settings.COLORS["negative"] if value <= -0.05
        else settings.COLORS["neutral"]
        for value in grouped["mean_score"]
    ]

    figure = go.Figure(
        go.Bar(
            x=grouped["mean_score"],
            y=grouped.index,
            orientation="h",
            marker_color=colors,
            text=[f"{value:+.2f} ({int(n)})" for value, n in zip(grouped["mean_score"], grouped["n_news"])],
            textposition="outside",
            hovertemplate="%{y}<br>Tono medio: %{x:.3f}<extra></extra>",
        )
    )
    figure.update_xaxes(title="Tono medio (p_positiva - p_negativa)", range=[-1, 1])
    return _style(figure, "Sentimiento por categoría (nº de noticias)", height=380)


# ---------------------------------------------------------------------------
# 9. Indicador tipo velocímetro
# ---------------------------------------------------------------------------
def sentiment_gauge(value: float) -> go.Figure:
    """Velocímetro con el sentimiento medio del periodo (de -1 a +1)."""
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(value) if value is not None and not pd.isna(value) else 0.0,
            number={"font": {"size": 40}, "valueformat": ".2f"},
            gauge={
                "axis": {"range": [-1, 1], "tickvals": [-1, -0.5, 0, 0.5, 1]},
                "bar": {"color": settings.COLORS["sentiment"], "thickness": 0.25},
                "steps": [
                    {"range": [-1, -0.2], "color": "rgba(220, 38, 38, 0.18)"},
                    {"range": [-0.2, 0.2], "color": "rgba(100, 116, 139, 0.15)"},
                    {"range": [0.2, 1], "color": "rgba(22, 163, 74, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": settings.COLORS["text"], "width": 2},
                    "thickness": 0.75,
                    "value": float(value) if value is not None and not pd.isna(value) else 0.0,
                },
            },
        )
    )
    figure.update_layout(
        template=settings.PLOTLY_TEMPLATE,
        height=230,
        margin={"l": 20, "r": 20, "t": 30, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return figure


# ---------------------------------------------------------------------------
# 10. Noticias por hora de publicación
# ---------------------------------------------------------------------------
def publication_hour_chart(news: pd.DataFrame) -> go.Figure:
    """Histograma de noticias según la hora local de publicación.

    Ayuda a discutir el momento en que la información llega al mercado.
    """
    if news is None or news.empty or "published_local" not in news.columns:
        return _empty_figure("No hay horas de publicación disponibles.")

    hours = pd.to_datetime(news["published_local"], errors="coerce").dt.hour.dropna()
    if hours.empty:
        return _empty_figure("No hay horas de publicación disponibles.")

    counts = hours.value_counts().sort_index()
    figure = go.Figure(
        go.Bar(
            x=[f"{int(hour):02d}:00" for hour in counts.index],
            y=counts.values,
            marker_color=settings.COLORS["sentiment"],
            hovertemplate="Hora: %{x}<br>Noticias: %{y}<extra></extra>",
        )
    )
    figure.update_xaxes(title="Hora local (CDMX)")
    figure.update_yaxes(title="Noticias")
    return _style(figure, "Momento de publicación de las noticias", height=320)
