"""Plotly chart builders using the AqarVision palette."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from app.config import CHART_SEQUENCE, COLORS


def _style(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Cairo, sans-serif", color=COLORS["ink"]),
        title=dict(font=dict(size=16, color=COLORS["ink"])),
        colorway=CHART_SEQUENCE, legend=dict(orientation="h", y=-0.15),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,200,.14)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,200,.14)", zeroline=False)
    return fig


def hbar(df: pd.DataFrame, x: str, y: str, title: str, x_label: str = "", color: str | None = None,
         height: int | None = None) -> go.Figure:
    d = df.sort_values(x, ascending=True)
    fig = px.bar(d, x=x, y=y, orientation="h", title=title, text_auto=".3s",
                 color_discrete_sequence=[color or COLORS["cyan"]],
                 labels={x: x_label or x, y: ""})
    fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
    return _style(fig, height or max(300, 26 * len(d) + 90))


def vbar(df: pd.DataFrame, x: str, y: str, title: str, y_label: str = "", color: str | None = None) -> go.Figure:
    fig = px.bar(df, x=x, y=y, title=title, text_auto=".3s",
                 color_discrete_sequence=[color or COLORS["cyan"]], labels={y: y_label or y, x: ""})
    fig.update_traces(marker_line_width=0)
    return _style(fig)


def donut(df: pd.DataFrame, names: str, values: str, title: str) -> go.Figure:
    fig = px.pie(df, names=names, values=values, hole=0.55, title=title, color_discrete_sequence=CHART_SEQUENCE)
    fig.update_traces(textinfo="percent+label")
    fig.update_layout(showlegend=False)
    return _style(fig)


def histogram(df: pd.DataFrame, col: str, title: str, x_label: str, log_x: bool = False, nbins: int = 40) -> go.Figure:
    d = df[df[col].notna()]
    if log_x:
        d = d[d[col] > 0]
    fig = px.histogram(d, x=col, nbins=nbins, log_x=log_x, title=title, labels={col: x_label},
                       color_discrete_sequence=[COLORS["cyan"]])
    fig.update_traces(marker_line_width=0)
    fig.update_layout(yaxis_title="Listings", bargap=0.04)
    return _style(fig)


def box(df: pd.DataFrame, x: str, y: str, title: str, y_label: str, log_y: bool = True) -> go.Figure:
    d = df[df[y].notna() & df[x].notna()]
    if log_y:
        d = d[d[y] > 0]
    fig = px.box(d, x=x, y=y, log_y=log_y, title=title, labels={y: y_label, x: ""},
                 color_discrete_sequence=[COLORS["cyan"]])
    fig.update_layout(xaxis_tickangle=-35)
    return _style(fig, 420)


def scatter(df: pd.DataFrame, x: str, y: str, color: str, title: str, hover: list[str]) -> go.Figure:
    d = df[df[x].notna() & df[y].notna()]
    fig = px.scatter(d, x=x, y=y, color=color, hover_data=hover, title=title, log_x=True, log_y=True,
                     color_discrete_sequence=CHART_SEQUENCE, opacity=0.75)
    return _style(fig, 420)


def price_range_chart(min_p: float, pred: float, max_p: float) -> go.Figure:
    pad = (max_p - min_p) * 0.10

    def m(v: float) -> str:
        return f"{v / 1e6:.2f}M"

    fig = go.Figure()
    # thin translucent track instead of a solid block
    fig.add_trace(go.Bar(x=[max_p - min_p], y=[0], base=[min_p], orientation="h", width=0.10,
                         marker=dict(color="rgba(34,211,238,.30)", line=dict(color=COLORS["cyan"], width=1)),
                         hoverinfo="skip", showlegend=False))
    # Min / Max ends
    fig.add_trace(go.Scatter(x=[min_p, max_p], y=[0, 0], mode="markers+text",
                             marker=dict(size=12, color=COLORS["cyan"], line=dict(color="#070B14", width=2)),
                             text=[f"Min<br>{m(min_p)}", f"Max<br>{m(max_p)}"], textposition="top center",
                             textfont=dict(color=COLORS["muted"], size=12), cliponaxis=False,
                             hovertemplate="EGP %{x:,.0f}<extra></extra>", showlegend=False))
    # Estimate (the highlighted point)
    fig.add_trace(go.Scatter(x=[pred], y=[0], mode="markers+text",
                             marker=dict(size=24, color=COLORS["amber"], line=dict(color="rgba(251,191,36,.35)", width=8)),
                             text=[f"Estimate<br><b>{m(pred)}</b>"], textposition="top center",
                             textfont=dict(color=COLORS["amber"], size=13), cliponaxis=False,
                             hovertemplate="EGP %{x:,.0f}<extra></extra>", showlegend=False))
    fig.update_layout(title="Estimated price range (EGP)", xaxis_title="EGP",
                      xaxis=dict(range=[min_p - pad, max_p + pad]),
                      yaxis=dict(visible=False, range=[-1, 1.6]))
    return _style(fig, 260)


def prob_bar(probs: dict[str, float], title: str, top_label: str) -> go.Figure:
    d = pd.DataFrame({"label": list(probs.keys()), "p": list(probs.values())}).sort_values("p")
    colors = [COLORS["amber"] if l == top_label else COLORS["cyan_soft"] for l in d["label"]]
    fig = go.Figure(go.Bar(x=d["p"], y=d["label"].str.replace("_", " ").str.title(), orientation="h",
                           marker_color=colors, text=[f"{v:.1%}" for v in d["p"]], textposition="outside"))
    fig.update_layout(title=title, xaxis=dict(range=[0, 1.12], tickformat=".0%"))
    return _style(fig, 60 * len(d) + 110)