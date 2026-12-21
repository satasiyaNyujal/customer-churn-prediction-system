"""Reusable UI styles, KPI cards, and Plotly visualization helpers."""

from __future__ import annotations

import html
import plotly.graph_objects as go
import streamlit as st

PRIMARY = "#4F46E5"
PRIMARY_SOFT = "#EEF2FF"
SLATE = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
GREEN = "#059669"
GREEN_SOFT = "#ECFDF5"
AMBER = "#D97706"
AMBER_SOFT = "#FFFBEB"
RED = "#DC2626"
RED_SOFT = "#FEF2F2"

COLOR_CHURN_MAP = {"No": "#10B981", "Yes": "#EF4444"}


def inject_custom_css() -> None:
    """Apply clean, modern SaaS dashboard styling."""
    st.markdown(
        """
        <style>
        /* Layout & typography */
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem;
        }

        /* Hero Banner */
        .hero-card {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #312E81 100%);
            color: #FFFFFF;
            padding: 1.65rem 2rem;
            border-radius: 16px;
            margin-bottom: 1.35rem;
            box-shadow: 0 8px 24px -10px rgba(15, 23, 42, 0.35);
        }
        .hero-kicker {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #A5B4FC;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }
        .hero-subtitle {
            color: #CBD5E1;
            font-size: 0.95rem;
            margin: 0;
            max-width: 760px;
        }
        .pill-row {
            margin-top: 0.95rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
        }
        .hero-pill {
            display: inline-block;
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #F1F5F9;
            padding: 0.24rem 0.72rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }

        /* KPI Cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        .kpi-card:hover {
            box-shadow: 0 6px 18px -6px rgba(15, 23, 42, 0.09);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.4rem;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }
        .kpi-sub {
            font-size: 0.8rem;
            color: #64748B;
            margin-top: 0.35rem;
        }
        .kpi-sub-red { color: #DC2626; font-weight: 600; }
        .kpi-sub-green { color: #059669; font-weight: 600; }
        .kpi-sub-amber { color: #D97706; font-weight: 600; }
        .kpi-sub-indigo { color: #4F46E5; font-weight: 600; }

        /* Section headers */
        .section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.1rem 1.35rem;
            margin-bottom: 1rem;
        }
        .insight-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #4F46E5;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.65rem;
        }
        .insight-card.risk { border-left-color: #DC2626; }
        .insight-card.safe { border-left-color: #059669; }
        .insight-card.warn { border-left-color: #D97706; }
        .insight-title {
            font-size: 0.9rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.2rem;
        }
        .insight-body {
            font-size: 0.83rem;
            color: #475569;
            margin: 0;
            line-height: 1.45;
        }

        /* Risk Badges */
        .risk-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.32rem 0.85rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .risk-high { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }
        .risk-medium { background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }
        .risk-low { background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }

        /* Action Cards */
        .action-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.6rem;
        }
        .action-title {
            font-size: 0.88rem;
            font-weight: 700;
            color: #1E293B;
            margin-bottom: 0.18rem;
        }
        .action-desc {
            font-size: 0.82rem;
            color: #475569;
            margin: 0;
            line-height: 1.4;
        }

        /* Sidebar branding */
        .sidebar-brand {
            padding: 0.35rem 0 0.9rem 0;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 0.9rem;
        }
        .sidebar-brand-title {
            font-size: 1.05rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.25;
        }
        .sidebar-brand-sub {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 0.15rem;
        }

        /* Tidy buttons */
        .stButton > button[kind="primary"] {
            border-radius: 10px;
            font-weight: 600;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 1rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(kicker: str, title: str, subtitle: str, pills: list[str] | None = None) -> None:
    pills_html = ""
    if pills:
        inner = "".join(f'<span class="hero-pill">{html.escape(p)}</span>' for p in pills)
        pills_html = f'<div class="pill-row">{inner}</div>'
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-kicker">{html.escape(kicker)}</div>
            <div class="hero-title">{html.escape(title)}</div>
            <p class="hero-subtitle">{html.escape(subtitle)}</p>
            {pills_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", tone: str = "muted") -> None:
    cls_map = {
        "red": "kpi-sub-red",
        "green": "kpi-sub-green",
        "amber": "kpi-sub-amber",
        "indigo": "kpi-sub-indigo",
        "muted": "",
    }
    sub_cls = cls_map.get(tone, "")
    sub_html = f'<div class="kpi-sub {sub_cls}">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight(title: str, body: str, tone: str = "indigo") -> None:
    tone_cls = {"risk": "risk", "safe": "safe", "warn": "warn"}.get(tone, "")
    st.markdown(
        f"""
        <div class="insight-card {tone_cls}">
            <div class="insight-title">{html.escape(title)}</div>
            <p class="insight-body">{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge(tier: str) -> str:
    cls = {"High": "risk-high", "Medium": "risk-medium", "Low": "risk-low"}.get(tier, "risk-low")
    dot = {"High": "●", "Medium": "●", "Low": "●"}.get(tier, "●")
    return f'<span class="risk-badge {cls}">{dot} {html.escape(tier)} Churn Risk</span>'


def style_plotly(fig: go.Figure, height: int = 340, title: str | None = None) -> go.Figure:
    """Apply consistent crisp styling to any Plotly figure."""
    layout_kwargs: dict = dict(
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B", size=12),
        margin=dict(l=20, r=20, t=48 if title else 24, b=24),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    if title is not None:
        layout_kwargs["title"] = dict(
            text=f"<b>{title}</b>",
            font=dict(size=14, color="#0F172A"),
            x=0.0,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1", zeroline=False)
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1", zeroline=False)
    return fig


def make_gauge_chart(probability: float, threshold: float = 0.50) -> go.Figure:
    """Create a crisp 0–100% churn probability gauge."""
    pct = probability * 100
    bar_color = RED if probability >= 0.60 else (AMBER if probability >= 0.30 else GREEN)

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40, "color": "#0F172A"}},
            title={"text": "<b>Predicted Churn Probability</b>", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": "#F1F5F9",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 30], "color": "#D1FAE5"},
                    {"range": [30, 60], "color": "#FEF3C7"},
                    {"range": [60, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 3},
                    "thickness": 0.85,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=275,
        margin=dict(l=25, r=25, t=42, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif"),
    )
    return fig
