"""Customer Churn Prediction System — Streamlit Application."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from src.data_utils import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURE_DISPLAY_NAMES,
    METRICS_PATH,
    MODEL_PATH,
    RAW_FEATURE_COLUMNS,
    SERVICE_ADDON_COLUMNS,
    TENURE_LABELS,
    generate_recommendations,
    load_clean_data,
    load_raw_data,
    prepare_model_input,
    risk_tier,
)
from src.train import train_and_save
from src.ui_components import (
    AMBER,
    COLOR_CHURN_MAP,
    GREEN,
    PRIMARY,
    RED,
    SLATE,
    inject_custom_css,
    make_gauge_chart,
    render_hero,
    render_insight,
    render_kpi_card,
    render_risk_badge,
    style_plotly,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_data() -> tuple[pd.DataFrame, pd.DataFrame, int]:
    raw_df = load_raw_data(DATA_PATH)
    clean_df, imputed_count = load_clean_data(DATA_PATH)
    return raw_df, clean_df, imputed_count


@st.cache_resource(show_spinner=False)
def get_model_and_metrics() -> tuple[Any, dict[str, Any]]:
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        with st.spinner("Training churn prediction models for the first time..."):
            train_and_save(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, metrics


def compute_local_impacts(
    model: Any,
    customer: dict[str, Any],
    baseline_profile: dict[str, Any],
    base_prob: float,
) -> pd.DataFrame:
    """Measure each raw feature's probability impact vs. the training baseline profile."""
    rows = []
    meta = []
    for col in RAW_FEATURE_COLUMNS:
        # Skip dependent service features when disabled so comparisons stay realistic
        if col == "MultipleLines" and customer.get("PhoneService") == "No":
            continue
        if col in SERVICE_ADDON_COLUMNS and customer.get("InternetService") == "No":
            continue
        if customer.get(col) == baseline_profile.get(col):
            continue
        alt = dict(customer)
        alt[col] = baseline_profile[col]
        rows.append(alt)
        meta.append((col, customer[col], baseline_profile[col]))

    if not rows:
        return pd.DataFrame(columns=["Feature", "Value", "ImpactPct", "Direction"])

    alt_df = pd.DataFrame(rows)
    alt_probs = model.predict_proba(prepare_model_input(alt_df))[:, 1]

    records = []
    for (col, val, _), alt_p in zip(meta, alt_probs):
        delta_pct = (base_prob - float(alt_p)) * 100.0
        if abs(delta_pct) < 0.05:
            continue
        label = FEATURE_DISPLAY_NAMES.get(col, col)
        val_str = f"{val:.0f}" if col == "tenure" else (
            f"${val:,.2f}" if col in ("MonthlyCharges", "TotalCharges") else (
                ("Yes" if int(val) == 1 else "No") if col == "SeniorCitizen" else str(val)
            )
        )
        records.append(
            {
                "Feature": f"{label} = {val_str}",
                "Value": val_str,
                "ImpactPct": round(delta_pct, 2),
                "AbsImpact": abs(delta_pct),
                "Direction": "Increases Risk" if delta_pct > 0 else "Reduces Risk",
            }
        )

    if not records:
        return pd.DataFrame(columns=["Feature", "Value", "ImpactPct", "Direction"])

    res = pd.DataFrame(records).sort_values("AbsImpact", ascending=False).head(10)
    return res.sort_values("ImpactPct", ascending=True)


def churn_rate_table(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate churn rate, count, and churned count by a categorical column."""
    agg = (
        df.groupby(group_col, observed=True)
        .agg(
            Customers=("ChurnBinary", "size"),
            Churned=("ChurnBinary", "sum"),
            ChurnRate=("ChurnBinary", "mean"),
            AvgMonthly=("MonthlyCharges", "mean"),
        )
        .reset_index()
    )
    agg["ChurnRatePct"] = agg["ChurnRate"] * 100
    agg["Retained"] = agg["Customers"] - agg["Churned"]
    return agg


# ---------------------------------------------------------------------------
# Load Resources
# ---------------------------------------------------------------------------
raw_df, clean_df, imputed_count = get_data()
model, metrics = get_model_and_metrics()
best_name = metrics["best_model"]
best_stats = metrics["models"][best_name]


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">📉 Customer Churn<br>Prediction System</div>
            <div class="sidebar-brand-sub">Telco Retention Analytics &amp; ML</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "Overview & KPIs",
            "Exploratory Analysis",
            "Predict Customer Churn",
            "Batch Scoring",
            "Model Performance",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.caption("**ACTIVE MODEL**")
    st.markdown(f"**{best_name}**")
    c1, c2 = st.columns(2)
    c1.metric("ROC-AUC", f"{best_stats['roc_auc']:.3f}")
    c2.metric("CV AUC", f"{best_stats['cv_roc_auc_mean']:.3f}")

    st.markdown("---")
    st.caption("**DATASET SNAPSHOT**")
    st.write(f"• **{len(clean_df):,}** customers · **{len(RAW_FEATURE_COLUMNS)}** features")
    st.write(f"• **{clean_df['ChurnBinary'].mean()*100:.2f}%** overall churn rate")
    st.write(f"• Trained: `{metrics['trained_at']}`")


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW & KPIs
# ---------------------------------------------------------------------------
if page == "Overview & KPIs":
    render_hero(
        "Retention Intelligence Platform",
        "Customer Churn Prediction System",
        "Monitor customer churn drivers, explore behavioral segments, score individual accounts in real time, and prioritize proactive retention campaigns using machine learning.",
        pills=[
            f"{len(clean_df):,} Customers",
            f"Best Model: {best_name}",
            f"Holdout ROC-AUC: {best_stats['roc_auc']:.3f}",
            f"Optimal F1 Threshold: {metrics['optimal_f1_threshold']:.2f}",
        ],
    )

    total_customers = len(clean_df)
    churned_df = clean_df[clean_df["ChurnBinary"] == 1]
    retained_df = clean_df[clean_df["ChurnBinary"] == 0]
    churn_rate = len(churned_df) / total_customers * 100
    rev_at_risk = churned_df["MonthlyCharges"].sum()
    avg_monthly_churn = churned_df["MonthlyCharges"].mean()
    avg_monthly_stay = retained_df["MonthlyCharges"].mean()
    avg_tenure_churn = churned_df["tenure"].mean()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Customers",
            f"{total_customers:,}",
            f"{len(retained_df):,} retained · {len(churned_df):,} churned",
            "indigo",
        )
    with k2:
        render_kpi_card(
            "Overall Churn Rate",
            f"{churn_rate:.2f}%",
            f"Avg churn tenure: {avg_tenure_churn:.1f} mo",
            "red",
        )
    with k3:
        render_kpi_card(
            "Avg Monthly Charge",
            f"${clean_df['MonthlyCharges'].mean():,.2f}",
            f"Churned: ${avg_monthly_churn:,.2f} vs Stay: ${avg_monthly_stay:,.2f}",
            "amber",
        )
    with k4:
        render_kpi_card(
            "Monthly Revenue Churned",
            f"${rev_at_risk:,.0f}",
            f"~${rev_at_risk*12:,.0f} annualized exposure",
            "red",
        )

    st.write("")
    col_a, col_b = st.columns([1.0, 1.5])
    with col_a:
        donut_df = pd.DataFrame(
            {
                "Status": ["Retained (No)", "Churned (Yes)"],
                "Count": [len(retained_df), len(churned_df)],
            }
        )
        fig = px.pie(
            donut_df,
            names="Status",
            values="Count",
            hole=0.60,
            color="Status",
            color_discrete_map={"Retained (No)": GREEN, "Churned (Yes)": RED},
        )
        fig.update_traces(
            textposition="outside",
            texttemplate="%{label}<br><b>%{percent}</b>",
            marker=dict(line=dict(color="#FFFFFF", width=2)),
        )
        fig.add_annotation(
            text=f"<b>{churn_rate:.1f}%</b><br><span style='font-size:11px;color:#64748B'>Churn Rate</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=20, color=SLATE),
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_plotly(fig, height=330, title="Customer Retention Split"), width="stretch")

    with col_b:
        contract_agg = churn_rate_table(clean_df, "Contract").sort_values("ChurnRatePct", ascending=False)
        fig = px.bar(
            contract_agg,
            x="Contract",
            y="ChurnRatePct",
            color="ChurnRatePct",
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            text=contract_agg["ChurnRatePct"].map(lambda v: f"{v:.1f}%"),
            hover_data={"Customers": True, "Churned": True, "AvgMonthly": ":.2f", "ChurnRatePct": ":.2f"},
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        fig.update_layout(coloraxis_showscale=False)
        fig.update_yaxes(title="Churn Rate (%)", range=[0, max(55, contract_agg["ChurnRatePct"].max() * 1.2)])
        fig.update_xaxes(title="")
        st.plotly_chart(style_plotly(fig, height=330, title="Churn Rate by Contract Type"), width="stretch")

    col_c, col_d = st.columns(2)
    with col_c:
        cohort_agg = churn_rate_table(clean_df, "TenureCohort")
        cohort_agg["TenureCohort"] = pd.Categorical(cohort_agg["TenureCohort"], categories=TENURE_LABELS, ordered=True)
        cohort_agg = cohort_agg.sort_values("TenureCohort")
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                x=cohort_agg["TenureCohort"],
                y=cohort_agg["Customers"],
                name="Customers",
                marker_color="#CBD5E1",
                yaxis="y2",
                opacity=0.65,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=cohort_agg["TenureCohort"],
                y=cohort_agg["ChurnRatePct"],
                name="Churn Rate (%)",
                mode="lines+markers+text",
                text=[f"{v:.1f}%" for v in cohort_agg["ChurnRatePct"]],
                textposition="top center",
                line=dict(color=RED, width=3),
                marker=dict(size=9, color=RED),
            )
        )
        style_plotly(fig, height=340, title="Churn Rate & Volume by Tenure Cohort")
        fig.update_layout(
            yaxis=dict(title="Churn Rate (%)", range=[0, max(65, cohort_agg["ChurnRatePct"].max() * 1.22)], gridcolor="#F1F5F9"),
            yaxis2=dict(title="Customers", overlaying="y", side="right", showgrid=False),
        )
        st.plotly_chart(fig, width="stretch")

    with col_d:
        pay_agg = churn_rate_table(clean_df, "PaymentMethod").sort_values("ChurnRatePct", ascending=True)
        fig = px.bar(
            pay_agg,
            y="PaymentMethod",
            x="ChurnRatePct",
            orientation="h",
            color="ChurnRatePct",
            color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
            hover_data={"Customers": True, "Churned": True, "ChurnRatePct": ":.2f"},
        )
        fig.update_traces(
            text=[f"{r['ChurnRatePct']:.1f}%  ({r['Churned']:,}/{r['Customers']:,})" for _, r in pay_agg.iterrows()],
            textposition="outside",
            cliponaxis=False,
        )
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(title="Churn Rate (%)", range=[0, pay_agg["ChurnRatePct"].max() * 1.32])
        fig.update_yaxes(title="")
        st.plotly_chart(style_plotly(fig, height=340, title="Churn Rate by Payment Method"), width="stretch")

    # Dynamic key insights
    mtm_rate = clean_df.loc[clean_df["Contract"] == "Month-to-month", "ChurnBinary"].mean() * 100
    two_yr_rate = clean_df.loc[clean_df["Contract"] == "Two year", "ChurnBinary"].mean() * 100
    fiber_rate = clean_df.loc[clean_df["InternetService"] == "Fiber optic", "ChurnBinary"].mean() * 100
    dsl_rate = clean_df.loc[clean_df["InternetService"] == "DSL", "ChurnBinary"].mean() * 100
    ec_rate = clean_df.loc[clean_df["PaymentMethod"] == "Electronic check", "ChurnBinary"].mean() * 100
    early_rate = clean_df.loc[clean_df["tenure"] <= 6, "ChurnBinary"].mean() * 100

    st.subheader("Key Retention Findings")
    i1, i2, i3 = st.columns(3)
    with i1:
        render_insight(
            "Contract Commitment Gap",
            f"Month-to-month customers churn at {mtm_rate:.1f}% vs. {two_yr_rate:.1f}% on two-year contracts—a {(mtm_rate/two_yr_rate):.1f}× risk multiplier.",
            "risk",
        )
    with i2:
        render_insight(
            "Early-Tenure Danger Zone",
            f"Customers in their first 6 months churn at {early_rate:.1f}%. Onboarding touchpoints in months 1–6 deliver the highest retention ROI.",
            "warn",
        )
    with i3:
        render_insight(
            "Fiber & Electronic Check Signal",
            f"Fiber optic users churn at {fiber_rate:.1f}% (vs. {dsl_rate:.1f}% DSL) and electronic check users churn at {ec_rate:.1f}%—prime targets for security bundles and autopay credits.",
            "indigo",
        )


# ---------------------------------------------------------------------------
# PAGE 2: EXPLORATORY DATA ANALYSIS
# ---------------------------------------------------------------------------
elif page == "Exploratory Analysis":
    render_hero(
        "Segment Discovery",
        "Exploratory Data Analysis",
        "Slice the customer base across contracts, services, demographics, and billing tiers to uncover patterns behind churn.",
    )

    with st.expander("🔍 Filter Dataset", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        sel_contract = f1.multiselect(
            "Contract",
            options=sorted(clean_df["Contract"].unique()),
            default=sorted(clean_df["Contract"].unique()),
        )
        sel_internet = f2.multiselect(
            "Internet Service",
            options=sorted(clean_df["InternetService"].unique()),
            default=sorted(clean_df["InternetService"].unique()),
        )
        sel_payment = f3.multiselect(
            "Payment Method",
            options=sorted(clean_df["PaymentMethod"].unique()),
            default=sorted(clean_df["PaymentMethod"].unique()),
        )
        tenure_range = f4.slider("Tenure Range (months)", 0, 72, (0, 72))

    fdf = clean_df[
        clean_df["Contract"].isin(sel_contract)
        & clean_df["InternetService"].isin(sel_internet)
        & clean_df["PaymentMethod"].isin(sel_payment)
        & clean_df["tenure"].between(tenure_range[0], tenure_range[1])
    ]

    if fdf.empty:
        st.warning("No customers match the current filter selection. Please widen at least one filter.")
        st.stop()

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Filtered Customers", f"{len(fdf):,}", f"{len(fdf)/len(clean_df)*100:.1f}% of dataset", "indigo")
    with m2:
        render_kpi_card("Segment Churn Rate", f"{fdf['ChurnBinary'].mean()*100:.2f}%", f"{int(fdf['ChurnBinary'].sum()):,} churned", "red")
    with m3:
        render_kpi_card("Avg Monthly Charges", f"${fdf['MonthlyCharges'].mean():,.2f}", f"Median: ${fdf['MonthlyCharges'].median():,.2f}", "amber")
    with m4:
        render_kpi_card("Avg Tenure", f"{fdf['tenure'].mean():.1f} mo", f"Median: {fdf['tenure'].median():.0f} mo", "green")

    st.write("")
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Demographics & Account", "Services Adoption", "Charges & Tenure", "Data Explorer & Quality"]
    )

    with tab1:
        cat_choice = st.selectbox(
            "Compare churn rate by feature:",
            ["InternetService", "Contract", "PaymentMethod", "SeniorLabel", "Partner", "Dependents", "PaperlessBilling", "gender"],
            format_func=lambda c: "Senior Citizen" if c == "SeniorLabel" else FEATURE_DISPLAY_NAMES.get(c, c),
        )
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(
                fdf,
                x=cat_choice,
                color="Churn",
                barmode="group",
                color_discrete_map=COLOR_CHURN_MAP,
                category_orders={"Churn": ["No", "Yes"]},
                text_auto=True,
            )
            fig.update_yaxes(title="Customers")
            fig.update_xaxes(title="")
            st.plotly_chart(style_plotly(fig, height=340, title=f"Customer Count by {cat_choice}"), width="stretch")
        with c2:
            agg = churn_rate_table(fdf, cat_choice).sort_values("ChurnRatePct", ascending=False)
            fig = px.bar(
                agg,
                x=cat_choice,
                y="ChurnRatePct",
                color="ChurnRatePct",
                color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
                text=agg["ChurnRatePct"].map(lambda v: f"{v:.1f}%"),
            )
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_layout(coloraxis_showscale=False)
            fig.update_yaxes(title="Churn Rate (%)", range=[0, max(10, agg["ChurnRatePct"].max() * 1.25)])
            fig.update_xaxes(title="")
            st.plotly_chart(style_plotly(fig, height=340, title=f"Churn Rate (%) by {cat_choice}"), width="stretch")

        # Mini overview matrix of binary account attributes
        st.markdown("#### Quick Churn Comparison Across Key Attributes")
        compare_cols = ["SeniorLabel", "Partner", "Dependents", "PaperlessBilling"]
        cols_ui = st.columns(4)
        for col_ui, cc in zip(cols_ui, compare_cols):
            ag = churn_rate_table(fdf, cc)
            label_title = "Senior Citizen" if cc == "SeniorLabel" else FEATURE_DISPLAY_NAMES.get(cc, cc)
            fig_sm = px.bar(
                ag,
                x=cc,
                y="ChurnRatePct",
                color="ChurnRatePct",
                color_continuous_scale=["#10B981", "#F59E0B", "#EF4444"],
                text=ag["ChurnRatePct"].map(lambda v: f"{v:.1f}%"),
            )
            fig_sm.update_traces(textposition="outside", cliponaxis=False)
            fig_sm.update_layout(coloraxis_showscale=False)
            fig_sm.update_yaxes(title="", range=[0, max(10, ag["ChurnRatePct"].max() * 1.32)])
            fig_sm.update_xaxes(title="")
            col_ui.plotly_chart(style_plotly(fig_sm, height=250, title=label_title), width="stretch")

    with tab2:
        service_rows = []
        for col in ["PhoneService", "MultipleLines"] + SERVICE_ADDON_COLUMNS:
            for val, grp in fdf.groupby(col):
                service_rows.append(
                    {
                        "Service": FEATURE_DISPLAY_NAMES.get(col, col),
                        "Status": val,
                        "Customers": len(grp),
                        "ChurnRatePct": grp["ChurnBinary"].mean() * 100,
                    }
                )
        svc_df = pd.DataFrame(service_rows)
        fig = px.bar(
            svc_df,
            x="Service",
            y="ChurnRatePct",
            color="Status",
            barmode="group",
            color_discrete_map={
                "Yes": PRIMARY,
                "No": RED,
                "No internet service": "#94A3B8",
                "No phone service": "#CBD5E1",
            },
            hover_data={"Customers": True, "ChurnRatePct": ":.1f"},
        )
        fig.update_yaxes(title="Churn Rate (%)")
        fig.update_xaxes(title="")
        st.plotly_chart(style_plotly(fig, height=390, title="Churn Rate by Service Subscription Status"), width="stretch")

        addon_agg = churn_rate_table(fdf, "num_addons")
        fig2 = px.line(
            addon_agg,
            x="num_addons",
            y="ChurnRatePct",
            markers=True,
            text=addon_agg["ChurnRatePct"].map(lambda v: f"{v:.1f}%"),
            hover_data={"Customers": True, "Churned": True},
        )
        fig2.update_traces(line=dict(color=PRIMARY, width=3), marker=dict(size=10), textposition="top center")
        fig2.update_xaxes(title="Number of Active Internet Add-on Services (0–6)", dtick=1)
        fig2.update_yaxes(title="Churn Rate (%)", range=[0, max(10, addon_agg["ChurnRatePct"].max() * 1.25)])
        st.plotly_chart(style_plotly(fig2, height=300, title="Service Stickiness: Churn Rate vs. Active Add-ons"), width="stretch")

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(
                fdf,
                x="MonthlyCharges",
                color="Churn",
                nbins=35,
                barmode="overlay",
                opacity=0.65,
                color_discrete_map=COLOR_CHURN_MAP,
                category_orders={"Churn": ["No", "Yes"]},
            )
            fig.update_xaxes(title="Monthly Charges ($)")
            fig.update_yaxes(title="Customers")
            st.plotly_chart(style_plotly(fig, height=340, title="Monthly Charges Distribution"), width="stretch")
        with c2:
            fig = px.box(
                fdf,
                x="Churn",
                y="TotalCharges",
                color="Churn",
                color_discrete_map=COLOR_CHURN_MAP,
                category_orders={"Churn": ["No", "Yes"]},
                points=False,
            )
            fig.update_yaxes(title="Total Charges ($)")
            fig.update_xaxes(title="Churn")
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig, height=340, title="Total Charges by Churn Status"), width="stretch")

        sample_sc = fdf.sample(min(1500, len(fdf)), random_state=42)
        fig_sc = px.scatter(
            sample_sc,
            x="tenure",
            y="MonthlyCharges",
            color="Churn",
            opacity=0.55,
            color_discrete_map=COLOR_CHURN_MAP,
            category_orders={"Churn": ["No", "Yes"]},
            hover_data=["customerID", "Contract", "InternetService", "TotalCharges"],
        )
        fig_sc.update_xaxes(title="Tenure (months)")
        fig_sc.update_yaxes(title="Monthly Charges ($)")
        st.plotly_chart(
            style_plotly(fig_sc, height=380, title=f"Tenure vs. Monthly Charges (sample of {len(sample_sc):,} customers)"),
            width="stretch",
        )

    with tab4:
        st.markdown("#### Data Quality Summary")
        dq1, dq2, dq3 = st.columns(3)
        dq1.metric("Raw Rows × Columns", f"{raw_df.shape[0]:,} × {raw_df.shape[1]}")
        dq2.metric("Duplicate customerIDs", int(raw_df["customerID"].duplicated().sum()))
        dq3.metric("Blank TotalCharges Imputed", imputed_count)
        st.info(
            f"All **{imputed_count}** whitespace-only `TotalCharges` entries in the raw dataset belong to brand-new customers with `tenure = 0` "
            "and `Churn = No`. They are coerced to numeric and imputed to `$0.00` during preprocessing."
        )

        st.markdown("#### Numeric Feature Summary (Filtered)")
        st.dataframe(
            fdf[["tenure", "MonthlyCharges", "TotalCharges", "num_addons"]].describe().round(2),
            width="stretch",
        )

        search_id = st.text_input("Search by Customer ID (optional)", placeholder="e.g. 7590-VHVEG")
        show_df = fdf[RAW_FEATURE_COLUMNS + ["Churn"]].copy()
        show_df.insert(0, "customerID", fdf["customerID"])
        if search_id.strip():
            show_df = show_df[show_df["customerID"].str.contains(search_id.strip(), case=False, na=False)]
        st.dataframe(show_df.head(500), width="stretch", hide_index=True)
        st.download_button(
            "Download Filtered Dataset (CSV)",
            data=show_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_telco_churn.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# PAGE 3: SINGLE CUSTOMER PREDICTION
# ---------------------------------------------------------------------------
elif page == "Predict Customer Churn":
    render_hero(
        "Real-Time Scoring",
        "Predict Customer Churn",
        "Enter customer details—or load a real sample profile—to estimate churn probability, risk drivers, and tailored retention actions.",
    )

    examples = metrics.get("example_customers", {})
    default_profile = examples.get("Medium Risk", {}).get(
        "features",
        {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "No",
            "Dependents": "No",
            "tenure": 12.0,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "Fiber optic",
            "OnlineSecurity": "No",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "Yes",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 79.85,
            "TotalCharges": 958.20,
        },
    )

    if "pred_profile" not in st.session_state:
        st.session_state["pred_profile"] = dict(default_profile)
        st.session_state["pred_version"] = 0
        st.session_state["loaded_label"] = "Custom / Default Profile"

    # Quick profile loader bar
    bar_l, bar_m, bar_r = st.columns([2.2, 1.8, 1.2])
    with bar_l:
        st.caption("**Quick-Load Sample Profiles**")
        b1, b2, b3 = st.columns(3)
        for btn_col, tier_key in [(b1, "High Risk"), (b2, "Medium Risk"), (b3, "Low Risk")]:
            if tier_key in examples and btn_col.button(f"Load {tier_key}", width="stretch"):
                st.session_state["pred_profile"] = dict(examples[tier_key]["features"])
                st.session_state["pred_version"] += 1
                st.session_state["loaded_label"] = (
                    f"{tier_key} Sample ({examples[tier_key]['customerID']} · Actual: {examples[tier_key]['actual_churn']})"
                )
                st.rerun()

    with bar_m:
        st.caption("**Or Lookup Real Customer ID**")
        lookup_opts = [""] + sorted(clean_df["customerID"].tolist())
        chosen_id = st.selectbox("Customer ID", lookup_opts, label_visibility="collapsed", placeholder="Pick a customerID...")
    with bar_r:
        st.caption(" ")
        if st.button("Apply ID", width="stretch", disabled=not chosen_id):
            row = clean_df.loc[clean_df["customerID"] == chosen_id].iloc[0]
            st.session_state["pred_profile"] = {
                c: (
                    float(row[c])
                    if c in ("tenure", "MonthlyCharges", "TotalCharges")
                    else (int(row[c]) if c == "SeniorCitizen" else str(row[c]))
                )
                for c in RAW_FEATURE_COLUMNS
            }
            st.session_state["pred_version"] += 1
            st.session_state["loaded_label"] = f"Customer {chosen_id} (Actual Churn: {row['Churn']})"
            st.rerun()

    st.caption(f"Currently loaded: **{st.session_state['loaded_label']}**")
    p = st.session_state["pred_profile"]
    ver = st.session_state["pred_version"]

    def _idx(options: list, value: Any) -> int:
        return options.index(value) if value in options else 0

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("##### 👤 Customer Profile")
            gender = st.selectbox("Gender", ["Female", "Male"], index=_idx(["Female", "Male"], p["gender"]), key=f"g_{ver}")
            senior_str = st.selectbox("Senior Citizen", ["No", "Yes"], index=int(p["SeniorCitizen"]), key=f"sc_{ver}")
            partner = st.selectbox("Has Partner", ["Yes", "No"], index=_idx(["Yes", "No"], p["Partner"]), key=f"pa_{ver}")
            dependents = st.selectbox("Has Dependents", ["Yes", "No"], index=_idx(["Yes", "No"], p["Dependents"]), key=f"de_{ver}")
            tenure = st.slider("Tenure (months)", 0, 72, int(round(float(p["tenure"]))), key=f"tn_{ver}")

        with c2:
            st.markdown("##### 📡 Services")
            phone_service = st.selectbox("Phone Service", ["Yes", "No"], index=_idx(["Yes", "No"], p["PhoneService"]), key=f"ph_{ver}")
            if phone_service == "No":
                multiple_lines = "No phone service"
                st.text_input("Multiple Lines", value="No phone service", disabled=True, key=f"ml_dis_{ver}")
            else:
                ml_opts = ["No", "Yes"]
                ml_val = p["MultipleLines"] if p["MultipleLines"] in ml_opts else "No"
                multiple_lines = st.selectbox("Multiple Lines", ml_opts, index=_idx(ml_opts, ml_val), key=f"ml_{ver}")

            internet_service = st.selectbox(
                "Internet Service",
                ["Fiber optic", "DSL", "No"],
                index=_idx(["Fiber optic", "DSL", "No"], p["InternetService"]),
                key=f"is_{ver}",
            )

            addon_vals = {}
            if internet_service == "No":
                st.info("Add-on services are set to **No internet service**.")
                for col in SERVICE_ADDON_COLUMNS:
                    addon_vals[col] = "No internet service"
            else:
                a_col1, a_col2 = st.columns(2)
                for i, col in enumerate(SERVICE_ADDON_COLUMNS):
                    opts = ["No", "Yes"]
                    val = p[col] if p[col] in opts else "No"
                    target_col = a_col1 if i % 2 == 0 else a_col2
                    addon_vals[col] = target_col.selectbox(
                        FEATURE_DISPLAY_NAMES[col], opts, index=_idx(opts, val), key=f"{col}_{ver}"
                    )

        with c3:
            st.markdown("##### 💳 Contract & Billing")
            contract_opts = ["Month-to-month", "One year", "Two year"]
            contract = st.selectbox("Contract Type", contract_opts, index=_idx(contract_opts, p["Contract"]), key=f"ct_{ver}")
            paperless = st.selectbox(
                "Paperless Billing", ["Yes", "No"], index=_idx(["Yes", "No"], p["PaperlessBilling"]), key=f"pb_{ver}"
            )
            pay_opts = [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
            payment_method = st.selectbox("Payment Method", pay_opts, index=_idx(pay_opts, p["PaymentMethod"]), key=f"pm_{ver}")
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=15.0,
                max_value=150.0,
                value=float(np.clip(float(p["MonthlyCharges"]), 15.0, 150.0)),
                step=1.0,
                key=f"mc_{ver}",
            )
            auto_total = st.checkbox("Auto-calculate Total Charges (tenure × monthly)", value=False, key=f"at_{ver}")
            if auto_total:
                total_charges = round(tenure * monthly_charges, 2)
                st.number_input("Total Charges ($)", value=total_charges, disabled=True, key=f"tc_dis_{ver}")
            else:
                total_charges = st.number_input(
                    "Total Charges ($)",
                    min_value=0.0,
                    max_value=12000.0,
                    value=float(np.clip(float(p["TotalCharges"]), 0.0, 12000.0)),
                    step=25.0,
                    key=f"tc_{ver}",
                )

    st.write("")
    t_col, b_col = st.columns([2.2, 1.0])
    with t_col:
        threshold = st.slider(
            "Decision Threshold (probability ≥ threshold → flagged as Churn)",
            min_value=0.10,
            max_value=0.90,
            value=float(metrics["optimal_f1_threshold"]),
            step=0.05,
            help=f"Optimal F1 threshold on the holdout test set is {metrics['optimal_f1_threshold']:.2f}.",
        )
    with b_col:
        st.caption(" ")
        predict_clicked = st.button("Predict Churn Risk", type="primary", width="stretch")

    customer_row = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_str == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": float(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": addon_vals["OnlineSecurity"],
        "OnlineBackup": addon_vals["OnlineBackup"],
        "DeviceProtection": addon_vals["DeviceProtection"],
        "TechSupport": addon_vals["TechSupport"],
        "StreamingTV": addon_vals["StreamingTV"],
        "StreamingMovies": addon_vals["StreamingMovies"],
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    # Always score live so updates and loaded samples reflect immediately
    prob = float(model.predict_proba(prepare_model_input(pd.DataFrame([customer_row])))[0, 1])
    pred_churn = prob >= threshold
    tier = risk_tier(prob)
    expected_annual_loss = monthly_charges * 12 * prob
    if predict_clicked:
        st.toast(f"Scored profile: {prob*100:.1f}% churn probability ({tier} Risk)")

    st.markdown("---")
    res_l, res_r = st.columns([1.05, 1.35])

    with res_l:
        st.plotly_chart(make_gauge_chart(prob, threshold), width="stretch")
        verdict_text = "LIKELY TO CHURN" if pred_churn else "LIKELY TO STAY"
        st.markdown(
            f"<div style='text-align:center;margin-top:-0.5rem;margin-bottom:0.8rem;'>"
            f"{render_risk_badge(tier)}<br>"
            f"<div style='font-size:1.1rem;font-weight:800;color:#0F172A;margin-top:0.55rem;'>"
            f"Prediction: {verdict_text} (threshold {threshold*100:.0f}%)</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        mc1, mc2 = st.columns(2)
        mc1.metric("Annual Value", f"${monthly_charges*12:,.0f}")
        mc2.metric("Expected Risk Value", f"${expected_annual_loss:,.0f}", help="Annual revenue × churn probability")

    with res_r:
        st.markdown("#### Key Factors Driving This Prediction")
        impacts = compute_local_impacts(model, customer_row, metrics["baseline_profile"], prob)
        if impacts.empty:
            st.info("This profile matches the median/baseline customer closely across all features.")
        else:
            fig_imp = px.bar(
                impacts,
                y="Feature",
                x="ImpactPct",
                orientation="h",
                color="Direction",
                color_discrete_map={"Increases Risk": RED, "Reduces Risk": GREEN},
                text=impacts["ImpactPct"].map(lambda v: f"{v:+.1f}%"),
            )
            fig_imp.update_traces(textposition="outside", cliponaxis=False)
            max_abs = max(5.0, float(impacts["AbsImpact"].max()) * 1.30)
            fig_imp.update_xaxes(title="Impact vs. Typical Customer (percentage points)", range=[-max_abs, max_abs], zeroline=True, zerolinecolor="#94A3B8")
            fig_imp.update_yaxes(title="")
            st.plotly_chart(style_plotly(fig_imp, height=340), width="stretch")

    st.markdown("#### Recommended Retention Actions")
    recs = generate_recommendations(customer_row, prob)
    rc_cols = st.columns(min(len(recs), 2))
    for i, (r_title, r_desc) in enumerate(recs):
        with rc_cols[i % 2]:
            st.markdown(
                f'<div class="action-card"><div class="action-title">→ {r_title}</div>'
                f'<p class="action-desc">{r_desc}</p></div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# PAGE 4: BATCH SCORING
# ---------------------------------------------------------------------------
elif page == "Batch Scoring":
    render_hero(
        "Bulk Scoring Pipeline",
        "Batch Customer Scoring",
        "Upload a CSV file of customer accounts to generate churn probabilities, risk tiers, revenue-at-risk estimates, and export a prioritized outreach list.",
    )

    template_df = raw_df[["customerID"] + RAW_FEATURE_COLUMNS].head(50)
    up_l, up_r = st.columns([2.2, 1.0])
    with up_l:
        uploaded = st.file_uploader("Upload customer CSV", type=["csv"], help="Must contain all 19 Telco feature columns. `customerID` and `Churn` are optional.")
    with up_r:
        st.caption("**Need a starter file?**")
        st.download_button(
            "Download CSV Template (50 rows)",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="churn_batch_template.csv",
            mime="text/csv",
            width="stretch",
        )
        use_sample = st.button("Score Sample Batch (200 rows)", type="primary", width="stretch")

    threshold = st.slider(
        "Batch Classification Threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(metrics["optimal_f1_threshold"]),
        step=0.05,
    )

    batch_df: pd.DataFrame | None = None
    source_label = ""
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            source_label = f"Uploaded file: `{uploaded.name}` ({len(batch_df):,} rows)"
        except Exception as exc:
            st.error(f"Could not read uploaded CSV: {exc}")
    elif use_sample or st.session_state.get("batch_use_sample"):
        st.session_state["batch_use_sample"] = True
        batch_df = raw_df.sample(200, random_state=42).reset_index(drop=True)
        source_label = "Sample batch from dataset (200 customers)"

    if batch_df is not None:
        try:
            X_batch = prepare_model_input(batch_df)
            probs = model.predict_proba(X_batch)[:, 1]
            scored = batch_df.copy()
            scored["Churn_Probability"] = np.round(probs, 4)
            scored["Churn_Risk_Pct"] = np.round(probs * 100, 1)
            scored["Risk_Tier"] = [risk_tier(p) for p in probs]
            scored["Predicted_Churn"] = np.where(probs >= threshold, "Yes", "No")
            mc_num = pd.to_numeric(scored["MonthlyCharges"], errors="coerce").fillna(0.0)
            scored["Expected_Monthly_Risk_$"] = np.round(mc_num * probs, 2)
            scored = scored.sort_values("Churn_Probability", ascending=False).reset_index(drop=True)

            st.success(f"Scored {len(scored):,} customers from {source_label}")

            high_n = int((scored["Risk_Tier"] == "High").sum())
            med_n = int((scored["Risk_Tier"] == "Medium").sum())
            low_n = int((scored["Risk_Tier"] == "Low").sum())
            flagged_n = int((scored["Predicted_Churn"] == "Yes").sum())
            expected_rev_risk = float(scored["Expected_Monthly_Risk_$"].sum())

            b1, b2, b3, b4 = st.columns(4)
            with b1:
                render_kpi_card("High-Risk Accounts", f"{high_n:,}", f"{high_n/len(scored)*100:.1f}% of batch (≥60%)", "red")
            with b2:
                render_kpi_card("Flagged as Churn", f"{flagged_n:,}", f"At threshold {threshold:.2f}", "amber")
            with b3:
                render_kpi_card("Low-Risk Accounts", f"{low_n:,}", f"{med_n:,} medium risk", "green")
            with b4:
                render_kpi_card("Expected Monthly Risk", f"${expected_rev_risk:,.0f}", f"~${expected_rev_risk*12:,.0f} annualized", "red")

            st.write("")
            c1, c2 = st.columns([1.4, 1.0])
            with c1:
                fig_h = px.histogram(
                    scored,
                    x="Churn_Risk_Pct",
                    color="Risk_Tier",
                    nbins=25,
                    color_discrete_map={"High": RED, "Medium": AMBER, "Low": GREEN},
                    category_orders={"Risk_Tier": ["Low", "Medium", "High"]},
                )
                fig_h.add_vline(x=threshold * 100, line_dash="dash", line_color=SLATE, annotation_text=f"Threshold {threshold*100:.0f}%")
                fig_h.update_xaxes(title="Churn Probability (%)")
                fig_h.update_yaxes(title="Customers")
                st.plotly_chart(style_plotly(fig_h, height=310, title="Batch Churn Probability Distribution"), width="stretch")
            with c2:
                tier_counts = scored.groupby("Risk_Tier").size().reindex(["Low", "Medium", "High"], fill_value=0).reset_index(name="Customers")
                fig_t = px.pie(
                    tier_counts,
                    names="Risk_Tier",
                    values="Customers",
                    hole=0.55,
                    color="Risk_Tier",
                    color_discrete_map={"High": RED, "Medium": AMBER, "Low": GREEN},
                )
                fig_t.update_traces(textinfo="percent+value")
                st.plotly_chart(style_plotly(fig_t, height=310, title="Customers by Risk Tier"), width="stretch")

            tier_filter = st.multiselect("Filter results by Risk Tier", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
            display_cols = [
                c
                for c in [
                    "customerID",
                    "Risk_Tier",
                    "Churn_Risk_Pct",
                    "Predicted_Churn",
                    "Expected_Monthly_Risk_$",
                    "Contract",
                    "tenure",
                    "InternetService",
                    "PaymentMethod",
                    "MonthlyCharges",
                    "Churn",
                ]
                if c in scored.columns
            ]
            filtered_scored = scored[scored["Risk_Tier"].isin(tier_filter)]
            st.dataframe(
                filtered_scored[display_cols],
                width="stretch",
                hide_index=True,
                column_config={
                    "Churn_Risk_Pct": st.column_config.ProgressColumn(
                        "Churn Risk %", min_value=0, max_value=100, format="%.1f%%"
                    ),
                    "Expected_Monthly_Risk_$": st.column_config.NumberColumn("Exp. Monthly Risk", format="$%.2f"),
                    "MonthlyCharges": st.column_config.NumberColumn("Monthly Charges", format="$%.2f"),
                },
            )
            st.download_button(
                "Download Scored Results (CSV)",
                data=filtered_scored.to_csv(index=False).encode("utf-8"),
                file_name="churn_scored_results.csv",
                mime="text/csv",
                type="primary",
            )
        except ValueError as exc:
            st.error(str(exc))
    else:
        st.info("Upload a CSV file above or click **Score Sample Batch (200 rows)** to preview batch scoring.")


# ---------------------------------------------------------------------------
# PAGE 5: MODEL PERFORMANCE & INSIGHTS
# ---------------------------------------------------------------------------
elif page == "Model Performance":
    render_hero(
        "Evaluation & Diagnostics",
        "Model Performance & Insights",
        "Compare candidate classifiers trained on an 80/20 stratified split with 5-fold cross-validation, inspect calibration curves, and tune the business decision threshold.",
        pills=[
            f"Best Model: {best_name}",
            f"Train: {metrics['train_rows']:,} rows",
            f"Test: {metrics['test_rows']:,} rows",
            f"5-Fold CV ROC-AUC: {best_stats['cv_roc_auc_mean']:.4f} ± {best_stats['cv_roc_auc_std']:.4f}",
        ],
    )

    # Leaderboard table
    rows = []
    for name, res in metrics["models"].items():
        rows.append(
            {
                "Model": f"★ {name}" if name == best_name else name,
                "ROC-AUC (Test)": res["roc_auc"],
                "CV ROC-AUC (Mean)": res["cv_roc_auc_mean"],
                "CV Std": res["cv_roc_auc_std"],
                "PR-AUC": res["pr_auc"],
                "F1 Score": res["f1"],
                "Recall": res["recall"],
                "Precision": res["precision"],
                "Accuracy": res["accuracy"],
                "Brier Score": res["brier_score"],
            }
        )
    lb_df = pd.DataFrame(rows).sort_values("ROC-AUC (Test)", ascending=False)
    st.subheader("Model Benchmark Leaderboard")
    st.dataframe(
        lb_df,
        width="stretch",
        hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(format="%.4f")
            for c in ["ROC-AUC (Test)", "CV ROC-AUC (Mean)", "CV Std", "PR-AUC", "F1 Score", "Recall", "Precision", "Accuracy", "Brier Score"]
        },
    )

    # Metric bar comparison + ROC Curves
    c1, c2 = st.columns(2)
    with c1:
        fig_roc = go.Figure()
        palette = [PRIMARY, "#0EA5E9", AMBER, GREEN]
        for idx, (name, res) in enumerate(metrics["models"].items()):
            fig_roc.add_trace(
                go.Scatter(
                    x=res["roc_curve"]["fpr"],
                    y=res["roc_curve"]["tpr"],
                    mode="lines",
                    name=f"{name} ({res['roc_auc']:.3f})",
                    line=dict(width=3 if name == best_name else 2, color=palette[idx % len(palette)]),
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random (0.500)",
                line=dict(dash="dash", color="#94A3B8", width=1.5),
            )
        )
        style_plotly(fig_roc, height=360, title="ROC Curves (Holdout Test Set)")
        fig_roc.update_xaxes(title="False Positive Rate")
        fig_roc.update_yaxes(title="True Positive Rate")
        fig_roc.update_layout(legend=dict(orientation="v", x=0.98, y=0.04, xanchor="right", yanchor="bottom", bgcolor="rgba(255,255,255,0.85)"))
        st.plotly_chart(fig_roc, width="stretch")

    with c2:
        fig_pr = go.Figure()
        for idx, (name, res) in enumerate(metrics["models"].items()):
            fig_pr.add_trace(
                go.Scatter(
                    x=res["pr_curve"]["recall"],
                    y=res["pr_curve"]["precision"],
                    mode="lines",
                    name=f"{name} ({res['pr_auc']:.3f})",
                    line=dict(width=3 if name == best_name else 2, color=palette[idx % len(palette)]),
                )
            )
        style_plotly(fig_pr, height=360, title="Precision–Recall Curves (Holdout Test Set)")
        fig_pr.update_xaxes(title="Recall")
        fig_pr.update_yaxes(title="Precision")
        fig_pr.update_layout(legend=dict(orientation="v", x=0.02, y=0.04, xanchor="left", yanchor="bottom", bgcolor="rgba(255,255,255,0.85)"))
        st.plotly_chart(fig_pr, width="stretch")

    # Confusion Matrix + Threshold Sweep
    c3, c4 = st.columns([1.0, 1.4])
    with c3:
        cm_model_choice = st.selectbox("Inspect Confusion Matrix for:", list(metrics["models"].keys()), index=list(metrics["models"].keys()).index(best_name))
        cm = np.array(metrics["models"][cm_model_choice]["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred: No", "Pred: Yes"],
            y=["Actual: No", "Actual: Yes"],
            color_continuous_scale="Blues",
        )
        fig_cm.update_traces(textfont=dict(size=18))
        fig_cm.update_layout(coloraxis_showscale=False)
        st.plotly_chart(style_plotly(fig_cm, height=320, title=f"Confusion Matrix (0.50 threshold)"), width="stretch")

    with c4:
        sweep_df = pd.DataFrame(metrics["threshold_sweep"])
        fig_sw = go.Figure()
        for col, color, label in [
            ("precision", PRIMARY, "Precision"),
            ("recall", RED, "Recall"),
            ("f1", GREEN, "F1 Score"),
            ("accuracy", "#64748B", "Accuracy"),
        ]:
            fig_sw.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df[col], mode="lines+markers", name=label, line=dict(color=color, width=2.5)))
        fig_sw.add_vline(
            x=metrics["optimal_f1_threshold"],
            line_dash="dash",
            line_color=SLATE,
            annotation_text=f"Best F1 ({metrics['optimal_f1_threshold']:.2f})",
        )
        style_plotly(fig_sw, height=370, title=f"Threshold Optimization ({best_name})")
        fig_sw.update_xaxes(title="Probability Threshold")
        fig_sw.update_yaxes(title="Score", range=[0, 1.02])
        st.plotly_chart(fig_sw, width="stretch")

    # Feature importance
    st.subheader(f"Global Feature Importance — {best_name}")
    fi_info = metrics["feature_importance"]
    fi_df = pd.DataFrame(fi_info["items"]).head(18)
    if fi_info["type"] == "signed_coef":
        fi_df = fi_df.sort_values("value", ascending=True)
        fig_fi = px.bar(
            fi_df,
            y="feature",
            x="value",
            orientation="h",
            color="direction",
            color_discrete_map={"Increases Churn": RED, "Reduces Churn": GREEN},
            text=fi_df["value"].map(lambda v: f"{v:+.2f}"),
        )
        fig_fi.update_xaxes(title="Standardized Log-Odds Coefficient", zeroline=True, zerolinecolor="#94A3B8")
    else:
        fi_df = fi_df.sort_values("value", ascending=True)
        fig_fi = px.bar(
            fi_df,
            y="feature",
            x="value",
            orientation="h",
            color_discrete_sequence=[PRIMARY],
            text=fi_df["value"].map(lambda v: f"{v:.3f}"),
        )
        fig_fi.update_xaxes(title="Feature Importance")
    fig_fi.update_traces(textposition="outside", cliponaxis=False)
    fig_fi.update_yaxes(title="")
    st.plotly_chart(style_plotly(fig_fi, height=490), width="stretch")

    st.markdown("---")
    r1, r2 = st.columns([2.5, 1.0])
    with r1:
        st.caption(
            "Pipeline: `StandardScaler` on numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`, `num_addons`, `charge_ratio`) "
            "+ `OneHotEncoder(handle_unknown='ignore')` on 15 categorical features. Best model selected by holdout ROC-AUC."
        )
    with r2:
        if st.button("🔄 Retrain Models", width="stretch"):
            with st.spinner("Retraining and evaluating all models..."):
                train_and_save(DATA_PATH)
                st.cache_resource.clear()
            st.success("Models retrained! Reloading...")
            st.rerun()
