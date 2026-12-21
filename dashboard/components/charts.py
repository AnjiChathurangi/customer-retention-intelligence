"""Reusable business intelligence visualizations."""

import streamlit as st

import plotly.express as px

from dashboard.config import DASHBOARD_SETTINGS

import pandas as pd

import plotly.graph_objects as go


def format_chart(figure, height=350):

    is_dark = st.context.theme.type == "dark"

    text_color = (
        "#E0E5E9" if is_dark
        else "#334155"
    )

    grid_color = (
        "#56636D" if is_dark
        else "#CBD5D9"
    )

    figure.update_layout(
        height=height,
        margin=dict(l=15, r=15, t=45, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="Arial",
            size=13,
            color=text_color,
        ),
        legend_title_text="",
    )

    figure.update_xaxes(
        tickfont=dict(color=text_color),
        gridcolor=grid_color,
    )

    figure.update_yaxes(
        tickfont=dict(color=text_color),
        gridcolor=grid_color,
    )

    return figure


def churn_distribution_chart(
    churners,
    non_churners,
    title="Customer churn distribution",
):

    figure = px.pie(
        names=["Churn", "No Churn"],
        values=[churners, non_churners],
        hole=0.65,
        title=title,
        color=["Churn", "No Churn"],
        color_discrete_map={
            "Churn": DASHBOARD_SETTINGS.churn_color,
            "No Churn": DASHBOARD_SETTINGS.retained_color,
        },
    )

    figure.update_traces(
        textposition="inside",
        textinfo="percent",
        hovertemplate=(
            "%{label}<br>"
            "Customers: %{value:,}<br>"
            "Percentage: %{percent}"
            "<extra></extra>"
        ),
    )

    figure.add_annotation(
        text=f"<b>{churners + non_churners:,}</b>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=24),
    )

    return format_chart(figure)


def customer_risk_chart(dataframe):

    figure = px.bar(
        dataframe,
        x="churn_probability",
        y="customer_id",
        orientation="h",
        title="Highest-risk customers",
        color="churn_probability",
        color_continuous_scale=[
            "#FCD34D",
            "#E99A50",
            "#DE706A",
        ],
        range_color=[0, 1],
        labels={
            "customer_id": "Customer",
            "churn_probability": "Churn probability",
        },
    )

    figure.update_xaxes(
        tickformat=".0%",
        range=[0, 1],
    )

    figure.update_yaxes(
        autorange="reversed",
        type="category",
    )

    figure.update_layout(
        coloraxis_showscale=False,
    )

    return format_chart(figure, height=450)


def feature_importance_chart(dataframe):

    figure = px.bar(
        dataframe,
        x="mean_absolute_contribution",
        y="display_name",
        orientation="h",
        title="Most influential risk factors",
        labels={
            "mean_absolute_contribution":
                "Mean absolute SHAP contribution",
            "display_name": "Feature",
        },
        color_discrete_sequence=[
            DASHBOARD_SETTINGS.primary_color
        ],
    )

    figure.update_yaxes(
        autorange="reversed"
    )

    return format_chart(figure, height=450)

def probability_gauge(probability, threshold):

    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={
                "suffix": "%",
                "valueformat": ".2f",
            },
            title={
                "text": "Churn probability",
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                },
                "bar": {
                    "color": (
                        "#DE706A"
                        if probability >= threshold
                        else "#169C8D"
                    ),
                },
                "steps": [
                    {
                        "range": [0, threshold * 100],
                        "color": "#CCFBF1",
                    },
                    {
                        "range": [threshold * 100, 100],
                        "color": "#FEE2E2",
                    },
                ],
                "threshold": {
                    "line": {
                        "color": "#0F172A",
                        "width": 4,
                    },
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )

    return format_chart(figure, height=300)


def local_contribution_chart(contributions):

    dataframe = pd.DataFrame(
        [
            {
                "feature": feature,
                "contribution": contribution,
            }
            for feature, contribution
            in contributions.items()
        ]
    )

    dataframe["absolute_contribution"] = (
        dataframe["contribution"].abs()
    )

    dataframe = dataframe.sort_values(
        "absolute_contribution",
        ascending=False,
    ).head(12)

    dataframe["direction"] = dataframe[
        "contribution"
    ].apply(
        lambda value: (
            "Risk increasing"
            if value > 0
            else (
                "Risk decreasing"
                if value < 0
                else "Neutral"
            )
        )
    )

    figure = px.bar(
        dataframe,
        x="contribution",
        y="feature",
        color="direction",
        orientation="h",
        title="Individual customer risk contributions",
        color_discrete_map={
            "Risk increasing": "#DE706A",
            "Risk decreasing": "#169C8D",
            "Neutral": "#94A3B8",
        },
        labels={
            "contribution":
                "SHAP contribution (calibrated log-odds)",
            "feature": "Feature",
        },
    )

    figure.update_yaxes(
        autorange="reversed"
    )

    figure.add_vline(
        x=0,
        line_color="#94A3B8",
        line_width=1,
    )

    return format_chart(figure, height=500)


def campaign_cost_chart(no_action_cost, campaign_total_cost):

    figure = px.bar(
        x=[
            "Without retention",
            "With retention",
        ],
        y=[
            no_action_cost,
            campaign_total_cost,
        ],
        title="Simulated business cost comparison",
        labels={
            "x": "Strategy",
            "y": "Estimated total cost ($)",
        },
        color=[
            "Without retention",
            "With retention",
        ],
        color_discrete_map={
            "Without retention": "#F59E0B",
            "With retention": "#169C8D",
        },
    )

    figure.update_layout(
        showlegend=False
    )

    figure.update_yaxes(
        tickprefix="$",
        separatethousands=True,
    )

    return format_chart(figure)