import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

st.title("🏠 House Price Prediction — ML Model")
st.caption("Chiranjiv Gupta · LBSIM PGDM 2024–26 · Random Forest vs Linear Regression · 14,000+ records")
st.markdown(
    "📧 chiranjiv472@gmail.com &nbsp;|&nbsp; "
    "[LinkedIn](https://www.linkedin.com/in/chiranjiv-gupta/) &nbsp;|&nbsp; "
    "[GitHub](https://github.com/chiranjivgupta) &nbsp;|&nbsp; "
    "[Streamlit](https://share.streamlit.io/user/chiranjivgupta)",
    unsafe_allow_html=True
)

st.markdown("---")

# ── Train models ───────────────────────────────────────────────────────────────
@st.cache_resource
def train_models():
    df = pd.read_csv("House_prices.csv")
    df.columns = [c.strip() for c in df.columns]
    y = df["Price"]
    X = df.drop(columns=["Price"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))
    ])
    lr = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", LinearRegression())
    ])
    rf.fit(X_train, y_train)
    lr.fit(X_train, y_train)
    return rf, lr, X_test, y_test

rf_model, lr_model, X_test, y_test = train_models()

# ── Sidebar — inputs ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🔍 House Parameters")
    st.caption("Adjust sliders — predictions update live above")

    bedrooms     = st.slider("Bedrooms",                    1, 10, 3)
    bathrooms    = st.slider("Bathrooms",                   1.0, 6.0, 2.0, step=0.5)
    living_area  = st.slider("Living Area (sq ft)",         500, 8000, 2000, step=100)
    lot_area     = st.slider("Lot Area (sq ft)",            1000, 30000, 6000, step=500)
    floors       = st.slider("Floors",                      1.0, 3.5, 1.5, step=0.5)
    views        = st.slider("Views",                       0, 4, 0)
    condition    = st.slider("Condition (1–5)",             1, 5, 3)
    grade        = st.slider("Grade (1–13)",                1, 13, 7)
    area_ex_bsmt = st.slider("Area excl. Basement (sq ft)", 500, 7000, 1800, step=100)
    basement     = st.slider("Basement Area (sq ft)",       0, 3000, 0, step=100)
    built_year   = st.slider("Year Built",                  1900, 2015, 1990)
    renov_year   = st.slider("Renovation Year (0 = never)", 0, 2015, 0)
    living_renov = st.slider("Living Area after Renov.",    500, 8000, 2000, step=100)
    lot_renov    = st.slider("Lot Area after Renov.",       1000, 30000, 6000, step=500)
    schools      = st.slider("Schools Nearby",              0, 10, 2)
    airport_dist = st.slider("Distance from Airport (km)",  1, 100, 20)

# ── Build input dataframe ──────────────────────────────────────────────────────
new_house = pd.DataFrame([{
    "number of bedrooms":                    bedrooms,
    "number of bathrooms":                   bathrooms,
    "living area":                           living_area,
    "lot area":                              lot_area,
    "number of floors":                      floors,
    "number of views":                       views,
    "condition of the house":                condition,
    "grade of the house":                    grade,
    "Area of the house(excluding basement)": area_ex_bsmt,
    "Area of the basement":                  basement,
    "Built Year":                            built_year,
    "Renovation Year":                       renov_year,
    "living_area_renov":                     living_renov,
    "lot_area_renov":                        lot_renov,
    "Number of schools nearby":              schools,
    "Distance from the airport":             airport_dist,
}])

rf_price = float(rf_model.predict(new_house)[0])
lr_price = float(lr_model.predict(new_house)[0])

# ── Predicted prices — top of screen ──────────────────────────────────────────
st.subheader("💰 Predicted House Price")
pc1, pc2, pc3 = st.columns(3)
pc1.metric("Random Forest",     f"${rf_price:,.0f}",                 help="More accurate — R² 0.748")
pc2.metric("Linear Regression", f"${lr_price:,.0f}",                 help="Simpler model — R² 0.666")
pc3.metric("Difference",        f"${abs(rf_price - lr_price):,.0f}", help="Gap between both models")
st.caption("← Adjust sliders in the sidebar to update predictions instantly")

st.markdown("---")

# ── Model performance metrics ──────────────────────────────────────────────────
st.subheader("Model Performance")
col1, col2, col3, col4, col5, col6 = st.columns(6)
col1.metric("RF — R²",   "0.748",    help="Random Forest R²")
col2.metric("RF — RMSE", "$188,433", help="Random Forest RMSE")
col3.metric("RF — MAE",  "$114,646", help="Random Forest MAE")
col4.metric("LR — R²",   "0.666",    help="Linear Regression R²")
col5.metric("LR — RMSE", "$217,001", help="Linear Regression RMSE")
col6.metric("LR — MAE",  "$139,788", help="Linear Regression MAE")
st.caption("Random Forest outperforms Linear Regression — 13% lower RMSE, higher R²")

st.markdown("---")

# ── Charts ─────────────────────────────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Actual vs Predicted — Random Forest")
    rf_pred = pd.read_csv("predictions_test_random_forest.csv")
    fig_av = go.Figure()
    fig_av.add_trace(go.Scatter(
        x=rf_pred["Actual_Price"],
        y=rf_pred["Predicted_Price"],
        mode="markers",
        marker=dict(color="#1D9E75", size=4, opacity=0.5),
        hovertemplate="Actual: $%{x:,.0f}<br>Predicted: $%{y:,.0f}<extra></extra>"
    ))
    max_val = max(rf_pred["Actual_Price"].max(), rf_pred["Predicted_Price"].max())
    fig_av.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val],
        mode="lines",
        line=dict(color="#E24B4A", width=1, dash="dash"),
        name="Perfect prediction"
    ))
    fig_av.update_layout(
        height=320, margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Actual Price ($)",
        yaxis_title="Predicted Price ($)",
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_av, use_container_width=True)

with col_right:
    st.subheader("Feature Importance — Random Forest")
    fi = pd.read_csv("feature_importance_random_forest.csv").head(10).iloc[::-1]
    fig_fi = go.Figure(go.Bar(
        x=fi["importance"],
        y=fi["feature"],
        orientation="h",
        marker_color="#185FA5",
    ))
    fig_fi.update_layout(
        height=320, margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Importance",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_fi, use_container_width=True)

# ── Residuals ──────────────────────────────────────────────────────────────────
st.subheader("Residual Distribution — Random Forest")
fig_res = go.Figure(go.Histogram(
    x=rf_pred["Residual_(Actual-Predicted)"],
    nbinsx=40,
    marker_color="#185FA5",
    opacity=0.75,
))
fig_res.add_vline(x=0, line_color="#E24B4A", line_dash="dash")
fig_res.update_layout(
    height=200, margin=dict(l=0, r=0, t=10, b=0),
    xaxis_title="Residual (Actual − Predicted)",
    yaxis_title="Count",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
)
st.plotly_chart(fig_res, use_container_width=True)

st.markdown("---")

# ── Model comparison table ─────────────────────────────────────────────────────
st.subheader("Model Comparison")
comp_df = pd.DataFrame({
    "Model":  ["Random Forest", "Linear Regression"],
    "R²":     [0.748, 0.666],
    "RMSE":   [188433, 217001],
    "MAE":    [114646, 139788],
})
st.dataframe(comp_df, use_container_width=True, hide_index=True)

st.markdown("---")
with st.expander("About this project"):
    st.markdown("""
    **House Price Prediction using Machine Learning**

    - **Dataset:** 14,000+ residential property records with 16 features
    - **Models:** Linear Regression and Random Forest (200 estimators)
    - **Split:** 80% train / 20% test, random state 42
    - **Best model:** Random Forest — R² of 0.748, RMSE of $188,433
    - **Improvement:** 13% lower RMSE over Linear Regression via optimised preprocessing and imputation
    - **Top features:** Living area, Grade of house, Year Built

    *Chiranjiv Gupta · LBSIM PGDM 2024–26*
    """)

st.caption("Built with Streamlit · Chiranjiv Gupta · chiranjiv472@gmail.com")
