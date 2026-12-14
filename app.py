import streamlit as st
import pandas as pd
import plotly.express as px
from src.pipeline import train_models, predict_supplier_risk, forecast_demand

st.set_page_config(page_title="Supply Chain Risk Intelligence", page_icon="📦", layout="wide")
st.title("📦 AI-Powered Supply Chain Risk Intelligence")
st.caption("Supplier risk prediction • Demand forecasting • Decision support")
risk_df = pd.read_csv("data/supplier_risk_data.csv")
demand_df = pd.read_csv("data/weekly_demand.csv", parse_dates=["date"])

if st.sidebar.button("Train / refresh AI models"):
    with st.spinner("Training models..."):
        train_models(risk_df, demand_df)
    st.sidebar.success("Models trained.")

page = st.sidebar.radio("Navigation", ["Executive Dashboard", "Supplier Risk Prediction", "Demand Forecasting", "About"])
if page == "Executive Dashboard":
    c1,c2,c3 = st.columns(3)
    c1.metric("Suppliers assessed", f"{len(risk_df):,}")
    c2.metric("High-risk suppliers", f"{(risk_df.risk_level=='High').sum():,}")
    c3.metric("Average risk score", f"{risk_df.risk_score.mean():.1f}/100")
    st.subheader("Supplier risk distribution")
    st.plotly_chart(px.histogram(risk_df, x="risk_score", color="risk_level", nbins=25), use_container_width=True)
    st.subheader("Risk by region")
    region = risk_df.groupby("region", as_index=False).risk_score.mean().sort_values("risk_score", ascending=False)
    st.plotly_chart(px.bar(region, x="region", y="risk_score", color="risk_score"), use_container_width=True)
    st.subheader("Supplier records")
    st.dataframe(risk_df.head(100), use_container_width=True)
elif page == "Supplier Risk Prediction":
    st.subheader("Assess a supplier")
    with st.form("risk_form"):
        a,b,c = st.columns(3)
        tier = a.selectbox("Supplier tier", ["Tier 1","Tier 2","Tier 3"])
        region = b.selectbox("Region", ["Asia","Europe","North America","Middle East","Africa"])
        category = c.selectbox("Product category", ["Electronics","Automotive","Pharmaceuticals","Food","Textiles"])
        lead = a.slider("Lead time (days)", 3, 75, 28)
        defect = b.slider("Defect rate (%)", 0.0, 25.0, 4.0)
        inventory = c.slider("Inventory cover (days)", 0, 90, 24)
        volatility = a.slider("Demand volatility (%)", 1, 50, 18)
        weather = b.slider("Weather risk index", 0, 100, 30)
        geo = c.slider("Geopolitical risk index", 0, 100, 25)
        finance = a.slider("Financial health score", 1, 100, 75)
        ontime = b.slider("On-time delivery (%)", 35, 100, 85)
        submitted = st.form_submit_button("Predict risk")
    if submitted:
        row = pd.DataFrame([{"supplier_tier":tier,"region":region,"product_category":category,
            "lead_time_days":lead,"defect_rate_pct":defect,"inventory_days":inventory,
            "demand_volatility_pct":volatility,"weather_risk_index":weather,
            "geopolitical_risk_index":geo,"financial_health_score":finance,
            "on_time_delivery_pct":ontime}])
        try:
            score, level = predict_supplier_risk(row)
            st.metric("Predicted risk score", f"{score:.1f}/100", level)
            st.warning("Suggested action: " + ("Activate contingency supplier, expedite critical orders, and review weekly." if level=="High" else "Monitor supplier KPIs and maintain safety stock." if level=="Medium" else "Continue routine monitoring."))
        except FileNotFoundError:
            st.error("Model not trained yet. Click 'Train / refresh AI models' in the sidebar.")
elif page == "Demand Forecasting":
    st.subheader("Weekly demand forecast")
    category = st.selectbox("Product category", sorted(demand_df.product_category.unique()))
    horizon = st.slider("Forecast horizon (weeks)", 4, 26, 12)
    hist = demand_df[demand_df.product_category==category].sort_values("date")
    try:
        forecast = forecast_demand(hist, horizon)
        chart = pd.concat([hist.assign(type="Historical"), forecast.assign(type="Forecast")])
        st.plotly_chart(px.line(chart, x="date", y="demand_units", color="type", title=f"{category}: historical demand and forecast"), use_container_width=True)
        st.dataframe(forecast, use_container_width=True)
    except FileNotFoundError:
        st.error("Forecast model not trained yet. Click 'Train / refresh AI models' in the sidebar.")
else:
    st.markdown("""
    **Project objective:** combine machine-learning risk scoring with time-series demand forecasting to help teams identify vulnerable suppliers and plan inventory.

    **Important:** bundled records are synthetic and intended for learning/demo use, not operational decisions.
    """)
