import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
from datetime import date
import warnings
import trainingmodel
try:
    import lightgbm as lgb
except ImportError:
    lgb = None
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Predictive Retail", layout="wide", initial_sidebar_state="expanded")

# Global model and metrics
@st.cache_resource
def load_model():
    try:
        return lgb.Booster(model_file='data/sales_forecast_model.txt')
    except:
        st.warning("No model found. Use 'Retrain Model' button.")
        return None

model = load_model()

@st.cache_data
def load_metrics():
    try:
        with open("data/model_metrics.txt", "r") as f:
            return f.read()
    except:
        return "No metrics available. Train model first."

metrics_text = load_metrics()

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 3rem;
    color: white;
    text-align: center;
    margin-bottom: 2rem;
}
.metric-card {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 1rem;
    border-radius: 10px;
    color: white;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">Predictive Retail System for Demand Forecasting & Inventory Optimization</h1>', unsafe_allow_html=True)

st.sidebar.title("Model Status")
st.sidebar.info(metrics_text)
if st.sidebar.button("Retrain Model", type="secondary"):
    with st.spinner("Training model..."):
        trainingmodel.train_model()
    st.success("Model retrained! Rerun app to load new model.")
    st.rerun()

# Feature engineering for prediction
features_cols = [
    "Store", "Dept", "Year", "Month", "Week", "DayOfWeek", "IsHoliday",
    "Temperature", "Fuel_Price", "CPI", "Unemployment",
    "MarkDown1", "MarkDown2", "MarkDown3", "MarkDown4", "MarkDown5",
    "Size", "Type_Enc", "Lag1", "Lag2", "Rolling7"
]

def predict_sales(store, dept, selected_date, is_holiday):
    if model is None:
        return 25000.0
    try:
        year = selected_date.year
        month = selected_date.month
        week = selected_date.isocalendar().week
        dayofweek = selected_date.weekday()
        
        medians = df[features_cols[7:]].median()
        feature_vector = [
            store, dept, year, month, week, dayofweek, int(is_holiday),
            *medians.values
        ]
        prediction = model.predict([feature_vector])[0]
        return max(0, prediction)
    except:
        st.error("Prediction failed. Using fallback.")
        return 25000.0

# Load data
@st.cache_data
def load_data():
    try:
        return pd.read_csv("data/final_inventory_alerts.csv")
    except:
        df = pd.read_csv("data/test_with_forecast.csv")
        df["Date"] = pd.to_datetime(df["Date"])
        df["Alert"] = np.where(np.random.rand(len(df)) > 0.7, "HIGH RISK", "OK")
        df["Action"] = np.where(df["Alert"] == "HIGH RISK", "ORDER NOW", "MONITOR")
        return df

df = load_data()

tab1, tab2 = st.tabs(["Dashboard", "Inventory Predictor"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sales vs Forecast Trend")
        fig1 = px.line(df, x="Date", y=["Weekly_Sales", "Forecast"], 
                       color="Store", title="Sales vs Forecast Over Time")
        fig1.update_layout(height=400, showlegend=True)
        st.plotly_chart(fig1, use_container_width=True)
        
        # Dept wise sales
        dept_sales = df.groupby('Dept')['Weekly_Sales'].sum().reset_index()
        fig_dept = px.bar(dept_sales.head(10), x="Dept", y="Weekly_Sales", title="Top 10 Depts by Sales")
        fig_dept.update_layout(height=300)
        st.plotly_chart(fig_dept, use_container_width=True)
    
    with col2:
        st.subheader("Risk & Action Summary")
        risk_summary = df.groupby(["Store", "Alert"]).size().reset_index(name="Count")
        fig2 = px.bar(risk_summary, x="Store", y="Count", color="Alert", 
                      title="Risk Distribution")
        fig2.update_layout(height=400)
        st.plotly_chart(fig2, use_container_width=True)
    
# KPI Metrics
    kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns([1,1,1,1,1,1])
    kpi1.metric("Total Records", len(df))
    kpi2.metric("Avg Weekly Sales", f"{df['Weekly_Sales'].mean():,.0f}")
    kpi3.metric("Avg Forecast", f"{df['Forecast'].mean():,.0f}")
    total_high_risk = (df['Alert'] == 'HIGH RISK').sum()
    kpi4.metric("High Risk Alerts", total_high_risk)
    total_low_risk = (df['Alert'] == 'OK').sum()
    kpi5.metric("Low Risk Alerts", total_low_risk)
    kpi6.metric("Model MAE", metrics_text.split('\n')[0].split(': ')[1] if 'MAE' in metrics_text else "N/A")
    
    # Correlation Heatmap
    corr_cols = ['Store', 'Dept', 'Weekly_Sales', 'Forecast']
    corr_df = df[corr_cols].corr()
    fig_corr = px.imshow(corr_df, title="Feature Correlation Heatmap", aspect="auto", color_continuous_scale="RdBu")
    fig_corr.update_layout(height=400)
    st.plotly_chart(fig_corr, use_container_width=True)
    
    
    # Store-wise Total Sales
    st.subheader("Store-wise Total Sales Comparison")
    store_sales = df.groupby('Store')['Weekly_Sales'].sum().reset_index()
    fig_store = px.bar(
        store_sales,
        x='Store',
        y='Weekly_Sales',
        title="Total Sales by Store",
        text_auto=True
    )
    fig_store.update_layout(height=400)
    st.plotly_chart(fig_store, use_container_width=True)
    
    
    st.subheader("Raw Data Preview (Top 100)")
    st.dataframe(df[["Store", "Dept", "Date", "Weekly_Sales", "Forecast", "Alert", "Action"]].head(100), use_container_width=True)

with tab2:
    st.subheader("Inventory Prediction Inputs")
    
    col_input1, col_input2 = st.columns(2)
    with col_input1:
        store = st.number_input("Store", min_value=1, value=1, help="Store ID")
        dept = st.number_input("Dept", min_value=1, value=5, help="Department ID")
    with col_input2:
        selected_date = st.date_input("Date", value=date(2012, 11, 23), key="date")
        is_holiday = st.checkbox("IsHoliday", value=False, key="holiday")
    
    available_stock = st.number_input("Available Stock", min_value=0.0, value=20000.0, help="Current stock level")
    
    if st.button("Predict & Analyze", type="primary", use_container_width=True):
        predicted_sales = predict_sales(store, dept, selected_date, is_holiday)
        st.session_state.predicted_sales = predicted_sales
    else:
        predicted_sales = getattr(st.session_state, 'predicted_sales', 25000.0)
    
    if 'predicted_sales' in st.session_state:
        # Stock ratio
        stock_ratio = min(available_stock / predicted_sales, 1.0) if predicted_sales > 0 else 1.0
        st.progress(stock_ratio, text=f"Stock Coverage: {stock_ratio*100:.1f}%")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            holiday_bonus = 5000 if is_holiday else 0
            st.metric("Predicted Weekly Sales", f"{predicted_sales:,.0f}", delta=f"+{holiday_bonus:,}")
        with col2:
            st.metric("Available Stock", f"{available_stock:,.0f}")
        with col3:
            diff = available_stock - predicted_sales
            st.metric("Net Stock", f"{diff:,.0f}", delta=f"{diff/predicted_sales*100:+.1f}%" if predicted_sales > 0 else "N/A")
        
        # Inventory Visualization
        st.subheader("Inventory vs Demand")
        inventory_df = pd.DataFrame({
            "Category": ["Predicted Sales", "Available Stock"],
            "Value": [predicted_sales, available_stock]
        })
        fig_inv = px.bar(
            inventory_df,
            x="Category",
            y="Value",
            title="Inventory vs Demand Comparison",
            text_auto=True
        )
        st.plotly_chart(fig_inv, use_container_width=True)
        
        if predicted_sales > available_stock:
            order_qty = predicted_sales - available_stock
            st.error("Not Enough Stock!")
            st.warning(f"Action: Order {order_qty:,.0f} units immediately")
        else:
            st.success("Stock Sufficient!")
            st.info("Action: Monitor levels")

