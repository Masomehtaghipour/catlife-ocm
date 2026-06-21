import streamlit as st
import requests

st.set_page_config(page_title="CatLife - OCM Yield Predictor", layout="centered")

st.title("🔬 CatLife: OCM Performance Platform")
st.markdown("Predicting $C_2$ Yield based on Catalyst Formulation and Operating Conditions.")

st.sidebar.header("ℹ️ Platform Info")
st.sidebar.info("This dashboard connects to the secure FastAPI backend on Port 8000 to serve real-time machine learning predictions.")

# Form to group all inputs together nicely
with st.form("prediction_form"):
    st.subheader("📊 1. Operating Conditions")
    
    col1, col2 = st.columns(2)
    with col1:
        temp_c = st.slider("Temperature (°C)", min_value=400.0, max_value=1000.0, value=800.0, step=10.0)
        ch4_o2 = st.slider("CH4/O2 Ratio (mol/mol)", min_value=1.0, max_value=10.0, value=4.0, step=0.1)
    with col2:
        total_flow = st.slider("Total Flow (mL/min)", min_value=10.0, max_value=500.0, value=300.0, step=10.0)
        par_atm = st.slider("PAr (atm)", min_value=0.0, max_value=1.0, value=0.0, step=0.05)

    st.subheader("🧪 2. Catalyst Formulation")
    
    col3, col4 = st.columns(2)
    with col3:
        m1 = st.text_input("Metal 1 (M1)", value="Mn")
        m2 = st.text_input("Metal 2 (M2)", value="Na")
    with col4:
        m3 = st.text_input("Metal 3 (M3)", value="None")
        support = st.text_input("Support", value="SiO2")

    # The submit button
    submit_btn = st.form_submit_button("Predict C₂ Yield")

if submit_btn:
    st.warning("UI layout is ready! Next step is connecting this button to the FastAPI backend.")
