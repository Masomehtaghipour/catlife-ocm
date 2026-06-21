import streamlit as st
import requests
from datetime import datetime

# === Backend configuration ===
BACKEND_URL = "http://127.0.0.1:8000"
PREDICT_ENDPOINT = f"{BACKEND_URL}/predict"
OPTIMIZE_ENDPOINT = f"{BACKEND_URL}/optimize"
TIMEOUT_SEC = 15

st.set_page_config(
    page_title="CatLife-OCM Catalyst Screening",
    page_icon="🧪",
    layout="wide",
)

# === Header ===
st.title("CatLife-OCM: Advanced Catalyst Screening & Operating-Window Intelligence")

st.markdown(
    """
This core interface is part of the **CatLife** platform for data-driven OCM catalyst R&D.  
It ingests curated experimental records, harmonises catalyst composition and operating-window fields,  
and provides **model-based screening signals** so that researchers and industrial engineers  
can prioritise promising catalyst-condition combinations without manually scanning scattered literature tables.
"""
)

# === Sidebar: model, dataset, roadmap, developer ===
with st.sidebar:
    st.header("Model & Dataset")

    st.markdown(
        """
**Backend status:** FastAPI Phase 4/6 Core Live  
**Dataset status:** cleaned_ocm_data.xlsx (curated)  
**Validation status:** Integrated with Sklearn pipeline
        """
    )

    st.markdown("---")
    st.subheader("Roadmap")
    st.markdown(
        """
- Uncertainty / prediction intervals  
- Applicability domain validation  
- Screening & decision criteria  
- Core stability index ingestion  
- Multi-objective Pareto trade-off view  
- Ranked batch candidate tables  
        """
    )

    st.markdown("---")
    st.subheader("Developer")
    st.markdown(
        """
**Dr Masomeh Taghipour** – CatLife-OCM Platform v1.2.0  

Prepared by:  
Dr Masomeh Taghipour  
Email: [masomehtaghipour59@gmail.com](mailto:masomehtaghipour59@gmail.com)
        """
    )

# === 1. Operating window ===
st.markdown("### 1. Operating Window & Reactor Conditions")

col_T, col_ratio, col_flow, col_par = st.columns(4)

with col_T:
    temp_c = st.number_input(
        "Temperature (°C)",
        min_value=600.0,
        max_value=1000.0,
        value=800.0,
        step=10.0,
        help="Reactor temperature for the OCM experiment.",
    )

with col_ratio:
    ch4_o2 = st.number_input(
        "CH4/O2 (mol/mol)",
        min_value=1.0,
        max_value=20.0,
        value=4.0,
        step=0.5,
        help="Feed molar ratio CH4/O2.",
    )

with col_flow:
    total_flow = st.number_input(
        "Total flow (mL/min)",
        min_value=10.0,
        max_value=500.0,
        value=50.0,
        step=5.0,
        help="Total volumetric flow rate at the reactor inlet.",
    )

with col_par:
    par_atm = st.number_input(
        "PAr (atm)",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1,
        help="Partial pressure of inert (Ar) or total pressure.",
    )

# === 2. Catalyst formulation matrix ===
st.markdown("### 2. Catalyst Formulation Matrix")

col_m1, col_m2, col_m3, col_sup = st.columns(4)

M1_options = ["Ba", "Ca", "Ce", "Co", "Cs", "Cu", "Fe", "K", "La", "Li", "Mg", "Mn", "Mo", "Na", "Ni", "Pd", "Sr", "Tb", "Ti", "V", "Y", "Zn", "Zr"]
M2_options = ["Ba", "Ca", "Ce", "Co", "Cs", "Cu", "Eu", "Fe", "Hf", "K", "La", "Mg", "Mn", "Mo", "Na", "Nd", "Ni", "Pd", "Sr", "Tb", "Ti", "V", "Y", "Zn", "Zr"]
M3_options = ["Ba", "Ca", "Ce", "Co", "Cs", "Cu", "Eu", "Fe", "Hf", "La", "Mn", "Mo", "Nd", "Ni", "Pd", "Sr", "Tb", "V", "W", "Y", "Zn", "Zr"]
Support_options = ["Al2O3", "BaO", "CaO", "CeO2", "La2O3", "MgO", "SiO2", "TiO2", "ZrO2"]

with col_m1:
    M1 = st.selectbox("Primary element (M1)", M1_options, index=M1_options.index("Ba"))
with col_m2:
    M2 = st.selectbox("Secondary element (M2)", M2_options, index=M2_options.index("Mn"))
with col_m3:
    M3 = st.selectbox("Tertiary element (M3)", M3_options, index=M3_options.index("W"))
with col_sup:
    Support = st.selectbox("Support material", Support_options, index=Support_options.index("SiO2"))

st.caption(
    "Element options are directly derived from the curated OCM dataset to keep screening within the experimentally validated design space."
)

# === 3. Phase 4: Prediction & analytical insights ===
st.markdown("### 3. Prediction & Analytical Insights")

run_col, info_col = st.columns([1, 2])

with run_col:
    run_prediction = st.button(
        "Run OCM Yield Predictor",
        type="primary",
        help="Send the current operating window and catalyst formulation to the FastAPI backend.",
    )

with info_col:
    st.markdown(
        """
Use this predictor to obtain **C2 yield (%)** estimates.  
The current backend returns the core yield prediction; advanced uncertainty objects can be added later.
        """
    )

prediction_placeholder = st.empty()

if run_prediction:
    payload = {
        "Temp_C": temp_c,
        "CH4_O2": ch4_o2,
        "Total_flow": total_flow,
        "PAr": par_atm,
        "M1": M1,
        "M2": M2,
        "M3": M3,
        "Support": Support,
    }

    with st.spinner("Querying CatLife-OCM prediction backend..."):
        try:
            response = requests.post(PREDICT_ENDPOINT, json=payload, timeout=TIMEOUT_SEC)
        except requests.exceptions.RequestException as e:
            prediction_placeholder.error(f"Failed to contact backend at {PREDICT_ENDPOINT}. Error: {e}")
        else:
            if response.status_code != 200:
                prediction_placeholder.error(
                    f"Backend returned status code {response.status_code}. Response: {response.text}"
                )
            else:
                data = response.json()
                mean_yield = data.get("predicted_c2_yield_percent", None)

                if mean_yield is None:
                    prediction_placeholder.warning("Backend response format unexpected. No yield found.")
                else:
                    with prediction_placeholder.container():
                        st.markdown("#### Model Inference & Target KPI Metrics")
                        m_col1, m_col2 = st.columns(2)
                        m_col1.metric("Predicted C2 yield", f"{mean_yield:.2f} %")
                        m_col2.metric(
                            "Operating window",
                            f"{temp_c:.0f} °C, CH4/O2 = {ch4_o2:.1f}, "
                            f"Flow = {total_flow:.0f} mL/min, PAr = {par_atm:.2f} atm",
                        )

                        st.markdown("#### OCM Scenario Summary & Metadata")
                        st.markdown(
                            f"""
- **Catalyst structural formulation**: M1 = {M1}, M2 = {M2}, M3 = {M3}, Support = {Support}  
- **Inference timestamp (local)**: {datetime.now().isoformat(timespec="seconds")}
                            """
                        )

# === 4. Phase 6: Optimization-based operating window recommendation ===
st.markdown("### 4. Phase 6: Risk-aware Operating Window Optimization")

opt_col_left, opt_col_right = st.columns([1, 2])

with opt_col_left:
    st.markdown("**Input recap for optimization**")
    st.write(
        f"- Catalyst: M1 = {M1}, M2 = {M2}, M3 = {M3}, Support = {Support}\n"
        f"- Feed ratio: CH4/O2 = {ch4_o2:.2f}"
    )
    run_optimize = st.button(
        "🚀 Optimize Operating Window",
        type="primary",
        help="Use the Phase 6 optimizer to recommend an operating window for this catalyst and feed ratio.",
    )

with opt_col_right:
    st.markdown(
        """
This section upgrades the model from **passive prediction** to an **active, uncertainty-aware decision assistant**.  
Given the fixed catalyst identity and CH4/O2 ratio, the backend searches the operating space to propose  
a high-yield operating window while penalizing predictive uncertainty and flagging risky recommendations.
        """
    )

opt_placeholder = st.empty()

if run_optimize:
    payload_opt = {
        "CH4_O2": ch4_o2,
        "M1": M1,
        "M2": M2,
        "M3": M3,
        "Support": Support,
    }

    with st.spinner("Running Phase 6 optimizer on CatLife-OCM backend..."):
        try:
            resp_opt = requests.post(OPTIMIZE_ENDPOINT, json=payload_opt, timeout=TIMEOUT_SEC)
        except requests.exceptions.RequestException as e:
            opt_placeholder.error(f"Failed to contact /optimize endpoint. Error: {e}")
        else:
            if resp_opt.status_code != 200:
                opt_placeholder.error(
                    f"/optimize returned status code {resp_opt.status_code}. Response: {resp_opt.text}"
                )
            else:
                data_opt = resp_opt.json()

                x_opt = data_opt.get("x_opt", {})
                preds = data_opt.get("predictions", {}).get("c2_yield_pct", {})
                unc_width = data_opt.get("uncertainty_width", None)
                status = data_opt.get("status", "UNKNOWN")
                system_logic = data_opt.get("system_logic", {})
                opt_settings = data_opt.get("optimization_settings", {})
                meta = data_opt.get("metadata", {})

                temp_opt = x_opt.get("Temp_C", None)
                flow_opt = x_opt.get("Total_flow", None)
                par_opt = x_opt.get("PAr", None)

                mean_y = preds.get("mean", None)
                p05_y = preds.get("p05", None)
                p95_y = preds.get("p95", None)

                with opt_placeholder.container():
                    # 1. Recommended operating window
                    st.subheader("✅ Recommended operating window")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Reactor temperature", f"{temp_opt:.1f} °C" if temp_opt is not None else "N/A")
                    c2.metric("Total flow", f"{flow_opt:.1f} mL/min" if flow_opt is not None else "N/A")
                    c3.metric("PAr (inert pressure)", f"{par_opt:.2f} atm" if par_opt is not None else "N/A")

                    # 2. Predicted C2 yield and uncertainty
                    st.divider()
                    st.subheader("📊 Predicted C2 yield and uncertainty")

                    if mean_y is not None:
                        st.write(f"Mean predicted C2 yield at recommended window: **{mean_y:.2f}%**")

                        max_target = 30.0  # approximate upper bound for visualization
                        st.progress(min(mean_y / max_target, 1.0))

                        if None not in (p05_y, p95_y, unc_width):
                            st.info(
                                f"Prediction interval (5–95%): "
                                f"**{p05_y:.2f}% to {p95_y:.2f}%** "
                                f"(width = {unc_width:.2f} %-points)"
                            )
                        else:
                            st.info("Prediction interval data not fully available.")
                    else:
                        st.warning("Mean C2 yield prediction is not available in /optimize response.")

                    # 3. Uncertainty / safety status with colors
                    st.divider()
                    st.subheader("🛡️ Uncertainty-aware safety status")

                    if status == "SAFE":
                        st.success("Uncertainty status: SAFE (prediction interval within acceptable width).")
                    elif status == "CAUTION":
                        st.warning("Uncertainty status: CAUTION (interval width near or above acceptable limit).")
                    else:
                        st.error(f"Uncertainty status: {status}")

                    # 4. System logic and optimization mode
                    with st.expander("System logic & optimization mode"):
                        st.markdown(
                            f"**Mode:** {system_logic.get('mode', 'N/A')}\n\n"
                            f"{system_logic.get('description', '')}"
                        )
                        if opt_settings:
                            st.markdown("**Optimization settings:**")
                            st.json(opt_settings)

                    # 5. Metadata for audit / traceability
                    st.caption(
                        f"Request ID: {meta.get('request_id', 'N/A')} | "
                        f"Time (UTC): {meta.get('timestamp', 'N/A')}"
                    )
