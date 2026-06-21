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
**Backend status:** FastAPI Phase 4 Core Live  
**Dataset status:** cleaned_ocm_data.xlsx Curated  
**Validation status:** Fully integrated with Sklearn Pipeline
        """
    )

    st.markdown("---")
    st.subheader("Phase 4 Roadmap Integration")
    st.markdown(
        """
- Uncertainty / prediction intervals  
- Applicability domain validation  
- Screening & Decision criteria  
- Core Stability index ingestion  
- Multi-objective Pareto trade-off view  
- Ranked batch candidate tables  
        """
    )

    st.markdown("---")
    st.subheader("Developer")

    st.markdown(
        """
**Dr Masomeh Taghipour** CatLife-OCM Platform - Version 1.2.0  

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
        "Temperature (C)",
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

M1_options = [
    "Ba", "Ca", "Ce", "Co", "Cs", "Cu", "Fe", "K", "La", "Li", "Mg",
    "Mn", "Mo", "Na", "Ni", "Pd", "Sr", "Tb", "Ti", "V", "Y", "Zn", "Zr"
]
M2_options = [
    "Ba", "Ca", "Ce", "Co", "Cs", "Cu", "Eu", "Fe", "Hf", "K", "La", "Mg",
    "Mn", "Mo", "Na", "Nd", "Ni", "Pd", "Sr", "Tb", "Ti", "V", "W", "Y",
    "Zn", "Zr", "none"
]
M3_options = [
    "Ba", "Ca", "Ce", "Co", "Cs", "Cu", "Eu", "Fe", "Hf", "La", "Mn",
    "Mo", "Nd", "Ni", "Pd", "Sr", "Tb", "V", "W", "Y", "Zn", "Zr", "none"
]
Support_options = [
    "Al2O3", "BaO", "CaO", "CeO2", "La2O3", "MgO", "SiO2", "TiO2", "ZrO2"
]

with col_m1:
    M1 = st.selectbox(
        "Primary element (M1)",
        M1_options,
        index=M1_options.index("Ba") if "Ba" in M1_options else 0,
    )
with col_m2:
    M2 = st.selectbox(
        "Secondary element (M2)",
        M2_options,
        index=M2_options.index("Mn") if "Mn" in M2_options else 0,
    )
with col_m3:
    M3 = st.selectbox(
        "Tertiary element (M3)",
        M3_options,
        index=M3_options.index("W") if "W" in M3_options else 0,
    )
with col_sup:
    Support = st.selectbox(
        "Support material",
        Support_options,
        index=Support_options.index("SiO2") if "SiO2" in Support_options else 0,
    )

st.caption(
    "Element options are directly derived from the curated OCM dataset "
    "to keep screening within the experimentally validated design space."
)

# === 3. Prediction & analytical insights ===
st.markdown("### 3. Prediction & Analytical Insights")

run_col, info_col = st.columns([1, 2])

with run_col:
    run_prediction = st.button(
        "Run OCM Yield Predictor",
        type="primary",
        help="Send the current operating window and catalyst formulation to the FastAPI backend.",
    )
    run_optimize = st.button(
        "Optimize Operating Window",
        help="Send the current catalyst + baseline conditions to the /optimize backend.",
    )

with info_col:
    st.markdown(
        """
Use this predictor to obtain **C2 yield (%)** estimates. The current Phase 4 backend delivers advanced
uncertainty bounds (P05 - P95), stability metrics, and automated decision screening tags.
        """
    )

# Shared payload for both /predict and /optimize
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

prediction_placeholder = st.empty()
opt_placeholder = st.empty()

# === Phase 5: Prediction call (/predict) ===
if run_prediction:
    with st.spinner("Querying CatLife-OCM Advanced backend..."):
        try:
            response = requests.post(PREDICT_ENDPOINT, json=payload, timeout=TIMEOUT_SEC)
        except requests.exceptions.RequestException as e:
            prediction_placeholder.error(
                f"Failed to contact backend at {PREDICT_ENDPOINT}. Error: {e}"
            )
        else:
            if response.status_code != 200:
                prediction_placeholder.error(
                    f"Backend returned status code {response.status_code}. "
                    f"Response: {response.text}"
                )
            else:
                data = response.json()

                legacy_yield = data.get("legacy", {}).get("predicted_c2_yield_percent", None)
                predictions_block = data.get("predictions", {}).get("c2_yield_pct", {})
                mean_yield = predictions_block.get("mean", legacy_yield)

                p05 = predictions_block.get("p05", "N/A")
                p95 = predictions_block.get("p95", "N/A")

                decision_block = data.get("decision", {})
                label = decision_block.get("label", "unknown")
                reason = decision_block.get("reason", "No screening rationale provided.")
                rank_pct = decision_block.get("rank_percentile", "N/A")

                risk_block = data.get("risk", {})
                domain_score = risk_block.get("applicability_domain", {}).get("score", "N/A")

                if mean_yield is None:
                    prediction_placeholder.warning(
                        "Backend response format unexpected. Critical metrics missing."
                    )
                else:
                    with prediction_placeholder.container():
                        st.markdown("#### Model Inference & Target KPI Metrics")
                        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
                        m_col1.metric("Predicted C2 Yield", f"{mean_yield:.2f} %")
                        m_col2.metric("90% CI Bounds (P05 - P95)", f"{p05} % - {p95} %")
                        m_col3.metric("Dataset Rank Percentile", f"{rank_pct}th percentile")
                        m_col4.metric("Applicability Domain", f"{domain_score}")

                        st.markdown("#### Automated Screening Decision Object")
                        if label == "promising":
                            st.success(f"Status: PROMISING - {reason}")
                        elif label == "moderate":
                            st.info(f"Status: MODERATE - {reason}")
                        else:
                            st.warning(f"Status: LOW YIELD - {reason}")

                        st.markdown("#### OCM Scenario Summary & Metadata")
                        st.markdown(
                            f"""
- **Operating Window Context**: {temp_c:.0f} C, CH4/O2 = {ch4_o2:.1f}, Total Flow = {total_flow:.0f} mL/min, PAr = {par_atm:.2f} atm  
- **Catalyst Structural Formulation**: M1 = {M1}, M2 = {M2}, M3 = {M3}, Support = {Support}  
- **Inference Verification**: Model Pipeline Version: {data.get('model_version', 'N/A')} | Request ID: {data.get('request_id', 'N/A')} | Timestamp: {data.get('metadata', {}).get('timestamp', 'N/A')}
                            """
                        )

# === Phase 6: Optimization call (/optimize) ===
if run_optimize:
    with st.spinner("Running optimizer on CatLife-OCM backend..."):
        try:
            opt_response = requests.post(OPTIMIZE_ENDPOINT, json=payload, timeout=TIMEOUT_SEC)
        except requests.exceptions.RequestException as e:
            opt_placeholder.error(
                f"Failed to contact backend at {OPTIMIZE_ENDPOINT}. Error: {e}"
            )
        else:
            if opt_response.status_code != 200:
                opt_placeholder.error(
                    f"Backend returned status code {opt_response.status_code} for /optimize. "
                    f"Response: {opt_response.text}"
                )
            else:
                opt_data = opt_response.json()
                with opt_placeholder.container():
                    st.markdown("#### Optimization Result (Raw JSON)")
                    st.json(opt_data)

# === 4. Projected catalyst stability ===
st.markdown("### 4. Projected Catalyst Stability Indicators")

st.markdown(
    """
This section processes Time-On-Stream (TOS) stability projections and gradual catalyst deactivation analytics derived natively from backend screening payloads.
"""
)

col_status, col_metrics, col_endpoint = st.columns([1.2, 1.4, 1.4])

with col_status:
    st.markdown("**Current Framework Status:**")
    st.info("Active: Ingesting Phase 4 live estimation matrices.")

with col_metrics:
    st.markdown("**Live Stability Projections:**")
    if "data" in locals() and run_prediction and "stability" in data:
        st.write(f"- Deactivation Rate: {data['stability']['deactivation_rate_pct_per_h']} %/h")
        st.write(f"- Yield Retention (8h): {data['stability']['yield_retention_8h_pct']} %")
        st.write(f"- Summary: {data['stability']['summary']}")
    else:
        st.write("- Deactivation Rate: Run predictor to fetch")
        st.write("- Yield Retention (8h): Run predictor to fetch")
        st.write("- Summary: Awaiting active user query thread")

with col_endpoint:
    st.markdown("**Active Backend Architecture:**")
    st.markdown(
        """
**Endpoint:** /predict (Integrated Object)  
**Schema Mapping:** response['stability']  
        """
    )
