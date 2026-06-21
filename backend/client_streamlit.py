import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"


def call_predict(payload):
    url = f"{API_URL}/predict"
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def call_optimize(opt_payload):
    url = f"{API_URL}/optimize"
    resp = requests.post(url, json=opt_payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def main():
    st.set_page_config(page_title="OCM Yield Predictor & Optimizer", layout="centered")

    st.title("OCM Yield Predictor & Optimizer")

    st.markdown("### Catalyst and operating conditions")

    # Catalyst composition
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        m1 = st.text_input("M1", value="Ni")
    with col2:
        m2 = st.text_input("M2", value="Cu")
    with col3:
        m3 = st.text_input("M3", value="none")
    with col4:
        support = st.text_input("Support", value="Al2O3")

    # Operating conditions
    col5, col6, col7, col8 = st.columns(4)
    with col5:
        temp_c = st.number_input(
            "Temp (°C)", min_value=600.0, max_value=900.0, value=750.0, step=10.0
        )
    with col6:
        ch4_o2 = st.number_input(
            "CH4/O2 (mol/mol)", min_value=0.5, max_value=5.0, value=2.0, step=0.1
        )
    with col7:
        total_flow = st.number_input(
            "Total flow (mL/min)",
            min_value=20.0,
            max_value=300.0,
            value=100.0,
            step=5.0,
        )
    with col8:
        par = st.number_input(
            "PAr (atm)", min_value=0.5, max_value=3.0, value=1.0, step=0.1
        )

    st.markdown("---")

    # Buttons
    col_run, col_opt = st.columns(2)

    # Session state
    if "predict_result" not in st.session_state:
        st.session_state["predict_result"] = None
    if "opt_result" not in st.session_state:
        st.session_state["opt_result"] = None

    baseline_payload = {
        "Temp_C": temp_c,
        "CH4_O2": ch4_o2,
        "Total_flow": total_flow,
        "PAr": par,
        "M1": m1,
        "M2": m2,
        "M3": m3,
        "Support": support,
    }

    # Run predictor
    with col_run:
        if st.button("Run OCM Yield Predictor"):
            try:
                result = call_predict(baseline_payload)
                st.session_state["predict_result"] = result
            except Exception as e:
                st.error(f"Error calling /predict: {e}")

    # Run optimizer
    with col_opt:
        if st.button("Optimize Operating Window"):
            opt_payload = {
                "CH4_O2": ch4_o2,
                "M1": m1,
                "M2": m2,
                "M3": m3,
                "Support": support,
            }
            try:
                opt_result = call_optimize(opt_payload)
                st.session_state["opt_result"] = opt_result
            except Exception as e:
                st.error(f"Error calling /optimize: {e}")

    # Show /predict result
    if st.session_state["predict_result"] is not None:
        pr = st.session_state["predict_result"]
        st.markdown("### Prediction result (/predict)")

        mean = pr["predictions"]["c2_yield_pct"]["mean"]
        p05 = pr["predictions"]["c2_yield_pct"]["p05"]
        p95 = pr["predictions"]["c2_yield_pct"]["p95"]
        uw = pr["risk"]["uncertainty_width"]
        status = pr["risk"]["status"]

        st.write(f"**Mean C2 yield:** {mean:.2f} %")
        st.write(f"**P05:** {p05:.2f} %, **P95:** {p95:.2f} %")
        st.write(f"**Uncertainty width:** {uw:.2f} → **{status}**")

    # Show /optimize result
    if st.session_state["opt_result"] is not None:
        opt = st.session_state["opt_result"]
        st.markdown("### Optimization result (/optimize)")

        x_opt = opt["x_opt"]
        mean_opt = opt["predictions"]["c2_yield_pct"]["mean"]
        p05_opt = opt["predictions"]["c2_yield_pct"]["p05"]
        p95_opt = opt["predictions"]["c2_yield_pct"]["p95"]
        uw_opt = opt["uncertainty_width"]
        status_opt = opt["status"]

        st.markdown("#### Baseline vs optimized conditions")

        col_b, col_o = st.columns(2)
        with col_b:
            st.write("**Baseline (user input)**")
            st.write(f"Temp: {temp_c:.2f} °C")
            st.write(f"Flow: {total_flow:.2f} mL/min")
            st.write(f"PAr:  {par:.2f} atm")
        with col_o:
            st.write("**Optimized**")
            st.write(f"Temp: {x_opt['Temp_C']:.2f} °C")
            st.write(f"Flow: {x_opt['Total_flow']:.2f} mL/min")
            st.write(f"PAr:  {x_opt['PAr']:.2f} atm")

        d_temp = x_opt["Temp_C"] - temp_c
        d_flow = x_opt["Total_flow"] - total_flow
        d_par = x_opt["PAr"] - par

        st.markdown("#### Changes (Δ)")

        st.write(f"Δ Temp: {d_temp:+.2f} °C")
        st.write(f"Δ Flow: {d_flow:+.2f} mL/min")
        st.write(f"Δ PAr:  {d_par:+.2f} atm")

        st.markdown("#### Optimized yield and uncertainty")
        st.write(f"**Mean C2 yield (opt):** {mean_opt:.2f} %")
        st.write(f"**P05:** {p05_opt:.2f} %, **P95:** {p95_opt:.2f} %")
        st.write(f"**Uncertainty width (opt):** {uw_opt:.2f} → **{status_opt}**")

        if status_opt == "SAFE":
            st.success(
                "Optimizer suggests conditions in the SAFE region with acceptable uncertainty. "
                "Parameters were adjusted to improve expected yield while remaining within a safe window."
            )
        else:
            st.warning(
                "Optimizer suggests a CAUTION region. "
                "Expected yield is improved, but uncertainty remains high. "
                "Consider using a more conservative setting or tighter operating window."
            )


if __name__ == "__main__":
    main()
