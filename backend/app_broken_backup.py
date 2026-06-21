def make_objective(
    ch4_o2: float,
    m1: str,
    m2: str,
    m3: str,
    support: str,
    safety_factor: float = 0.5,
    max_uncertainty: float = 15.0,
):
    def objective(x):
        temp_c, total_flow, par = x

        mean, p05, p95, uncertainty = evaluate_qrf_for_conditions(
            temp_c,
            ch4_o2,
            total_flow,
            par,
            m1,
            m2,
            m3,
            support,
        )

        if uncertainty > max_uncertainty:
            return 1e6 + (uncertainty - max_uncertainty)

        score = mean - (safety_factor * uncertainty)
        return -score

    return objective
