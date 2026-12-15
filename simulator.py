import numpy as np
import pandas as pd

DEFAULT_TASKS = pd.DataFrame(
    [
        {"Task": "Architecture & Core API", "Opt_Cost": 1.8, "Likely_Cost": 2.4, "Pess_Cost": 3.5, "Opt_Wks": 4, "Likely_Wks": 6, "Pess_Wks": 9},
        {"Task": "Payment Gateway Integration", "Opt_Cost": 2.0, "Likely_Cost": 2.8, "Pess_Cost": 4.2, "Opt_Wks": 5, "Likely_Wks": 7, "Pess_Wks": 11},
        {"Task": "Cloud Infra & Security (PCI)", "Opt_Cost": 1.2, "Likely_Cost": 1.6, "Pess_Cost": 2.5, "Opt_Wks": 3, "Likely_Wks": 4, "Pess_Wks": 7},
        {"Task": "QA, Load Testing & UAT", "Opt_Cost": 0.9, "Likely_Cost": 1.3, "Pess_Cost": 2.1, "Opt_Wks": 2, "Likely_Wks": 3, "Pess_Wks": 6},
        {"Task": "Cutover & Hypercare", "Opt_Cost": 0.5, "Likely_Cost": 0.8, "Pess_Cost": 1.4, "Opt_Wks": 1, "Likely_Wks": 2, "Pess_Wks": 4},
    ]
)


def run_monte_carlo(tasks_df: pd.DataFrame, n_sims: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    total_costs = np.zeros(n_sims)
    total_weeks = np.zeros(n_sims)

    for _, row in tasks_df.iterrows():
        c_opt, c_lik, c_pes = float(row["Opt_Cost"]), float(row["Likely_Cost"]), float(row["Pess_Cost"])
        w_opt, w_lik, w_pes = float(row["Opt_Wks"]), float(row["Likely_Wks"]), float(row["Pess_Wks"])

        # Ensure valid ordering low <= mode <= high
        c_low, c_high = min(c_opt, c_pes), max(c_opt, c_pes)
        c_mode = min(max(c_lik, c_low), c_high)
        w_low, w_high = min(w_opt, w_pes), max(w_opt, w_pes)
        w_mode = min(max(w_lik, w_low), w_high)

        total_costs += rng.triangular(c_low, c_mode, c_high, size=n_sims)
        total_weeks += rng.triangular(w_low, w_mode, w_high, size=n_sims)

    return total_costs, total_weeks
