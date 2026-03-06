"""
Ambulatory Care Access & Same-Day Appointment Analytics — WCH Style
Author: Nicholas Steven
Target Role: Data Analyst / Health Informatics Analyst — Women's College Hospital
Repo: github.com/nicholasstevenr/WomensCollegeHospital-health-data-project

No-show prediction (GBM), overbooking Monte Carlo, wait time funnel,
3NTA SPC XmR monitoring.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

PROGRAMS = ["Women's Mental Health","Internal Medicine","Dermatology",
            "Gynaecology","Oncology","Rheumatology","Endocrinology"]
np.random.seed(42)


def simulate_appointments(n: int = 28000, seed: int = 42) -> pd.DataFrame:
    """Simulate WCH outpatient appointment dataset."""
    rng  = np.random.default_rng(seed)
    prog = rng.choice(PROGRAMS, n, p=[0.22,0.18,0.16,0.17,0.12,0.08,0.07])
    lead_days   = rng.exponential(12, n).clip(0, 90).astype(int)
    dow         = rng.integers(0, 5, n)      # weekday
    hour        = rng.integers(8, 18, n)
    income_q    = rng.integers(1, 6, n)
    age         = rng.integers(18, 85, n)
    prior_noshows = rng.choice([0,1,2,3], n, p=[0.65,0.20,0.10,0.05])
    # No-show probability
    p_noshow = (
        0.12
        + 0.06 * (lead_days > 14).astype(float)
        + 0.08 * (prior_noshows >= 1).astype(float)
        + 0.04 * (prog == "Women's Mental Health").astype(float)
        + 0.02 * (income_q == 1).astype(float)
        + rng.normal(0, 0.02, n)
    )
    p_noshow = np.clip(p_noshow, 0.01, 0.45)
    noshow = (rng.random(n) < p_noshow).astype(int)
    return pd.DataFrame({
        "program": prog, "lead_days": lead_days, "dow": dow, "hour": hour,
        "income_q": income_q, "age": age, "prior_noshows": prior_noshows,
        "noshow": noshow,
    })


def noshow_prediction_model(df: pd.DataFrame) -> dict:
    """Gradient boosted classifier for no-show prediction."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import LabelEncoder

    dm = df.copy()
    dm["prog_enc"] = LabelEncoder().fit_transform(dm["program"])
    features = ["lead_days","dow","hour","income_q","age","prior_noshows","prog_enc"]
    X = dm[features].values; y = dm["noshow"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)
    model = GradientBoostingClassifier(n_estimators=100, max_depth=3,
                                        learning_rate=0.05, random_state=42)
    model.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, model.predict_proba(X_te)[:,1])
    imps = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
    print(f"\n── No-Show Prediction (GBM) ──")
    print(f"  AUC-ROC: {auc:.3f}")
    print(f"  Top features:\n{imps.head(4).round(3).to_string()}")
    return {"model": model, "auc": auc, "features": features}


def overbooking_simulation(df: pd.DataFrame,
                            program: str = "Women's Mental Health",
                            n_sim: int = 5000) -> dict:
    """Monte Carlo: optimal overbook slots to minimize cost function."""
    rng  = np.random.default_rng(22)
    sub  = df[df["program"] == program]
    p_ns = sub["noshow"].mean()
    slots_per_session = 12
    results = []
    for overbook in range(0, 5):
        total = slots_per_session + overbook
        costs = []
        for _ in range(n_sim):
            actual_shows = rng.binomial(total, 1 - p_ns)
            empty = max(0, slots_per_session - actual_shows)
            overflow = max(0, actual_shows - slots_per_session)
            cost = empty * 1.0 + overflow * 1.5  # penalty weights
            costs.append(cost)
        results.append({"overbook": overbook, "mean_cost": np.mean(costs),
                         "p_overflow": (np.array(costs) > 0).mean(),
                         "noshow_rate": p_ns})
    best  = min(results, key=lambda x: x["mean_cost"])
    print(f"\n── Overbooking Simulation: {program} (no-show rate {p_ns*100:.1f}%) ──")
    for r in results:
        print(f"  Overbook +{r['overbook']}: mean cost={r['mean_cost']:.2f}")
    print(f"  Optimal: +{best['overbook']} overbook slots")
    return best


def wait_time_3nta_spc(n_weeks: int = 26, seed: int = 42) -> pd.DataFrame:
    """Weekly 3NTA (third next available appointment) XmR chart by program."""
    rng = np.random.default_rng(seed)
    records = []
    targets = {"Gynaecology":14,"Dermatology":21,"Internal Medicine":21,
               "Women's Mental Health":7}
    for prog, target in targets.items():
        base = target * rng.uniform(1.0, 2.2)
        vals = rng.normal(base, base*0.15, n_weeks).clip(1, 120)
        xbar = vals.mean(); mr = np.abs(np.diff(vals)).mean()
        ucl  = xbar + 2.66*mr; lcl = max(0, xbar - 2.66*mr)
        for w, v in enumerate(vals, 1):
            records.append({"week": w, "program": prog, "3nta_days": round(v,1),
                             "cl": round(xbar,1), "ucl": round(ucl,1),
                             "target": target,
                             "signal": (v > ucl) or (v > target * 2)})
    df = pd.DataFrame(records)
    print("\n── 3NTA Wait Time SPC Summary ──")
    for prog in targets:
        sub = df[df["program"] == prog]
        print(f"  {prog}: mean {sub['3nta_days'].mean():.1f}d | "
              f"signals {sub['signal'].sum()} weeks")
    return df


if __name__ == "__main__":
    df   = simulate_appointments()
    mdl  = noshow_prediction_model(df)
    best = overbooking_simulation(df)
    spc  = wait_time_3nta_spc()
