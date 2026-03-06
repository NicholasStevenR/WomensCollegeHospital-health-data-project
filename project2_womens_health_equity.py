"""
Women's Health Equity Analytics — Cancer Screening & SDOH Disparities
Author: Nicholas Steven
Target Role: Data Analyst / Health Informatics Analyst — Women's College Hospital
Repo: github.com/nicholasstevenr/WomensCollegeHospital-health-data-project

Age-standardized screening rates, equity decomposition, ethnocultural
disparity regression, outreach priority scoring, KM screening funnel.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SUPPRESSION_THRESHOLD = 5
STD_POP_5YR = {"50-54":6.8,"55-59":6.5,"60-64":5.8,"65-69":5.2,"70-74":4.0}
np.random.seed(42)

TORONTO_FSAS = [
    "M4N","M4P","M4R","M4S","M4T","M4V","M5A","M5B","M5G","M5H",
    "M5N","M5P","M5R","M5S","M6A","M6B","M6C","M6G","M6H","M6J",
    "M6K","M6M","M6N","M9A","M9B","M9C","M9M","M9N","M9R","M9V",
]


def simulate_screening_data(n_women: int = 16000, seed: int = 42) -> pd.DataFrame:
    """Simulate WCH catchment women aged 50-74 with screening and SDOH variables."""
    rng  = np.random.default_rng(seed)
    fsa  = rng.choice(TORONTO_FSAS, n_women)
    # Northwest / Scarborough FSAs = higher deprivation
    dep_map = {f: (1 if f in ["M6A","M6B","M6C","M6G","M6H","M6J","M6K","M6M","M6N",
                               "M9A","M9B","M9C","M9M","M9N","M9R","M9V"] else 3)
               for f in TORONTO_FSAS}
    income_q    = np.array([rng.integers(max(1, dep_map[f]-1), min(5, dep_map[f]+2))
                             for f in fsa]).clip(1, 5)
    age_band    = rng.choice(list(STD_POP_5YR.keys()), n_women,
                              p=[v/sum(STD_POP_5YR.values()) for v in STD_POP_5YR.values()])
    rec_immig   = rng.random(n_women) < (0.15 + 0.20 * (income_q <= 2).astype(float))
    vis_minority= rng.random(n_women) < (0.30 + 0.15 * (income_q <= 2).astype(float))
    gp_attached = rng.random(n_women) < (0.88 - 0.06 * (income_q <= 2).astype(float))

    # Screening rates (income + immigrant gradients)
    p_mammo = 0.668 - 0.05*(3 - income_q)/2 - 0.08*rec_immig - 0.04*vis_minority.astype(float)
    p_pap   = 0.618 - 0.04*(3 - income_q)/2 - 0.10*rec_immig
    p_crcs  = 0.562 - 0.04*(3 - income_q)/2 - 0.06*rec_immig

    mammo = (rng.random(n_women) < np.clip(p_mammo, 0.25, 0.92)).astype(int)
    pap   = (rng.random(n_women) < np.clip(p_pap,   0.25, 0.88)).astype(int)
    crcs  = (rng.random(n_women) < np.clip(p_crcs,  0.20, 0.85)).astype(int)

    # Days from GP visit to mammography (screening funnel)
    days_to_mammo = rng.exponential(30 + 20*(3 - income_q), n_women).clip(1, 365).astype(int)

    return pd.DataFrame({
        "fsa": fsa, "income_q": income_q, "age_band": age_band,
        "rec_immigrant": rec_immig.astype(int),
        "visible_minority": vis_minority.astype(int),
        "gp_attached": gp_attached.astype(int),
        "mammo": mammo, "pap": pap, "crcs": crcs,
        "days_to_mammo": days_to_mammo,
    })


def equity_gap_analysis(df: pd.DataFrame, indicator: str = "mammo") -> dict:
    """Absolute and relative gap; Concentration Index."""
    grp = df.groupby("income_q")[indicator].mean().reset_index()
    grp["rate_pct"] = grp[indicator] * 100
    q1 = grp.loc[grp["income_q"]==1, "rate_pct"].values[0]
    q5 = grp.loc[grp["income_q"]==5, "rate_pct"].values[0]
    abs_gap = q5 - q1
    rel_gap = q5 / q1
    # Concentration Index (simplified rank-based)
    df2 = df.sort_values("income_q").reset_index(drop=True)
    n   = len(df2); rank = (np.arange(1, n+1) - 0.5) / n
    mu  = df2[indicator].mean()
    CI  = 2 * np.cov(rank, df2[indicator].values)[0,1] / mu if mu > 0 else 0
    print(f"\n── Equity Gap: {indicator} ──")
    print(f"  Q1={q1:.1f}%  Q5={q5:.1f}%")
    print(f"  Absolute gap: {abs_gap:.1f}pp | Relative gap: {rel_gap:.2f}x")
    print(f"  Concentration Index (pro-rich): {CI:.3f}")
    return {"abs_gap": abs_gap, "rel_gap": rel_gap, "CI": CI}


def ethnocultural_disparity_regression(df: pd.DataFrame) -> dict:
    """FSA-level: screening rate ~ visible_minority% + rec_immigrant% + income_q."""
    from statsmodels.formula.api import ols
    fsa_agg = df.groupby("fsa").agg(
        mammo_rate = ("mammo","mean"),
        pap_rate   = ("pap","mean"),
        income_q   = ("income_q","mean"),
        vis_min_pct= ("visible_minority","mean"),
        rec_imm_pct= ("rec_immigrant","mean"),
        gp_att_pct = ("gp_attached","mean"),
        n          = ("mammo","count"),
    ).reset_index()
    fsa_agg[["mammo_rate","vis_min_pct","rec_imm_pct"]] *= 100
    fsa_agg.loc[fsa_agg["n"] < SUPPRESSION_THRESHOLD, "mammo_rate"] = np.nan
    fsa_agg = fsa_agg.dropna()
    model = ols("mammo_rate ~ vis_min_pct + rec_imm_pct + income_q + gp_att_pct",
                data=fsa_agg).fit(cov_type="HC3")
    print(f"\n── Ethnocultural Disparity Regression (HC3) ──")
    print(f"  R²={model.rsquared:.2f}")
    for var in ["vis_min_pct","rec_imm_pct","income_q"]:
        b = model.params.get(var,0); p = model.pvalues.get(var,1)
        print(f"  {var}: β={b:.2f}  p={p:.3f}")
    return {"model": model}


def outreach_priority_score(df: pd.DataFrame) -> pd.DataFrame:
    """Rank FSAs on composite outreach need score."""
    agg = df.groupby("fsa").agg(
        mammo_rate  = ("mammo","mean"),
        income_q    = ("income_q","mean"),
        rec_imm_pct = ("rec_immigrant","mean"),
        gp_att_pct  = ("gp_attached","mean"),
        n           = ("mammo","count"),
    ).reset_index()
    # Normalize and invert where needed (lower mammo = higher need)
    for col, invert in [("mammo_rate",True),("income_q",True),
                         ("rec_imm_pct",False),("gp_att_pct",True)]:
        mn = agg[col].min(); mx = agg[col].max()
        norm = (agg[col] - mn) / (mx - mn + 1e-9)
        agg[f"{col}_norm"] = 1 - norm if invert else norm
    agg["outreach_score"] = (
        agg["mammo_rate_norm"] * 0.35 +
        agg["income_q_norm"]   * 0.25 +
        agg["rec_imm_pct_norm"]* 0.25 +
        agg["gp_att_pct_norm"] * 0.15
    ) * 100
    top5 = agg.sort_values("outreach_score", ascending=False).head(5)
    print("\n── Top 5 Outreach Priority FSAs ──")
    print(top5[["fsa","mammo_rate","income_q","rec_imm_pct","outreach_score"]].round(2).to_string(index=False))
    return agg


def screening_funnel_km(df: pd.DataFrame) -> pd.DataFrame:
    """KM time-to-mammography by income quintile."""
    t_grid  = np.arange(0, 181, 5)
    records = []
    for q in [1, 3, 5]:
        sub = df[df["income_q"] == q]
        t   = sub["days_to_mammo"].values
        S   = 1.0
        for ti in t_grid:
            at_risk = (t >= ti).sum(); events = ((t >= ti) & (t <= ti+5)).sum()
            if at_risk > 0: S *= (1 - events / at_risk)
            records.append({"income_q": f"Q{q}", "day": ti, "pct_not_screened": S*100})
    km = pd.DataFrame(records)
    for q in ["Q1","Q3","Q5"]:
        row = km[(km["income_q"]==q) & (km["day"]==60)]
        if len(row):
            print(f"  {q}: {row['pct_not_screened'].values[0]:.1f}% not yet screened at day 60")
    return km


if __name__ == "__main__":
    df  = simulate_screening_data()
    eq  = equity_gap_analysis(df, "mammo")
    equity_gap_analysis(df, "pap")
    reg = ethnocultural_disparity_regression(df)
    pri = outreach_priority_score(df)
    km  = screening_funnel_km(df)
    print("\n── Screening Rates by Income Quintile ──")
    print(df.groupby("income_q")[["mammo","pap","crcs"]].mean().mul(100).round(1).to_string())
