#!/usr/bin/env python3
"""Dual-Trigger currency-crisis model: Probit & Logit with marginal effects."""
import numpy as np, pandas as pd, json, warnings
warnings.filterwarnings("ignore")
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import statsmodels.formula.api as smf

np.random.seed(42)
DATA = "/sessions/amazing-kind-fermat/mnt/闲鱼Claude代问/Final_Panel_Data.xlsx"
OUT = "/sessions/amazing-kind-fermat/mnt/outputs/"

df = pd.read_excel(DATA)
df["date"] = pd.to_datetime(df["Time_ID"])
df = df.sort_values(["Country_ID", "date"]).reset_index(drop=True)

KW = ["USD","dollar_exchange_rate","exchange_rate","inflation",
      "currency_depreciation","currency_crisis","capital_flight","safe_haven_dollar"]

# ---------- 1. Crisis dummy: monthly depreciation > 5% ----------
# Exchange_Rate = local currency units per USD (higher => depreciation)
df["dep_rate"] = df.groupby("Country_ID")["Exchange_Rate"].pct_change()
df["crisis"] = (df["dep_rate"] > 0.05).astype(float)

# ---------- 2. FX Momentum = 1-month lagged depreciation rate ----------
df["fx_momentum"] = df.groupby("Country_ID")["dep_rate"].shift(1)

# ---------- 3. Controls: log reserves, log FX level ----------
df["log_reserves"] = np.log(df["FX_Reserves"].replace(0, np.nan))
df["log_fx_level"] = np.log(df["Exchange_Rate"].replace(0, np.nan))

# ---------- 4. Sentiment (1-month lag) ----------
# VADER polarity: -1 panic .. +1 euphoria. The PPT models the PANIC channel, so we
# use Negative Sentiment = -polarity (higher value = more negative/panicked news).
df["neg_sentiment"] = -df["Sentiment_Score"]
df["sentiment_lag"] = df.groupby("Country_ID")["neg_sentiment"].shift(1)

# ---------- 5. Velocity: PCA index of 8 panic keywords -> 1st diff -> lag ----------
# Standardize the 8 keyword series, take first principal component = panic search index
scaler = StandardScaler()
Z = scaler.fit_transform(df[KW].values)
pca = PCA(n_components=1)
pc1 = pca.fit_transform(Z).ravel()
# orient so higher PC = more panic (positive loading on currency_crisis)
load = pca.components_[0]
if load[KW.index("currency_crisis")] < 0:
    pc1 = -pc1; load = -load
df["panic_index"] = pc1
# first difference within country = velocity (acceleration of panic attention)
df["velocity_raw"] = df.groupby("Country_ID")["panic_index"].diff()
# lag one month so it predicts crisis in month t
df["velocity_lag"] = df.groupby("Country_ID")["velocity_raw"].shift(1)
# standardize velocity to SD units (so marginal effect reads "per 1 SD shock")
df["velocity"] = (df["velocity_lag"] - df["velocity_lag"].mean()) / df["velocity_lag"].std()

# ---------- 6. Dual-Trigger interaction: Velocity x Sentiment ----------
df["interaction"] = df["velocity"] * df["sentiment_lag"]

# ---------- Estimation sample ----------
VARS = ["crisis","log_reserves","log_fx_level","fx_momentum",
        "sentiment_lag","velocity","interaction"]
est = df.dropna(subset=VARS).copy()

# winsorize fx_momentum lightly (a few hyperinflation outliers) at 1%/99%
lo, hi = est["fx_momentum"].quantile([0.01,0.99])
est["fx_momentum"] = est["fx_momentum"].clip(lo,hi)

print("Estimation sample N =", len(est), "| crises =", int(est['crisis'].sum()),
      f"({100*est['crisis'].mean():.2f}%)")
print("PCA explained variance ratio (PC1):", round(float(pca.explained_variance_ratio_[0]),4))
loadings = dict(zip(KW, np.round(load,3)))
print("PC1 loadings:", loadings)

formula = "crisis ~ log_reserves + log_fx_level + fx_momentum + sentiment_lag + velocity + interaction"

def fit_report(model_kind, data):
    if model_kind=="probit":
        m = smf.probit(formula, data=data).fit(disp=0)
    else:
        m = smf.logit(formula, data=data).fit(disp=0)
    mfx = m.get_margeff(at="overall", method="dydx")  # average marginal effects
    res = {
        "n": int(m.nobs),
        "llf": float(m.llf), "llnull": float(m.llnull),
        "pseudo_r2": float(m.prsquared),
        "aic": float(m.aic), "bic": float(m.bic),
        "params": {k: float(v) for k,v in m.params.items()},
        "bse": {k: float(v) for k,v in m.bse.items()},
        "pvalues": {k: float(v) for k,v in m.pvalues.items()},
        "z": {k: float(v) for k,v in m.tvalues.items()},
        "ame": {k: float(v) for k,v in zip(m.params.index[1:], mfx.margeff)},
        "ame_se": {k: float(v) for k,v in zip(m.params.index[1:], mfx.margeff_se)},
        "ame_p": {k: float(v) for k,v in zip(m.params.index[1:], mfx.pvalues)},
    }
    return m, res

mp, rp = fit_report("probit", est)
ml, rl = fit_report("logit", est)
print("\nPROBIT pseudo-R2:", round(rp["pseudo_r2"],4), "| LOGIT pseudo-R2:", round(rl["pseudo_r2"],4))
print("PROBIT velocity AME:", round(rp["ame"]["velocity"],6),
      "| interaction AME:", round(rp["ame"]["interaction"],6))

# ---------- Ai-Norton-style conditional marginal effect of Velocity ----------
# In a nonlinear model the effect of velocity = phi(xb) * (b_vel + b_int * sentiment),
# averaged over the sample. Evaluate at low / mean / high negative-sentiment.
def cond_me_velocity(m, data, sent_vals):
    b_vel = m.params["velocity"]; b_int = m.params["interaction"]
    X = m.model.exog; xb = X @ m.params.values
    is_probit = "Probit" in type(m.model).__name__
    from scipy.stats import norm
    if is_probit:
        dens = norm.pdf(xb)
    else:
        p = 1/(1+np.exp(-xb)); dens = p*(1-p)
    out = {}
    for label, sv in sent_vals.items():
        out[label] = float(np.mean(dens*(b_vel + b_int*sv)))
    return out

sv = {"panic_p90": float(est["sentiment_lag"].quantile(0.90)),
      "mean":      float(est["sentiment_lag"].mean()),
      "calm_p10":  float(est["sentiment_lag"].quantile(0.10))}
cond_probit = cond_me_velocity(mp, est, sv)
print("Conditional ME of velocity (probit):", {k: round(v,6) for k,v in cond_probit.items()},
      "| sentiment levels:", {k: round(v,3) for k,v in sv.items()})

# Predicted-probability curves: vary velocity over a grid at panic vs calm sentiment,
# holding other covariates at their means.
grid = np.linspace(est["velocity"].quantile(0.02), est["velocity"].quantile(0.98), 60)
means = est[["log_reserves","log_fx_level","fx_momentum"]].mean()
pp = {"velocity_grid": grid.tolist()}
for label, sv_ in [("panic", sv["panic_p90"]), ("calm", sv["calm_p10"])]:
    Xg = pd.DataFrame({
        "Intercept": 1.0, "log_reserves": means["log_reserves"],
        "log_fx_level": means["log_fx_level"], "fx_momentum": means["fx_momentum"],
        "sentiment_lag": sv_, "velocity": grid, "interaction": grid*sv_})
    Xg = Xg[mp.params.index]
    pp[label] = mp.predict(Xg).tolist()

# ---------- Heterogeneity: resilient vs vulnerable ----------
# Resilience proxy = currency stability: country-level volatility of monthly
# depreciation. Low volatility => resilient currency; high volatility => vulnerable.
cvol = est.groupby("Country_ID")["dep_rate"].std()
med = cvol.median()
resilient = set(cvol[cvol <= med].index)   # low volatility = resilient
est["group"] = np.where(est["Country_ID"].isin(resilient),"Resilient","Vulnerable")

sub = {}
for g in ["Resilient","Vulnerable"]:
    d = est[est["group"]==g]
    _, r = fit_report("probit", d)
    sub[g] = r
    sub[g]["countries"] = sorted(est[est["group"]==g]["Country_ID"].unique().tolist())
print("\nResilient countries:", sub["Resilient"]["countries"])
print("Vulnerable countries:", sub["Vulnerable"]["countries"])
print("Resilient velocity AME:", round(sub["Resilient"]["ame"]["velocity"],6),
      "| Vulnerable velocity AME:", round(sub["Vulnerable"]["ame"]["velocity"],6))
print("Pseudo-R2 resilient/vulnerable:", round(sub["Resilient"]["pseudo_r2"],4),
      round(sub["Vulnerable"]["pseudo_r2"],4))

# ---------- Save everything ----------
results = {
    "sample": {
        "n": int(len(est)), "n_countries": int(est["Country_ID"].nunique()),
        "n_periods": int(est["date"].nunique()),
        "crisis_count": int(est["crisis"].sum()),
        "crisis_rate": float(est["crisis"].mean()),
        "period_start": str(est["date"].min().date()),
        "period_end": str(est["date"].max().date()),
        "pca_evr": float(pca.explained_variance_ratio_[0]),
        "pca_loadings": {k: float(v) for k,v in zip(KW, load)},
    },
    "probit": rp, "logit": rl,
    "cond_me_velocity": {"levels": sv, "probit": cond_probit},
    "pred_prob_curves": pp,
    "subgroups": sub,
    "resilient_countries": sorted(resilient),
    "vulnerable_countries": sorted(set(cvol.index)-resilient),
    "split_method": "Country-level volatility (std) of monthly depreciation; below-median = Resilient.",
}
with open(OUT+"results.json","w") as f:
    json.dump(results,f,indent=2)

# descriptive stats table
desc = est[["crisis","log_reserves","log_fx_level","fx_momentum",
            "sentiment_lag","velocity","interaction"]].describe().T
desc.to_csv(OUT+"descriptives.csv")
est.to_parquet(OUT+"estimation_sample.parquet")
print("\nSaved results.json, descriptives.csv, estimation_sample.parquet")
