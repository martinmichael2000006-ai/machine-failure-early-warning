"""Sections 1-3: problem/data understanding, cleaning evidence, EDA. Run:  python eda.py [--data path] [--synthetic]
Writes reports/figures/*.png and reports/eda_findings.md. (# %% markers let VS Code / Jupytext open it as a notebook.)"""
import argparse, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, seaborn as sns
from sklearn.linear_model import LinearRegression
from common import *

ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--synthetic", action="store_true")
a = ap.parse_args()
FIGS.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
def save(name): plt.tight_layout(); plt.savefig(FIGS / name, dpi=130); plt.close()
def md(df, idx=True): return df.to_markdown(index=idx) if hasattr(df, "to_markdown") else df.to_string(index=idx)
try: pd.DataFrame().to_markdown()
except Exception:
    md = lambda df, idx=True: "```\n" + df.to_string(index=idx) + "\n```"

# %% 1. Load + understand
raw = load_data("data/synthetic_standin.csv" if a.synthetic else a.data)
out = ["# EDA & cleaning findings (auto-generated)\n"]
if a.synthetic: out.append("> **SYNTHETIC STAND-IN DATA - pipeline test only. Re-run on the real AI4I file before using any number.**\n")
out += ["## 1. Data understanding", f"- shape: {raw.shape}", "- dtypes:\n" + md(raw.dtypes.astype(str).to_frame("dtype")),
        "- random records:\n" + md(raw.sample(5, random_state=1), False),
        "- describe():\n" + md(raw.describe().T.round(2)),
        "- unique counts:\n" + md(raw.nunique().to_frame("unique")),
        "- target balance (Machine failure):\n" + md(raw[TARGET].value_counts(normalize=True).round(4).to_frame("share")),
        f"- IDs ({IDS}) are identifiers -> excluded. Failure-mode flags {MODES} define the target (Machine failure = any of them) "
        "-> **target leakage**, excluded from features (used only for error analysis)."]

# %% 2. Cleaning (before/after)
df, log = clean(raw)
ba = pd.DataFrame({"before": log["before"], "after": log["after"]})
out += ["\n## 2. Cleaning - before/after", md(ba), f"- rows removed: {log['rows_removed']}"]
num = df[RAW_NUM]
q1, q3 = num.quantile(.25), num.quantile(.75); iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
out_cnt = ((num < lo) | (num > hi)).sum()
z_cnt = ((num - num.mean()).abs() / num.std() > 3).sum()
sk = pd.DataFrame({"IQR outliers": out_cnt, "|Z|>3": z_cnt, "skew": num.skew().round(2), "kurtosis": num.kurt().round(2)})
fr_out = {c: (df.loc[(num[c] < lo[c]) | (num[c] > hi[c]), TARGET].mean() if out_cnt[c] else np.nan) for c in RAW_NUM}
sk["failure rate among outliers"] = pd.Series(fr_out).round(3)
out += ["\n### Outliers (IQR / Z-score)", md(sk),
        f"- overall failure rate: {df[TARGET].mean():.3f}. **Decision: keep all outliers** - they are physically valid values, "
        "and extreme torque/speed/wear are exactly where failures happen; deleting them would remove the signal. "
        "Scaling is fitted on train only and tree models are insensitive to them."]

# %% 3.A Univariate
fig, ax = plt.subplots(2, 3, figsize=(14, 7))
for c, x in zip(RAW_NUM, ax.ravel()): sns.histplot(df[c], kde=True, ax=x)
sns.countplot(x="Type", data=df, ax=ax[1, 2]); save("01_distributions.png")
fig, ax = plt.subplots(1, 5, figsize=(16, 4))
for c, x in zip(RAW_NUM, ax): sns.boxplot(y=df[c], ax=x)
save("02_boxplots.png")
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
sns.countplot(x=TARGET, data=df, ax=ax[0]); sns.countplot(x="Type", hue=TARGET, data=df, ax=ax[1]); save("03_counts.png")

# %% 3.B Bivariate
fe = add_features(df[RAW_FEATURES]); d2 = pd.concat([fe, df[TARGET]], axis=1)
plt.figure(figsize=(9, 7)); sns.heatmap(d2.drop(columns="Type").corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0); save("04_correlation.png")
plt.figure(figsize=(7, 5)); sns.scatterplot(data=df.sort_values(TARGET), x=RPM, y=TORQ, hue=TARGET, alpha=.6, palette={0: "#9bb", 1: "#d33"}); save("05_scatter_rpm_torque.png")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for c, x in zip([TORQ, WEAR, "Temp diff [K]"], ax): sns.boxplot(x=TARGET, y=d2[c], data=d2, ax=x)
save("06_features_vs_target.png")
plt.figure(figsize=(7, 5)); sns.scatterplot(data=d2.sort_values(TARGET), x="Power [W]", y=WEAR, hue=TARGET, alpha=.6, palette={0: "#9bb", 1: "#d33"}); save("07_power_wear.png")
by_type = df.groupby("Type")[TARGET].agg(["count", "mean"]).rename(columns={"mean": "failure_rate"}).round(4)
d2["wear_bin"] = pd.cut(d2[WEAR], [-1, 50, 100, 150, 200, 1000]); by_wear = d2.groupby("wear_bin", observed=True)[TARGET].agg(["count", "mean"]).round(4)
d2["torque_bin"] = pd.qcut(d2[TORQ], 5, duplicates="drop"); by_tq = d2.groupby("torque_bin", observed=True)[TARGET].agg(["count", "mean"]).round(4)
gb = d2.groupby(TARGET)[RAW_NUM + ENGINEERED].mean().T.round(2)

# %% 3.C Multivariate / quality checks
def vif(frame):
    out_ = {}
    for c in frame.columns:
        r2 = LinearRegression().fit(frame.drop(columns=c), frame[c]).score(frame.drop(columns=c), frame[c]); out_[c] = 1 / max(1 - r2, 1e-9)
    return pd.Series(out_).round(2)
v_raw, v_fe = vif(df[RAW_NUM]), vif(fe[RAW_NUM + ENGINEERED]); v_fe = v_fe.where(v_fe < 1e6, np.inf)
rare = df["Type"].value_counts(normalize=True).round(3)
bad_combo = {"process temp <= air temp": int((df[PROC] <= df[AIR]).sum()), "zero/negative torque": int((df[TORQ] <= 0).sum()),
             "tool wear > 240 min": int((df[WEAR] > 240).sum()),
             "Machine failure=1 but no failure-mode flag": int(((df[TARGET] == 1) & (df[MODES].sum(axis=1) == 0)).sum()),
             "failure-mode flag set but Machine failure=0": int(((df[TARGET] == 0) & (df[MODES].sum(axis=1) > 0)).sum())}
sns.pairplot(d2[[AIR, PROC, RPM, TORQ, WEAR, TARGET]].sample(1500, random_state=0), hue=TARGET, plot_kws={"alpha": .4, "s": 12}, corner=True)
plt.savefig(FIGS / "08_pairplot.png", dpi=100); plt.close()

# %% 3.D Insights (numbers computed from the data)
f = df[TARGET] == 1
p = d2["Power [W]"]; wt = d2["Wear x Torque"]
hdf_rule = ((d2["Temp diff [K]"] < 8.6) & (d2[RPM] < 1380)); pwf_rule = ((p < 3500) | (p > 9000))
share = lambda m: f"{(m & f).sum() / max(f.sum(), 1):.0%}"
out += ["\n## 3. EDA", "### Group summaries", "Failure rate by Type:\n" + md(by_type), "Failure rate by tool-wear bin:\n" + md(by_wear),
        "Failure rate by torque quintile:\n" + md(by_tq), "Mean of each feature, no-failure(0) vs failure(1):\n" + md(gb),
        "### Multicollinearity (VIF)\nraw inputs:\n" + md(v_raw.to_frame("VIF")) + "\nraw + engineered:\n" + md(v_fe.to_frame("VIF")),
        "### Quality checks\n" + "\n".join(f"- {k}: {v}" for k, v in bad_combo.items()) + f"\n- Type shares (rare-category check): {rare.to_dict()}",
        "\n## 4. Evidence-based findings",
        f"1. **Class imbalance.** Only {f.mean():.1%} of rows are failures ({int(f.sum())} of {len(df)}), so accuracy is misleading "
        f"(always predicting 'no failure' is {1 - f.mean():.1%} accurate). Use PR-AUC/recall/F1, stratified splits, and class weights as a tuned option.",
        f"2. **Failures concentrate in specific operating regimes, not one feature.** {share(hdf_rule)} of failures have temperature-difference < 8.6 K "
        f"with speed < 1380 rpm (heat-dissipation regime; this regime holds {hdf_rule.mean():.1%} of all rows); {share(pwf_rule)} have mechanical power "
        f"outside 3.5-9 kW (rows in that regime: {pwf_rule.mean():.1%}). See fig 05/07: raw features overlap heavily, which motivates the engineered features.",
        f"3. **Engineered features separate the classes better than raw ones.** Correlation with the target: "
        + ", ".join(f"{c} {d2[c].corr(d2[TARGET]):+.2f}" for c in RAW_NUM + ENGINEERED)
        + ". Raw torque/speed are individually weak; the products/differences carry domain meaning (power, overstrain = wear x torque, heat difference).",
        f"4. **Tool wear has a threshold effect, Type a small one.** Failure rate is {by_wear['mean'].iloc[-1]:.1%} when wear exceeds 200 min versus "
        f"{df.loc[df[WEAR] <= 200, TARGET].mean():.1%} below it; by Type: " + ", ".join(f"{k} {v:.1%}" for k, v in by_type['failure_rate'].items())
        + f". The rarest Type ({rare.idxmin()}, {rare.min():.1%} of rows) has few failures, so per-Type estimates are unstable - avoid over-reading them.",
        f"5. **Collinearity.** Raw-input VIF max = {v_raw.max():.1f} (air/process temperature are correlated); after adding engineered features the VIF is "
        + ("infinite for the temperature trio (Temp diff = Process - Air exactly) and " if v_fe.max() > 1e6 else "") + f"up to {v_fe[v_fe < 1e6].max():.0f} for the rest "
        "(expected: engineered features are deterministic functions of raw inputs). It hurts coefficient interpretation in logistic regression (use regularization), not tree models.",
        "\n### What each figure shows\n01 distributions (rpm right-skewed, others ~normal) | 02 boxplots (spread/outliers) | 03 class balance and Type vs failure | "
        "04 correlation heatmap (engineered vs raw) | 05 speed-vs-torque, failures at the extremes | 06 features vs target | 07 power vs wear | 08 pairplot (sample).",
        "\n### Risks for feature design\nLeakage (failure-mode columns), synthetic-data artefacts (hard thresholds a real plant would not show), very few positives -> unstable CV; "
        "engineered thresholds come from the dataset documentation, so results are optimistic compared with a real deployment."]
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "eda_findings.md").write_text("\n".join(out), encoding="utf-8")
print("wrote reports/eda_findings.md and", len(list(FIGS.glob('0*.png'))), "figures")
