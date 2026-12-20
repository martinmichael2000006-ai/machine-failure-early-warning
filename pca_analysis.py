"""Optional requirement: PCA (dimensionality reduction + visualisation).
Run:  python pca_analysis.py [--data path] [--out-dir reports]
Writes reports/pca_results.md and figures 16_pca_scree.png, 17_pca_scatter.png, 18_pca_loadings.png.
PCA is UNSUPERVISED and fitted on standardised numeric inputs; the target is used only to colour points.
The model comparison at the end fits PCA INSIDE the cross-validation pipeline, so nothing leaks."""
import argparse
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from common import *

ap = argparse.ArgumentParser(); ap.add_argument("--data"); ap.add_argument("--out-dir", default=str(ROOT / "reports"))
a = ap.parse_args()
OUT = Path(a.out_dir); FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

df, _ = clean(load_data(a.data))
X = add_features(df[RAW_FEATURES]); y = df[TARGET].astype(int)
cols = RAW_NUM + ENGINEERED
Z = StandardScaler().fit_transform(X[cols].fillna(X[cols].median()))
pca = PCA().fit(Z)
ev = pca.explained_variance_ratio_; cum = ev.cumsum()
k90, k95 = int(np.argmax(cum >= .90)) + 1, int(np.argmax(cum >= .95)) + 1
names = [f"PC{i+1}" for i in range(len(cols))]
var_tbl = pd.DataFrame({"explained variance": ev, "cumulative": cum, "eigenvalue": pca.explained_variance_}, index=names).round(4)
load = pd.DataFrame(pca.components_.T, index=cols, columns=names)

# --- figures
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].bar(names, ev, color="#4c72b0"); ax[0].plot(names, ev, "o-", color="#c44e52"); ax[0].set_title("Scree plot"); ax[0].set_ylabel("explained variance ratio")
ax[1].plot(names, cum, "o-"); ax[1].axhline(.90, ls="--", c="grey"); ax[1].axhline(.95, ls=":", c="grey")
ax[1].set_title("Cumulative explained variance"); ax[1].set_ylim(0, 1.02)
for x in ax: x.tick_params(axis="x", rotation=45)
plt.tight_layout(); plt.savefig(FIG / "16_pca_scree.png", dpi=130); plt.close()

S = pca.transform(Z)[:, :2]
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
order = np.argsort(y.to_numpy())                      # draw failures last so they stay visible
ax[0].scatter(S[order, 0], S[order, 1], c=np.where(y.to_numpy()[order] == 1, "#d62728", "#9fb6c3"), s=np.where(y.to_numpy()[order] == 1, 18, 6), alpha=.6)
ax[0].set(xlabel=f"PC1 ({ev[0]:.1%})", ylabel=f"PC2 ({ev[1]:.1%})", title="PCA projection: failure (red) vs no failure (grey)")
sc = 3.0
for i, c in enumerate(cols):                           # biplot arrows
    ax[1].arrow(0, 0, load.iloc[i, 0] * sc, load.iloc[i, 1] * sc, color="#c44e52", head_width=.05)
    ax[1].text(load.iloc[i, 0] * sc * 1.1, load.iloc[i, 1] * sc * 1.1, c, fontsize=8)
ax[1].set(xlabel="PC1", ylabel="PC2", title="Biplot: how each feature loads on PC1/PC2"); ax[1].axhline(0, c="grey", lw=.5); ax[1].axvline(0, c="grey", lw=.5)
plt.tight_layout(); plt.savefig(FIG / "17_pca_scatter.png", dpi=130); plt.close()

plt.figure(figsize=(8, 5)); sns.heatmap(load.iloc[:, :max(k90, 4)], annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("PCA loadings (first components)"); plt.tight_layout(); plt.savefig(FIG / "18_pca_loadings.png", dpi=130); plt.close()

# --- does PCA help the model? (PCA inside the CV pipeline)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rf = lambda: RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=2, random_state=42, n_jobs=-1)
Xr = df[RAW_FEATURES]
def score(model):
    r = cross_validate(model, Xr, y, cv=cv, scoring=["average_precision", "recall", "f1"])
    return {m: float(np.mean(r[f"test_{m}"])) for m in ["average_precision", "recall", "f1"]}, float(np.std(r["test_average_precision"]))
def pca_pipe(k):                                   # PCA only on the numeric columns; Type stays one-hot
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("pca", PCA(n_components=k, random_state=0))]), cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), ["Type"])])
    return Pipeline([("fe", FunctionTransformer(add_features, validate=False)), ("pre", pre), ("model", rf())])
rows, sds = {}, {}
lab0 = "no PCA (all inputs + engineered)"
rows[lab0], sds[lab0] = score(build_pipeline(rf()))
for k in sorted({2, 3, k90, k95, len(cols)}):
    lab = f"PCA {k} comp." + (" (= all, rotation only)" if k == len(cols) else "")
    rows[lab], sds[lab] = score(pca_pipe(k))
cmp_ = pd.DataFrame(rows).T.round(3); cmp_["AP sd"] = pd.Series(sds).round(3)

pos = y.sum()
top = lambda pc, n=3: ", ".join(f"{c} ({load.loc[c, pc]:+.2f})" for c in load[pc].abs().sort_values(ascending=False).index[:n])
sep = pd.DataFrame(S, columns=["PC1", "PC2"]).groupby(y.to_numpy()).mean().round(2)
md = lambda t: t.to_markdown() if hasattr(t, "to_markdown") else "```\n" + t.to_string() + "\n```"
txt = ["# PCA results (auto-generated by pca_analysis.py)\n",
       f"Data: {len(df)} rows, {int(pos)} failures. PCA on {len(cols)} standardised numeric columns: {cols}. PCA is unsupervised; the target only colours the plots.\n",
       "## Explained variance", md(var_tbl),
       f"\n- {k90} components explain >= 90% of the variance, {k95} explain >= 95%.",
       "\n## Loadings (what each component means)", md(load.round(3)),
       f"\n- PC1 is driven by {top('PC1')}.\n- PC2 is driven by {top('PC2')}.",
       "\n## Class structure in the first two components",
       "Mean PC1/PC2 score per class (0 = no failure, 1 = failure):\n" + md(sep),
       "\n## Does PCA help the model? (5-fold stratified CV, PCA fitted inside each training fold)", md(cmp_),
       "\nRead this table against the fold-to-fold standard deviation (AP sd): differences smaller than that are not real. "
       "The engineered columns are deterministic functions of the raw inputs, so PCA mainly re-expresses the same information."]
(OUT / "pca_results.md").write_text("\n".join(txt), encoding="utf-8")
print("\n".join(txt))
