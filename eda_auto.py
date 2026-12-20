"""Optional requirement: AUTOMATIC EDA report (ydata-profiling).
Run:  python eda_auto.py [--data path] [--out reports/eda_auto_report.html] [--minimal]
Writes a self-contained HTML report (distributions, missing values, correlations, duplicates, alerts, interactions).
Identifiers (UDI, Product ID) are excluded; the five failure-mode flags are excluded too because they define the target
(see REPORT section 1). The engineered features are included so the report shows their correlations with the target.
If ydata-profiling is not installed, a simpler built-in HTML report is written instead."""
import argparse, html, warnings
import matplotlib; matplotlib.use("Agg")
import pandas as pd
from common import *

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--data"); ap.add_argument("--out", default=str(ROOT / "reports" / "eda_auto_report.html"))
ap.add_argument("--minimal", action="store_true", help="faster, smaller report")
a = ap.parse_args()

df, _ = clean(load_data(a.data))
X = add_features(df[RAW_FEATURES])
d = pd.concat([X, df[TARGET]], axis=1)
d["Type"] = d["Type"].astype("category")
out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)

try:
    from ydata_profiling import ProfileReport
    prof = ProfileReport(d, title="Machine Failure (AI4I 2020) - automatic EDA report", explorative=True,
                         minimal=a.minimal, progress_bar=False,
                         correlations={"auto": {"calculate": True}, "pearson": {"calculate": True},
                                       "spearman": {"calculate": True}})
    out.write_text(prof.to_html(), encoding="utf-8")   # to_html avoids a Pillow-version check in to_file
    print("wrote", out, "(ydata-profiling)")
except ImportError:
    out = out.with_name(out.stem + "_basic.html")      # never overwrite a full ydata-profiling report
    print("ydata-profiling not installed (pip install -r requirements-extras.txt; needs Python 3.10-3.13) - writing the simpler built-in report")
    tbl = lambda t: t.to_html(classes="t", border=0, float_format=lambda v: f"{v:.3f}")
    corr = d.drop(columns="Type").corr()
    body = [f"<h1>Automatic EDA report (fallback)</h1><p>{d.shape[0]} rows, {d.shape[1]} columns.</p>",
            "<h2>Summary statistics</h2>", tbl(d.describe(include='all').T),
            "<h2>Missing values</h2>", tbl(d.isna().sum().to_frame("missing")),
            f"<h2>Duplicate rows</h2><p>{int(d.duplicated().sum())}</p>",
            "<h2>Correlations (Pearson)</h2>", tbl(corr),
            "<h2>Target balance</h2>", tbl(d[TARGET].value_counts(normalize=True).to_frame("share"))]
    out.write_text("<html><head><meta charset='utf-8'><style>body{font-family:sans-serif;margin:2em}"
                   ".t{border-collapse:collapse}.t td,.t th{padding:3px 8px;border-bottom:1px solid #ddd}</style></head><body>"
                   + "".join(body) + "</body></html>", encoding="utf-8")
    print("wrote", out, "(fallback)")
