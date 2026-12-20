"""Shared code: schema, cleaning, feature engineering, pipeline, input validation, exact Shapley values.
The Streamlit app and the training script both import this file, so the feature schema is identical."""
from __future__ import annotations
import io, itertools, math, re, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "ai4i2020.csv"
ARTIFACTS = ROOT / "artifacts"
FIGS = ROOT / "reports" / "figures"
UCI_URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"

AIR, PROC, RPM, TORQ, WEAR = ("Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
                              "Torque [Nm]", "Tool wear [min]")
RAW_NUM = [AIR, PROC, RPM, TORQ, WEAR]
RAW_FEATURES = ["Type"] + RAW_NUM
TARGET = "Machine failure"
MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]      # failure-mode flags: they DEFINE the target -> leakage
IDS = ["UDI", "Product ID"]                      # identifiers (Product ID's first letter == Type)
VALID_TYPES = ["L", "M", "H"]
ENGINEERED = ["Temp diff [K]", "Power [W]", "Wear x Torque"]
PHYSICAL_BOUNDS = {AIR: (250, 350), PROC: (250, 400), RPM: (1, 10000), TORQ: (0, 200), WEAR: (0, 1000)}

# ----------------------------------------------------------------------------- data loading / cleaning
_CANON = {re.sub(r"[^a-z0-9]", "", c.lower()): c for c in RAW_FEATURES + [TARGET] + MODES + IDS}

def normalize_columns(df):
    return df.rename(columns={c: _CANON.get(re.sub(r"[^a-z0-9]", "", str(c).lower()), str(c).strip()) for c in df.columns})

def load_data(path=None):
    p = Path(path) if path else DATA_PATH
    if not p.exists():
        try:
            print(f"Downloading dataset from UCI -> {p}")
            raw = urllib.request.urlopen(UCI_URL, timeout=60).read()
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(z.read(name))
        except Exception as e:
            raise FileNotFoundError(f"Dataset not found at {p} and automatic download failed ({e}). Download "
                                    f"'AI4I 2020 Predictive Maintenance Dataset' from {UCI_URL} (or the UCI page) "
                                    f"and put ai4i2020.csv in data/.")
    return normalize_columns(pd.read_csv(p))

def data_quality(df):
    d = df.copy()
    for c in RAW_NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    feats = [c for c in RAW_FEATURES + [TARGET] if c in d]
    return {"rows": len(d), "columns": d.shape[1],
            "missing cells (features+target)": int(d[feats].isna().sum().sum()),
            "duplicate rows (features+target)": int(d.duplicated(subset=feats).sum()),
            "duplicate UDI": int(d["UDI"].duplicated().sum()) if "UDI" in d else 0,
            "invalid Type values": int((~d["Type"].astype(str).str.strip().str.upper().isin(VALID_TYPES)).sum()),
            "values outside physical range": int(sum(((d[c] < lo) | (d[c] > hi)).sum() for c, (lo, hi) in PHYSICAL_BOUNDS.items())),
            "process temp <= air temp": int((d[PROC] <= d[AIR]).sum())}

def clean(df):
    """Returns (clean_df, log). Outliers are only FLAGGED elsewhere (EDA) - not removed, see REPORT."""
    df = normalize_columns(df).copy()
    log = {"before": data_quality(df)}
    for c in RAW_NUM + [TARGET] + MODES:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    t = df["Type"].astype("string").str.strip().str.upper()
    t[~t.isin(VALID_TYPES)] = pd.NA
    df["Type"] = t.astype(object).where(t.notna(), np.nan)
    for c, (lo, hi) in PHYSICAL_BOUNDS.items():
        df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan          # invalid -> missing (imputed later, train only)
    n0 = len(df)
    df = df.dropna(subset=[TARGET])
    df = df.drop_duplicates(subset=[c for c in RAW_FEATURES + [TARGET] + MODES if c in df])
    df[TARGET] = df[TARGET].astype(int)
    log["rows_removed"] = n0 - len(df)
    log["after"] = data_quality(df)
    return df.reset_index(drop=True), log

def split_xy(df):
    return df[RAW_FEATURES].copy(), df[TARGET].astype(int)

# ----------------------------------------------------------------------------- features / pipeline
def add_features(X):
    """Domain features documented by the dataset authors' failure modes (heat dissipation, power, overstrain)."""
    X = X.copy()
    X["Temp diff [K]"] = X[PROC] - X[AIR]
    X["Power [W]"] = X[TORQ] * X[RPM] * 2 * np.pi / 60
    X["Wear x Torque"] = X[WEAR] * X[TORQ]
    return X

def build_pipeline(model, use_fe=True):
    num = RAW_NUM + (ENGINEERED if use_fe else [])
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), ["Type"])])
    steps = ([("fe", FunctionTransformer(add_features, validate=False))] if use_fe else []) + [("pre", pre), ("model", model)]
    return Pipeline(steps)

# ----------------------------------------------------------------------------- app-side input validation
def validate_input(raw: dict, meta: dict | None = None):
    """-> (one-row DataFrame or None, errors, warnings). Never raises on bad user input."""
    errors, warnings, row = [], [], {}
    t = raw.get("Type")
    if t is None or str(t).strip() == "":
        errors.append("Product quality type is missing (choose L, M or H).")
    elif str(t).strip().upper() not in VALID_TYPES:
        errors.append(f"Unknown product type '{t}'. Allowed values: L, M, H.")
    else:
        row["Type"] = str(t).strip().upper()
    for c in RAW_NUM:
        v = raw.get(c)
        if v is None or (isinstance(v, str) and v.strip() == "") or (isinstance(v, float) and np.isnan(v)):
            errors.append(f"'{c}' is required."); continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"'{c}' must be a number (got {v!r})."); continue
        lo, hi = PHYSICAL_BOUNDS[c]
        if not np.isfinite(v) or not lo <= v <= hi:
            errors.append(f"'{c}' = {v} is outside the physically valid range {lo}-{hi}."); continue
        row[c] = v
        rng = (meta or {}).get("train_range", {}).get(c)
        if rng and not rng[0] <= v <= rng[1]:
            warnings.append(f"'{c}' = {v:g} is outside the range seen in training ({rng[0]:.1f}-{rng[1]:.1f}); "
                            "the prediction is an extrapolation.")
    if not errors and row[PROC] <= row[AIR]:
        warnings.append("Process temperature is not above air temperature - unusual for this machine.")
    if errors:
        return None, errors, warnings
    return pd.DataFrame([row])[RAW_FEATURES], [], warnings

# ----------------------------------------------------------------------------- exact Shapley values (SHAP's quantity)
def exact_shapley(model, x, background, features=RAW_FEATURES):
    """Exact interventional Shapley values for ONE row over the raw input features (6 -> 64 coalitions).
    Same quantity as SHAP's interventional explainers, computed by full enumeration; works with any pipeline.
    Values are in predicted-probability units. Returns (phi Series, base_value, prediction)."""
    n, m = len(features), len(background)
    masks = np.array(list(itertools.product([False, True], repeat=n)))
    bg = background[features].reset_index(drop=True)
    cols = {}
    for j, f in enumerate(features):
        arr = np.where(masks[:, j][:, None], x[f], bg[f].to_numpy(dtype=object)[None, :])
        cols[f] = arr.ravel()
    big = pd.DataFrame(cols)
    for f in RAW_NUM:
        big[f] = big[f].astype(float)
    p = model.predict_proba(big)[:, 1].reshape(len(masks), m).mean(axis=1)
    idx = {tuple(mk): i for i, mk in enumerate(masks)}
    phi = np.zeros(n)
    for i in range(n):
        for k, mk in enumerate(masks):
            if mk[i]:
                continue
            s = int(mk.sum()); w = math.factorial(s) * math.factorial(n - s - 1) / math.factorial(n)
            mk2 = mk.copy(); mk2[i] = True
            phi[i] += w * (p[idx[tuple(mk2)]] - p[k])
    return pd.Series(phi, index=features), float(p[0]), float(p[-1])

def global_shapley(model, X_sample, background):
    rows = [exact_shapley(model, r, background)[0] for _, r in X_sample.iterrows()]
    return pd.DataFrame(rows, index=X_sample.index)

def explain_sentence(phi: pd.Series, row: pd.Series, k=2):
    up = phi[phi > 0].sort_values(ascending=False).head(k)
    down = phi[phi < 0].sort_values().head(k)
    fmt = lambda f: f"{f} = {row[f] if f == 'Type' else round(float(row[f]), 1)}"
    parts = []
    if len(up): parts.append("Risk is pushed UP mainly by " + ", ".join(fmt(f) for f in up.index) + ".")
    if len(down): parts.append("Risk is pushed DOWN mainly by " + ", ".join(fmt(f) for f in down.index) + ".")
    return " ".join(parts) or "No single input stands out for this machine."
