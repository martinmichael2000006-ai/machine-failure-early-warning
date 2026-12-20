"""Streamlit app - Machine Failure Early Warning.  Launch:  streamlit run app.py"""
import json
import joblib, matplotlib.pyplot as plt, numpy as np, pandas as pd, streamlit as st
from common import *

st.set_page_config(page_title="Machine Failure Early Warning", page_icon="🛠️", layout="wide")

@st.cache_resource
def load():
    model = joblib.load(ARTIFACTS / "model.joblib")
    meta = json.loads((ARTIFACTS / "metadata.json").read_text())
    bg = pd.read_csv(ARTIFACTS / "background.csv")
    return model, meta, bg

if not (ARTIFACTS / "model.joblib").exists():
    st.error("No trained model found. Run `python train.py` first (see README)."); st.stop()
try:
    model, meta, bg = load()
except Exception as e:   # typically: model pickled with a different scikit-learn version
    st.error("The saved model cannot be loaded with the scikit-learn version installed here "
             f"({e.__class__.__name__}). Delete artifacts/model.joblib and run `python train.py` (or run.bat), then start the app again.")
    st.stop()
CAL = meta["score_is_calibrated"]; THR = meta["threshold"]
SCORE_LABEL = "Estimated failure probability" if CAL else "Failure risk SCORE (0-1, not a calibrated probability)"

st.title("🛠️ Machine Failure Early Warning")
st.caption("Decision-support prototype for operators. Trained on the AI4I 2020 *synthetic* maintenance dataset - not a certified safety system.")
if meta.get("trained_on_synthetic_standin"):
    st.error("This model was trained on SYNTHETIC STAND-IN data (pipeline test). Retrain on the real dataset before using any output.")

left, right = st.columns([1, 1.4])
with left:
    st.subheader("Machine reading")
    with st.form("inputs"):
        t = st.selectbox("Product quality type", ["L", "M", "H"], index=None, placeholder="Choose L, M or H")
        med, rng = meta["train_median"], meta["train_range"]
        vals = {}
        for c, step in zip(RAW_NUM, [.1, .1, 10., .1, 1.]):
            vals[c] = st.number_input(c, value=round(med[c], 1), step=step, format="%.1f", placeholder="required",
                                      help=f"Range seen in training: {rng[c][0]:.1f} - {rng[c][1]:.1f}")
        go = st.form_submit_button("Assess risk", type="primary")
    st.caption("Tip: clear a field and submit to see input validation. Change tool wear / torque to explore what-ifs.")

with right:
    if not go:
        st.info("Enter a machine reading and press **Assess risk**.")
    else:
        X, errors, warns = validate_input({"Type": t, **vals}, meta)
        for e in errors: st.error(e)
        for w in warns: st.warning(w)
        if X is not None:
            score = float(model.predict_proba(X)[:, 1][0]); alert = score >= THR
            c1, c2 = st.columns(2)
            c1.metric(SCORE_LABEL, f"{score:.1%}" if CAL else f"{score:.3f}")
            c2.metric("Alert threshold", f"{THR:.2f}", help="Chosen on out-of-fold data with a missed failure costing more than a false alarm.")
            (st.error if alert else st.success)("⚠️ ALERT - schedule inspection" if alert else "✅ No alert")
            st.progress(min(score, 1.0))
            # --- local explanation (exact Shapley values over the raw inputs)
            phi, base, fx = exact_shapley(model, X.iloc[0], bg)
            st.subheader("Why this score?")
            st.write(explain_sentence(phi, X.iloc[0]))
            fig, ax = plt.subplots(figsize=(6, 3))
            s = phi.sort_values(); ax.barh(s.index, s.values, color=["#d33" if v > 0 else "#38c" for v in s.values]); ax.axvline(0, c="k", lw=.5)
            ax.set_xlabel(f"effect on score (average machine = {base:.3f})"); st.pyplot(fig)
            # --- what-if: sweep tool wear
            st.subheader("What-if: tool wear")
            w_now = float(X[WEAR].iloc[0]); lo_w, hi_w = min(rng[WEAR][0], w_now), max(rng[WEAR][1], w_now)
            grid = np.linspace(lo_w, hi_w, 80); sweep = pd.concat([X] * len(grid), ignore_index=True); sweep[WEAR] = grid
            fig2, ax2 = plt.subplots(figsize=(6, 2.8)); ax2.plot(grid, model.predict_proba(sweep)[:, 1], label="score vs tool wear")
            ax2.axhline(THR, ls="--", c="r", lw=.8, label="alert threshold"); ax2.scatter([w_now], [score], c="k", zorder=5, label="your input")
            if hi_w > rng[WEAR][1]: ax2.axvspan(rng[WEAR][1], hi_w, color="orange", alpha=.2, label="beyond training range")
            ax2.set_xlabel("tool wear [min]"); ax2.set_ylabel("score"); ax2.legend(fontsize=7); st.pyplot(fig2)
            if not CAL: st.caption("Scores rank machines by risk; they were NOT shown to be calibrated probabilities (see reliability section of the report).")

st.divider()
with st.expander("Global model behaviour & limitations"):
    img = FIGS / "11_xai_global.png"
    if img.exists(): st.image(str(img))
    st.markdown(f"**Model:** {meta['model']} · **test PR-AUC:** {meta['test_metrics']['PR-AUC (AP)']:.3f} · **test recall:** {meta['test_metrics']['Recall']:.2f} · "
                f"**test precision:** {meta['test_metrics']['Precision']:.2f}")
    st.markdown("- Synthetic dataset: failure rules are simplified; real plants will differ.\n- Explanations describe the model, not physical causes.\n"
                "- Inputs outside the training range are extrapolations.\n- Use as decision support; a technician makes the final call.")
