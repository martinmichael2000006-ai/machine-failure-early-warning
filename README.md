# Machine Failure Early Warning (AI4I 2020) - End-to-end ML project

Classification: predict whether a machine will fail from product type, temperatures, speed, torque and tool wear.
Users: plant operators / maintenance planners. Output: a failure-risk score, an alert decision and a per-prediction explanation.

## Quick start (one click)
Windows: double-click `run.bat`. Mac: double-click `run.command` (Linux: `bash run.command`). It sets everything up, trains on first run, then opens the app.

## Manual steps
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python eda.py            # downloads the dataset from UCI if data/ai4i2020.csv is missing; writes reports/eda_findings.md + figures
python train.py          # cleaning, 3 models, CV, tuning, test, error analysis, XAI -> artifacts/ + reports/results.md  (add --quick for a fast smoke test)
streamlit run app.py     # the application

# optional extras (need data/ai4i2020.csv)
python shap_plot.py      # SHAP-library plots -> figures 14, 15 + reports/shap_library_importance.md
pip install -r requirements-extras.txt   # only for the rich EDA report (Python 3.10-3.13)
python eda_auto.py       # automatic EDA report -> reports/eda_auto_report.html (simpler *_basic.html if ydata-profiling is missing)
python pca_analysis.py   # PCA: scree, projection, loadings, PCA-vs-no-PCA model check -> figures 16-18 + reports/pca_results.md
```
If the automatic download fails, download *AI4I 2020 Predictive Maintenance Dataset* from the UCI repository and save it as `data/ai4i2020.csv`.

## Files
| file | purpose |
|---|---|
| `run.bat` / `run.command` | one-click setup + train + launch |
| `common.py` | schema, cleaning, feature engineering, pipeline, input validation, exact Shapley values (shared by training and app => identical feature schema) |
| `eda.py` | requirements 1-3: data understanding, cleaning evidence, EDA, findings |
| `train.py` | requirements 4-7: preprocessing, baselines, tuning, evaluation, reliability, error analysis, XAI, saving |
| `app.py` | requirement 8: Streamlit app (validation, prediction, XAI, what-if) |
| `shap_plot.py` | optional: SHAP-library summary plots of the saved model (`python shap_plot.py`) |
| `eda_auto.py` | optional: automatic EDA report (ydata-profiling), HTML |
| `pca_analysis.py` | optional: PCA analysis and figures 16-18 |
| `make_synthetic.py` | offline test data with the same schema (pipeline testing only - never report its numbers) |
| `REPORT.md` | written workflow & decisions; numbers come from `reports/results.md` and `reports/eda_findings.md` |

## Dataset provenance
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository (S. Matzka, 2020). 10,000 rows, synthetic data modelled on real milling-machine
behaviour. Check the licence on the UCI page (listed as CC BY 4.0) and cite the dataset in the report.

## Deploy online (Streamlit Community Cloud)
1. Run `python train.py` locally, then commit the repo **including `artifacts/`** (model.joblib, metadata.json, background.csv) and `reports/figures/11_xai_global.png`.
2. Push to GitHub -> share.streamlit.io -> "New app" -> select repo, branch, `app.py`. Dependencies come from `requirements.txt`.
3. Put the public URL in the report. (Pin the same scikit-learn version you trained with, since the model is a pickle.)

## Short demo checklist (2-3 min screen recording)
Problem in one sentence -> run app -> normal reading (no alert) -> raise torque + tool wear (alert) -> show "Why this score?" chart -> clear a field to show validation -> global importance expander -> limits.
