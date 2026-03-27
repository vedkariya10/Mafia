# SwiftSole Intelligence Dashboard

Data-driven analytics for SwiftSole — India's 15-minute premium sneaker delivery startup.

## Quick Deploy to Streamlit Cloud

1. **Unzip** this file — you get a flat folder with 5 files
2. **Create a new GitHub repository** and upload all 5 files (including the `.streamlit/` folder)
3. Go to **share.streamlit.io** → New app → select your repo → Main file: `app.py` → Deploy

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## File Structure (flat — no nested sub-folders)

```
app.py                    ← Single-file Streamlit app (all 5 pages)
swiftsole_dataset.csv     ← 2,100 row synthetic dataset
requirements.txt          ← Dependencies
.streamlit/config.toml    ← Theme config
README.md                 ← This file
```

## Dashboard Pages

- **📊 Descriptive** — Demographics, brand heatmap, WTP distribution, city × intent heatmap, correlation matrix
- **🔍 Diagnostic** — Trust chain analysis, psychographic correlations, chi-square tests, switching triggers
- **🤖 Predictive** — Classification (RF + LR + XGBoost): accuracy/precision/recall/F1/ROC-AUC + confusion matrix + feature importance · Clustering (K-Means): elbow/silhouette/PCA/radar · Association Rules (Apriori): support/confidence/lift · Regression (RF + Ridge): WTP prediction
- **🎯 Prescriptive** — Segment action cards, budget allocation, conversion funnel, seasonal calendar
- **📥 Upload & Score** — Upload new survey CSV → auto-score with buy probability + WTP + cluster + marketing action → download results
