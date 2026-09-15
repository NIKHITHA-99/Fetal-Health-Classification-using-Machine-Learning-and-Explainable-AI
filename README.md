# fetal-health-ctg

Fetal health classification system based on the UCI Cardiotocography (CTG) dataset
(Kaggle "Fetal Health Classification", `fetal_health.csv`, 2,126 rows, 22 columns).

## Project structure

```
fetal-health-ctg/
├── data/raw/          # raw fetal_health.csv (not committed)
├── data/processed/    # cleaned / feature-engineered data
├── src/               # source code
├── models/            # trained model artifacts
├── artifacts/         # plots, reports, SHAP outputs
├── app/               # Streamlit app
├── notebooks/         # exploratory notebooks
├── requirements.txt   # pinned dependencies (from pip freeze)
└── README.md
```

## Environment

- Python 3.12+ (developed on Python 3.12.11)
- On macOS, xgboost also needs the OpenMP runtime: `brew install libomp`
- Create a virtual environment and install dependencies:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn streamlit joblib scipy statsmodels imbalanced-learn
pip freeze > requirements.txt
```

## Data

Download `fetal_health.csv` from the Kaggle "Fetal Health Classification" dataset
into `data/raw/`.

## Milestones

- **M0** — project scaffold and data validation.
