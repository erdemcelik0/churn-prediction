# Mobile Game Churn Prediction

A churn-prediction pipeline for a mobile game's player base (data science
competition), predicting which players will stop playing based on in-game
behavior (level progression, ad exposure, monetization, hints used, device
info).

## Key Features
- **Feature engineering** — engagement ratios (time per level, hints per
  level), ad-fatigue metrics (forced ad density, rewarded-ad ratio),
  log-transforms for skewed monetary/count features, high-cardinality
  categorical bucketing (top-N device brands/models, rest folded into
  "Other").
- **Model comparison** — Ridge, SVM, Decision Tree, Random Forest, LightGBM,
  XGBoost, and CatBoost trained with class-imbalance handling
  (`class_weight`/`scale_pos_weight`) and compared on accuracy, AUC, recall,
  precision, F1, and MCC.
- **Feature importance analysis** and ROC curve reporting.
- **Submission pipeline** (`predict.py`) — retrains the champion model on
  the full training set and produces the competition submission file.

## Tech Stack
Python, pandas, scikit-learn, PyCaret, XGBoost, CatBoost, LightGBM,
matplotlib.

## Installation & Usage
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Data files (`train.xlsx`, `test_without_answers.xlsx`, etc.) are competition
data and not included — place them in the project root before running.

```bash
python initial_data_check.py    # data shape, types, missing values
python data_cleaning.py         # cleaning + imputation -> cleaned_train.xlsx
python feature_engineering.py   # feature engineering -> fe_train.xlsx
python data_visualization.py    # exploratory plots -> graphs/
python models.py                # trains and compares 7 models
python predict.py               # retrains champion model, writes models-output/submission.xlsx
```

## Results
See `graphs/` for exploratory data analysis plots and `models-output/` for
the ROC curve, feature importance table, and hyperparameter search results.
