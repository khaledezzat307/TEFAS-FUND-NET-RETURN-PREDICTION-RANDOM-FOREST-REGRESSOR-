================================================================================
TEFAS FUND NET RETURN PREDICTION (RANDOM FOREST REGRESSOR)
================================================================================

PROJECT OVERVIEW
----------------
This project builds an end-to-end data preprocessing and machine learning 
pipeline to predict the net return rate (%) of Turkish Electronic Fund 
Distribution Platform (TEFAS) investment funds. 

By merging multiple raw TEFAS datasets, standardizing localized European/Turkish 
numeric formatting, engineering signed logarithmic transformations, and training 
a Random Forest Regressor, the model captures non-linear relationships across 
historical returns, management fees, and portfolio/share volume dynamics.

REPOSITORY STRUCTURE
--------------------
- tefas - 1.csv, tefas - 2.csv, tefas - 3.csv : Raw TEFAS fund datasets.
- tefas preparing.py                          : Data cleaning, merging, and formatting script.
- final - tefas.csv                           : Cleaned and merged dataset ready for modeling.
- tefas regression model.py                   : Feature engineering, model training, evaluation, and serialization.
- Y-test VS Y-Pred.png                        : Evaluation plot comparing actual vs. predicted net returns.
- final-random-forest-model.pkl               : Serialized Random Forest Regressor model.
- final-scaler.pkl                            : Serialized StandardScaler object.
- x-features-name.pkl                         : List of feature column names used during training.

PIPELINE WORKFLOW
-----------------
1. Data Preparation (`tefas preparing.py`):
   - Merges `tefas - 1.csv`, `tefas - 2.csv`, and `tefas - 3.csv` on fund identifiers.
   - Cleans Turkish/European number formats (removes thousand-separator dots, 
     replaces decimal commas with dots, and converts missing dashes `-` to `0`).
   - Exports the consolidated dataset to `final - tefas.csv`.

2. Feature Engineering & Modeling (`tefas regression model.py`):
   - Clips extreme outliers in portfolio size change (%) and share count change (%) 
     to the [-100.0, 200.0] range.
   - Applies a custom `signed_log1p` transformation (`sign(x) * log1p(|x|)`) across 
     numerical features to handle skewness while preserving negative return directions.
   - Scales features using `StandardScaler`.
   - Trains a `RandomForestRegressor` (`n_estimators=8`, `max_depth=25`, `max_features=26`).
   - Evaluates performance using MAE and RMSE, generates a prediction comparison chart, 
     and saves the final production artifacts (`.pkl` files).

REQUIREMENTS & INSTALLATION
---------------------------
Ensure you have Python 3.8+ installed along with the following libraries:

    pip install numpy pandas scikit-learn seaborn matplotlib joblib

USAGE
-----
1. Run the data preparation script to generate the clean dataset:
   python "tefas preparing.py"

2. Run the regression model script to train, evaluate, and export artifacts:
   python "tefas regression model.py"

MODEL ARTIFACTS
---------------
To load the trained model and scaler for inference in another script:

    from joblib import load
    model = load('final-random-forest-model.pkl')
    scaler = load('final-scaler.pkl')
    features = load('x-features-name.pkl')