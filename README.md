# Task 1: Data Pipeline Development

ETL pipeline for the Titanic dataset using pandas and scikit-learn.

- **Extract:** reads `data/titanic.csv` (downloads it if missing)
- **Transform:** removes duplicates, adds `FamilySize`, fills missing values, scales, one-hot encodes
- **Load:** writes `train.csv`, `test.csv`, `titanic.db` and `preprocessor.joblib` to `output/`

## Run

    pip install -r requirements.txt
    python etl_pipeline.py
